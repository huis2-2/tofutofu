#!/usr/bin/env python3
"""코스 시뮬레이션 (ROS 없이): 실제 미션 노드 코드 + config yaml 로 1바퀴를 1차원으로 돌려 본다.

연결하는 노드: course, slow, crosswalk, signal, parking (+ mux 우선순위 = mux_ws core.INPUTS)
가짜인 것   : 카메라/YOLO (선·마름모·줄무늬 위치를 거리로 직접 계산), 속도 제어(명령 속도 = 실제 속도),
              장애물·갈림길·라바콘 (구간 이벤트만 흉내), 신호등 (멈추고 green_after 초 뒤 초록)
보는 것     : 구간이 순서대로 넘어가는지, 서행이 흰 선에서 시작하는지, 정지선 몇 cm 앞에 서는지.

  python3 tools/sim/course_sim.py                 # 결과 표 + tools/sim/out/course_sim.png
  python3 tools/sim/course_sim.py --verbose       # 노드 로그도 출력
  python3 tools/sim/course_sim.py --stopline-gap 0.05   # 실제 선 배치를 바꿔서 시험 (설정값은 그대로)
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ros_stubs  # noqa: E402

WHEEL = 0.26          # 뒷바퀴 → 앞바퀴 (s 는 뒷바퀴 위치, 판정은 앞바퀴)
CAM_MIN, CAM_MAX = 0.06, 1.2   # 카메라가 보는 범위 (앞바퀴 기준)


def build_world(gap):
    """코스를 일직선으로 편 가짜 세계 (앞바퀴 기준 위치, m). 도면 값을 대략 따름."""
    w = {
        'z2_line': 1.5, 'z2_diamond': 1.6, 'z3_line': 3.8,
        'z4_line': 10.0, 'z4_diamond': 10.1, 'cw5_stop': 11.6,
        'z9_line': 20.0, 'z9_diamond': 20.1, 'sig_stop': 20.88,
        'park_grid': 23.5,
    }
    w['cw5_stripes'] = w['cw5_stop'] + gap
    w['sig_stripes'] = w['sig_stop'] + gap
    # 가짜 이벤트 (장애물 / 갈림길 / 라바콘 구간)
    w['events'] = [(14.0, '/objavoid/active', True), (14.5, '/objavoid/active', False),
                   (16.0, '/yolo/LR_sign', 1), (17.0, '/cone/active', True),
                   (18.5, '/cone/active', False)]
    return w


def seen(positions, s):
    """카메라에 보이는 가장 가까운 것까지 앞바퀴 거리, 없으면 -1."""
    ds = [p - s - WHEEL for p in positions if CAM_MIN < p - s - WHEEL < CAM_MAX]
    return min(ds) if ds else -1.0


def lane_speed(s, w, v_max, v_boost):
    return v_boost if w['z3_line'] - WHEEL < s < w['z4_line'] - 1.0 - WHEEL else v_max


def run(args):
    ros_stubs.install()
    ros_stubs.load_params()
    ros_stubs.Node.VERBOSE = args.verbose
    from std_msgs.msg import Bool, Float32, Float64, Int8
    from ackermann_msgs.msg import AckermannDriveStamped
    from std_msgs.msg import Float32MultiArray
    clock = [0.0]
    time.monotonic = lambda: clock[0]   # 노드들이 쓰는 시간을 시뮬레이션 시간으로

    import autorace_course.node as course
    import autorace_crosswalk.node as crosswalk
    import autorace_parking.node as parking
    import autorace_signal.node as signal
    import autorace_slow.node as slow
    from autorace_mux.core import INPUTS

    nodes = {'course': course.CourseNode(), 'slow': slow.SlowNode(),
             'crosswalk': crosswalk.CrosswalkNode(), 'signal': signal.SignalNode(),
             'parking': parking.ParkingNode()}
    w = build_world(args.stopline_gap)
    lines = [w[k] for k in ('z2_line', 'z3_line', 'z4_line', 'cw5_stop', 'z9_line', 'sig_stop')]
    stripes = [w['cw5_stripes'], w['sig_stripes']]
    diamonds = [w['z2_diamond'], w['z4_diamond'], w['z9_diamond']]

    last = {}           # topic → (msg, t)
    rec = []            # (t, s, v, stage, source, slow_active)
    stops = []
    green_at = None
    s = v = t = 0.0
    dt = 1.0 / 30.0
    done_events = set()
    while t < args.max_time:
        clock[0] = t
        target = [1.0] + [0.0] * 14
        target[4] = seen(lines, s)
        target[5] = seen(stripes, s)
        target[6] = seen([w['park_grid']], s)
        target[7] = seen(diamonds, s)
        lane = AckermannDriveStamped()
        lane.drive.speed = lane_speed(s, w, args.v_max, args.v_boost)
        light = None
        if w['z9_line'] - 1.5 < s < w['sig_stripes'] + 0.5:
            light = 2 if green_at is not None and t >= green_at else 0
        for n in nodes.values():
            n.feed('/lane/target', Float32MultiArray(target))
            n.feed('/mission/lane', lane)
            n.feed('/encoder/distance', Float64(data=s))
            n.feed('/encoder/speed', Float32(data=v))
            if light is not None:
                n.feed('/yolo/signal', Int8(data=light))
        for i, (pos, topic, val) in enumerate(w['events']):
            if s + WHEEL >= pos and i not in done_events:
                done_events.add(i)
                msg = Int8(data=val) if topic == '/yolo/LR_sign' else Bool(data=val)
                for n in nodes.values():
                    n.feed(topic, msg)
        for n in nodes.values():
            n.tick()
        # 버스: 발행된 메시지를 모든 노드에 전달
        for n in nodes.values():
            for topic, pub in n.pubs.items():
                for m in pub.msgs:
                    last[topic] = (m, t)
                    for o in nodes.values():
                        o.feed(topic, m)
                pub.msgs.clear()
        # mux: 우선순위가 가장 높은 최근(0.25 s) 명령
        src, cmd = 'lane', lane.drive.speed
        for name, topic in INPUTS:
            if topic in last and t - last[topic][1] < 0.25:
                src, cmd = name, last[topic][0].drive.speed
                break
        stage = nodes['course'].course.stage
        if cmd == 0.0 and v > 0.0 and src in ('crosswalk', 'signal'):
            line = w['cw5_stop'] if src == 'crosswalk' else w['sig_stop']
            stops.append((src, t, s + WHEEL, line))
            if src == 'signal' and green_at is None:
                green_at = t + args.green_after
        v = max(0.0, cmd)
        rec.append((t, s, v, stage, src, nodes['slow'].active))
        s += v * dt
        t += dt
        if nodes['parking'].core.state == 'PARKED':
            break
    return rec, stops, nodes, w


def report(rec, stops, nodes, w):
    print('\n[구간 / 제어 미션이 바뀐 지점]')
    print(f'{"시간 s":>7} {"앞바퀴 m":>8} {"구간":>4} {"제어":>10} {"속도":>5}')
    prev = None
    for t, s, v, stage, src, _ in rec:
        if (stage, src) != prev:
            print(f'{t:7.2f} {s + WHEEL:8.3f} {stage:4d} {src:>10} {v:5.2f}')
            prev = (stage, src)
    print('\n[서행 시작 위치 (흰 선 대비)]')
    # slow 노드가 켜진 위치 (신호 미션이 우선이어도 slow 노드 자체 상태로)
    started = [r[1] + WHEEL for r, p in zip(rec[1:], rec) if r[5] and not p[5]]
    for pos, name in zip(started, ('2번', '4번', '9번')):
        line = {'2번': w['z2_line'], '4번': w['z4_line'], '9번': w['z9_line']}[name]
        print(f'  {name}: 선 {line:.2f} m, 서행 시작 {pos:.3f} m ({100 * (pos - line):+.1f} cm)')
    print('\n[정지 위치 (규칙: 정지선 5 cm 이내, 넘으면 감점)]')
    for src, t, pos, line in stops:
        gap = line - pos
        ok = '✅' if 0 <= gap <= 0.05 else '❌'
        print(f'  {src:9s}: 정지선 {gap * 100:+.1f} cm 앞 {ok}')
    print(f'\n최종 구간: {nodes["course"].course.stage} (12 = 완료), 주행 시간 {rec[-1][0]:.1f} s')


def plot(rec, stops, w, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xs = [r[1] + WHEEL for r in rec]
    vs = [r[2] for r in rec]
    stages = [r[3] for r in rec]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1]})
    ax.plot(xs, vs, color='#1f5fbf', lw=1.8)
    for k in ('z2_line', 'z3_line', 'z4_line', 'z9_line'):
        ax.axvline(w[k], color='0.6', ls='--', lw=1)
        ax.text(w[k], max(vs) * 1.02, k.split('_')[0].upper() + ' line', fontsize=8, ha='center')
    for k in ('cw5_stop', 'sig_stop'):
        ax.axvline(w[k], color='#c0392b', lw=1.2)
        ax.text(w[k], max(vs) * 1.08, 'stop line ' + ('5' if 'cw' in k else '10'), fontsize=8,
                ha='center', color='#c0392b')
    for src, t, pos, line in stops:
        ax.plot(pos, 0, 'o', color='#c0392b')
    ax.set_ylabel('speed [m/s]')
    ax.set_title('course_sim: speed along the lap (front wheel position)')
    ax.set_ylim(-0.05, max(vs) * 1.15)
    ax2.step(xs, stages, where='post', color='#2e8b57')
    ax2.set_ylabel('stage')
    ax2.set_yticks(range(1, 13))
    ax2.set_xlabel('front wheel position along the track [m]')
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f'그림: {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--v-max', type=float, default=1.0, help='차선 주행 속도 (가짜 controller)')
    ap.add_argument('--v-boost', type=float, default=1.6, help='3번 자유 속도 구간 속도')
    ap.add_argument('--stopline-gap', type=float, default=0.07,
                    help='가짜 트랙의 정지선→줄무늬 간격 (설정값과 다르게 해서 영향 보기)')
    ap.add_argument('--green-after', type=float, default=2.0, help='신호등 앞 정지 후 초록까지 (s)')
    ap.add_argument('--max-time', type=float, default=90.0)
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    rec, stops, nodes, w = run(args)
    report(rec, stops, nodes, w)
    if not args.no_plot:
        try:
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
            os.makedirs(out, exist_ok=True)
            plot(rec, stops, w, os.path.join(out, 'course_sim.png'))
        except ImportError:
            print('그림은 matplotlib 필요: pip install matplotlib')


if __name__ == '__main__':
    main()
