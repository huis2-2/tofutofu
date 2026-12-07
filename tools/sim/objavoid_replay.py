#!/usr/bin/env python3
"""실차 rosbag 을 장애물 노드(objavoid_ws node.py + core.py)에 그대로 넣어 판단을 다시 뽑는다 (ROS 없이).

bag 의 /scan, /yolo/detections, /lane/target, /lane/path, /mission/lane, /drive/cmd, /encoder/distance,
/course/stage, /cone/active 를 기록된 시각 순서대로 노드 콜백에 넣고, 30 Hz 로 tick 한다.
시계(time.monotonic)는 bag 시각으로 바꿔 끼운다.

  pip install rosbags numpy pyyaml opencv-python-headless   # lane_ws GroundModel 이 cv2 를 씀
  python3 tools/sim/objavoid_replay.py ~/bags/run_20261207_141204 --from 45 --to 100
  python3 tools/sim/objavoid_replay.py BAG --set lookahead=0      # 파라미터 바꿔서 비교

주의: 열린 루프다. 차는 bag 에 기록된 대로 움직이므로, 다시 뽑은 판단이 실차와 달라지는 순간부터는
"그 판단을 했으면 차가 어떻게 움직였을지"는 알 수 없다. 갈라지는 첫 순간의 판단만 믿을 것.
bag 에 /objavoid/state 가 있으면 실차 판단도 같이 찍는다 (같은 코드면 거의 같아야 함 → 재생이 맞는지 확인).
"""

import argparse
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ros_stubs  # noqa: E402

FEED = ['/scan', '/yolo/detections', '/lane/target', '/lane/path', '/mission/lane', '/drive/cmd',
        '/encoder/distance', '/course/stage', '/cone/active', '/yolo/fixed_obstacle', '/lane/reacquired']


class Clock:
    now = 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--from', dest='t_from', type=float, default=0.0, help='출력 시작 (bag 시작 기준 s)')
    ap.add_argument('--to', type=float, default=1e9)
    ap.add_argument('--set', action='append', default=[], help='파라미터 덮어쓰기 이름=값 (여러 번)')
    ap.add_argument('--dump', type=float, action='append', default=[],
                    help='이 시각(s)에 장애물 지도·LiDAR 차로별 점 개수를 찍기 (여러 번)')
    ap.add_argument('--all', action='store_true', help='판단이 같아도 앞막힘 값이 바뀌면 다 찍기 (기본: 이유가 바뀔 때만)')
    args = ap.parse_args()

    import yaml
    from rosbags.highlevel import AnyReader

    ros_stubs.install()
    ros_stubs.load_params()
    lane = ros_stubs.Node.PARAMS.setdefault('/**', {})
    lane['calib_file'] = os.path.join(ros_stubs.ROOT, 'lane_ws/src/autorace_lane/config/camera_calib.yaml')
    for kv in args.set:
        k, v = kv.split('=', 1)
        ros_stubs.Node.PARAMS.setdefault('objavoid_node', {})[k] = yaml.safe_load(v)
    time.monotonic = lambda: Clock.now     # 노드·core 가 쓰는 시계를 bag 시각으로

    from autorace_objavoid.node import ObjAvoidNode
    node = ObjAvoidNode()
    if node.ground is None:
        print('경고: 카메라 지면 모델 없음 (lane_ws) → LiDAR 로만 판단')

    out = node.pubs['/objavoid/state'].msgs
    cmd = node.pubs['/mission/objavoid/command_05'].msgs
    chg = node.pubs['/lane/change'].msgs
    rows = []

    dumps = sorted(args.dump)

    def dump(t):
        import numpy as np
        c = node.core
        rows.append((t, 'dump', f'상태 {c.state} {c.reason} 차로 {getattr(c, "lane_idx", "-")} '
                                f'경계 L={c.left.get(c.last_s)} R={c.right.get(c.last_s)}'))
        obs = c.map.bounds()
        lane = c._lane_rects(obs) if len(obs) and hasattr(c, '_lane_rects') else obs
        for o, l in zip(obs, lane):
            rows.append((t, 'dump', f'  박스 x {o[0]:.2f}~{o[1]:.2f}  y {o[2]:+.2f}~{o[3]:+.2f}  '
                                    f'(차선 기준 y {l[2]:+.2f}~{l[3]:+.2f})'))
        pts = node.pts
        if len(pts):
            lp = c._lane_pts(pts) if hasattr(c, '_lane_pts') else pts
            for side in (2, 1, 0, -1, -2):
                m = (np.abs(lp[:, 1] - side * c.w) < 0.2) & (lp[:, 0] > 0) & (lp[:, 0] < 3.5)
                if m.any():
                    rows.append((t, 'dump', f'  LiDAR 차로 {side:+d}: 점 {int(m.sum())}개, '
                                            f'x {lp[m, 0].min():.2f}~{lp[m, 0].max():.2f}'))

    def tick(t):
        Clock.now = t
        n0, c0, k0 = len(out), len(cmd), len(chg)
        node.tick()
        for td in list(dumps):
            if t >= td:
                dumps.remove(td)
                dump(t)
        if args.t_from <= t <= args.to:
            for m in out[n0:]:
                rows.append((t, 'replay', m.data))
            for m in chg[k0:]:
                rows.append((t, 'replay', f'/lane/change {m.data}'))

    with AnyReader([Path(args.bag)]) as r:
        t0 = r.start_time
        conns = [c for c in r.connections if c.topic in FEED + ['/objavoid/state']]
        has_reacq = any(c.topic == '/lane/reacquired' for c in r.connections)
        dt = 1 / float(ros_stubs.Node.PARAMS.get('objavoid_node', {}).get('rate', 30.0))
        next_tick = None
        for c, t_ns, raw in r.messages(connections=conns):
            t = (t_ns - t0) * 1e-9
            if t > args.to + 1:
                break
            if next_tick is None:
                next_tick = t
            while next_tick <= t:
                tick(next_tick)
                next_tick += dt
            msg = r.deserialize(raw, c.msgtype)
            if c.topic == '/objavoid/state':
                if args.t_from <= t <= args.to:
                    rows.append((t, 'car', msg.data))
                continue
            Clock.now = t
            node.feed(c.topic, msg)
            if c.topic == '/lane/target' and not has_reacq and node.awaiting_lane:
                # /lane/reacquired 가 bag 에 없음 → 차선 노드가 다음 프레임에 다시 잡았다고 봄
                node.on_reacquired(msg)

    last = {}
    for t, who, text in rows:
        key = text if args.all else text.split(' | 카메라')[0] + text.split(' | 탈락')[-1].split(' | v=')[0]
        if not args.all and last.get(who) == key:
            continue
        last[who] = key
        print(f'{t:7.2f} {who:6s} {text}')


if __name__ == '__main__':
    main()
