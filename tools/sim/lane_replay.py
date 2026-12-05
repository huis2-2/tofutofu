#!/usr/bin/env python3
"""bag 재생 (open-loop): 기록된 /lane/path · /lane/target · /encoder/* 를 지금 control_core 에 넣어 조향을 다시 계산.

차는 기록된 대로 움직이므로 '그 순간 새 코드라면 몇 도를 냈을까'만 본다 (폐루프는 lane_sim.py).

  pip install mcap mcap-ros2-support matplotlib     # bag(mcap) 을 읽을 때만 필요
  python3 tools/sim/lane_replay.py datasets/bags/run_xxx/run_xxx_0.mcap --from 30 --to 40 --plot
  python3 tools/sim/lane_replay.py run.mcap --from 49.5 --to 52 --save tools/sim/fixtures/xxx.npz   # 회귀 테스트용 조각
  python3 tools/sim/lane_replay.py tools/sim/fixtures/xxx.npz --compare old_control_core.py old_lane.yaml --plot

시간(--from/--to)은 bag 첫 메시지부터 초. 출력 그림: tools/sim/out/lane_replay.png
"""

import argparse
import bisect
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_sim  # noqa: E402
from autorace_lane.lane_core import T_HEADING, T_LAT, T_LEFT, T_RIGHT, T_VALID, TARGET_LEN  # noqa: E402

PATH_N = 16


def read_mcap(path, t_from=0.0, t_to=1e9):
    """mcap → dict(t, target, path, age, speed, odo). t 는 bag 시작부터 초."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    topics = ['/lane/target', '/lane/path', '/encoder/speed', '/encoder/distance']
    raw = {k: [] for k in topics}
    t0 = None
    with open(path, 'rb') as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        summ = r.get_summary()
        if summ is not None and summ.statistics is not None:
            t0 = summ.statistics.message_start_time * 1e-9     # bag 첫 메시지 (이미지 포함)
        for _, ch, msg, ros in r.iter_decoded_messages(topics=topics):
            t = msg.log_time * 1e-9
            t0 = t if t0 is None else t0
            if ch.topic == '/lane/target':
                raw[ch.topic].append((t, list(ros.data)))
            elif ch.topic == '/lane/path':
                st = ros.header.stamp.sec + ros.header.stamp.nanosec * 1e-9
                raw[ch.topic].append((t, st, np.array([[p.pose.position.x, p.pose.position.y] for p in ros.poses])))
            else:
                raw[ch.topic].append((t, float(ros.data)))
    sp_t = [x[0] for x in raw['/encoder/speed']]
    od_t = [x[0] for x in raw['/encoder/distance']]
    out = {k: [] for k in ('t', 'target', 'path', 'age', 'speed', 'odo')}
    # lane_node 는 path 를 먼저, target 을 바로 뒤에 낸다 → 같은 순번끼리 짝
    for (tt, tg), (_, st, pth) in zip(raw['/lane/target'], raw['/lane/path']):
        if not t_from <= tt - t0 <= t_to:
            continue
        tg = (list(tg) + [0.0] * TARGET_LEN)[:TARGET_LEN]
        P = np.full((PATH_N, 2), np.nan)
        if len(pth):
            idx = np.linspace(0, len(pth) - 1, PATH_N).round().astype(int)
            P = pth[idx]
        j = max(0, bisect.bisect_right(sp_t, tt) - 1)
        k = max(0, bisect.bisect_right(od_t, tt) - 1)
        out['t'].append(tt - t0)
        out['target'].append(tg)
        out['path'].append(P)
        out['age'].append(tt - st if st > 0 else np.nan)
        out['speed'].append(raw['/encoder/speed'][j][1] if sp_t else 0.0)
        out['odo'].append(raw['/encoder/distance'][k][1] if od_t else 0.0)
    return {k: np.array(v, np.float64) for k, v in out.items()}


def load(path, t_from=0.0, t_to=1e9):
    if path.endswith('.npz'):
        d = dict(np.load(path))
        sel = (d['t'] >= t_from) & (d['t'] <= t_to)
        return {k: v[sel] for k, v in d.items()}
    return read_mcap(path, t_from, t_to)


def replay(data, controller=None, yaml_path=lane_sim.LANE_YAML):
    """기록을 컨트롤러에 차례로 넣는다. 반환: 프레임마다 dict (t, valid, steer, speed_cmd, info)."""
    cc = lane_sim.load_control_module(controller)
    _, cp = lane_sim.load_params(yaml_path, cc)
    ctrl = cc.LaneController(cp)
    import inspect
    sig = inspect.signature(ctrl.step).parameters
    takes_age = 'age' in sig or any(v.kind == v.VAR_KEYWORD for v in sig.values())
    rows, last = [], None
    for i in range(len(data['t'])):
        t, tg, P = data['t'][i], data['target'][i], data['path'][i]
        valid = tg[T_VALID] > 0.5 and np.isfinite(P).all()
        single = valid and (tg[T_LEFT] > 0.5) != (tg[T_RIGHT] > 0.5)
        dt = 0.033 if last is None else min(0.2, max(1e-3, t - last))
        last = t
        kw = dict(lat=tg[T_LAT] if valid else None, hint=None, odo=float(data['odo'][i]),
                  single=single, only_line=((1 if tg[T_LEFT] > 0.5 else -1) if single else 0))
        if takes_age and np.isfinite(data['age'][i]):
            kw['age'] = float(data['age'][i])
        v, steer, info = ctrl.step(t, dt, valid, P if valid else None, tg[T_HEADING] if valid else 0.0,
                                   float(data['speed'][i]), False, **kw)
        rows.append({'t': t, 'valid': valid, 'single': single, 'steer': steer, 'speed_cmd': v, 'info': info,
                     'speed': float(data['speed'][i])})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help='bag .mcap 또는 --save 로 만든 .npz')
    ap.add_argument('--from', dest='t_from', type=float, default=0.0)
    ap.add_argument('--to', dest='t_to', type=float, default=1e9)
    ap.add_argument('--save', help='잘라낸 기록을 .npz 로 저장 (회귀 테스트 조각)')
    ap.add_argument('--compare', nargs=2, metavar=('CONTROL_CORE_PY', 'LANE_YAML'), help='다른 코드와 비교')
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args(argv)
    data = load(a.source, a.t_from, a.t_to)
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        np.savez_compressed(a.save, **data)
        print(f'{a.save}: {len(data["t"])} 프레임')
    new = replay(data)
    old = replay(data, *a.compare) if a.compare else None
    n_inv = sum(not r['valid'] for r in new)
    print(f'{len(new)} 프레임 (차선 놓침 {n_inv}), 새 코드 조향 범위 {math.degrees(min(r["steer"] for r in new)):+.1f}° ~ '
          f'{math.degrees(max(r["steer"] for r in new)):+.1f}°')
    if old:
        diff = np.array([r['steer'] - o['steer'] for r, o in zip(new, old)])
        print(f'비교 코드와 조향 차이 |중간| {math.degrees(np.median(np.abs(diff))):.1f}°, 최대 {math.degrees(np.max(np.abs(diff))):.1f}°')
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 4))
        t = [r['t'] for r in new]
        ax.plot(t, [math.degrees(r['steer']) for r in new], 'b.-', ms=3, label='now')
        if old:
            ax.plot(t, [math.degrees(r['steer']) for r in old], 'r.-', ms=3, label='compare')
        ax.plot(t, [100 * r['speed'] / 10 for r in new], 'g-', label='speed (×10 cm/s)')
        for r in new:
            if not r['valid']:
                ax.axvspan(r['t'] - 0.03, r['t'] + 0.03, color='0.85')
        ax.set_ylabel('steer deg (+left)')
        ax.grid(True)
        ax.legend()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'lane_replay.png')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=100, bbox_inches='tight')
        print(out)


if __name__ == '__main__':
    main()
