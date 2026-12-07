#!/usr/bin/env python3
"""3차선 장애물 회피 시뮬 (ROS 없이): objavoid_ws 의 실제 ObjAvoid 코드 + objavoid.yaml 값.

가짜인 것: 차 (자전거 모델, 조향 지연 steer_tau), 차선 노드 (목표 차로 중앙을 Pure Pursuit. /lane/change 로 목표 차로 이동.
           경계: 1차선 왼쪽 노란 실선 / 차로 사이 점선 / 3차선 오른쪽 흰 실선은 경계 클래스가 아니라 안 잡힘.
           --right-lost: 1차선에서 오른쪽 점선도 못 잡음 = 12-07 bag 141204·142915 에서 실제로 그랬음),
           카메라 (박스 앞면을 앞 0.3 m ~ cam_max_range, ±50° 안에서 잡음 섞어 관측), LiDAR (박스 둘레 점, 가림 무시)
보는 것  : 박스 충돌, 도로 이탈, 끝까지 가는지, 멈춰 있던 시간, 박스를 다 지난 뒤 가운데 차로인지

  python3 tools/sim/objavoid_sim.py                 # 무작위 배치 50 개 요약
  python3 tools/sim/objavoid_sim.py --seed 7 --plot # 한 배치 그림 → tools/sim/out/objavoid_sim.png
  python3 tools/sim/objavoid_sim.py --no-center     # 가운데 차로 기본 끄고 비교
"""

import argparse
import inspect
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ros_stubs  # noqa: E402

BOX_DEPTH, BOX_WIDTH = 0.20, 0.30


def layout(rng, n=5, x0=3.0, gap=(0.8, 2.0)):
    """박스 n 개: 앞뒤 간격 gap 범위 무작위, 차로 무작위 (1 왼쪽 ~ 3 오른쪽)."""
    xs = x0 + np.cumsum(rng.uniform(gap[0], gap[1], n)) - gap[0]
    return [(float(x), int(rng.integers(1, 4))) for x in xs]


def make_core(args):
    ros_stubs.install()
    ros_stubs.load_params()
    from autorace_objavoid.core import ObjAvoid, ObstacleMap
    P = ros_stubs.Node.PARAMS.get('objavoid_node', {})
    g = lambda k, d: P.get(k, d)  # noqa: E731
    wb = float(g('wheelbase', 0.26))
    keys = ['lane_width', 'front', 'check_dist', 'corridor_half', 'min_points', 'change_cooldown',
            'exit_distance', 'avoid_speed', 'require_dashed', 'prefer', 'stop_gap', 'side_near',
            'boundary_hold', 'settle_lat', 'settle_frames', 'change_timeout', 'change_seconds',
            'stall_seconds', 'turn_radius', 'car_front', 'car_rear', 'two_lane', 'never_stop',
            'lane_frame', 'no_path_creep_gap', 'center_confirm', 'center_max_bend', 'imminent_dist']
    accepted = inspect.signature(ObjAvoid.__init__).parameters
    kw = {k: P[k] for k in keys if k in P and k in accepted}
    core = ObjAvoid(wheelbase=wb, obstacle_map=ObstacleMap(
        wb, assoc_dist=g('assoc_dist', 0.2), min_hits=args.min_hits or g('min_hits', 2),
        box_depth=g('box_depth', 0.2)), **kw)
    return core, wb, float(g('lane_width', 0.62)), float(g('watch_speed', 0.6)), float(g('cam_max_range', 2.0))


def to_vehicle(px, py, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(px) - x, np.asarray(py) - y
    return c * dx + s * dy, -s * dx + c * dy


def run(boxes, args, record=False):
    core, wb, W, watch_speed, cam_range = make_core(args)
    if args.cam_range:
        cam_range = args.cam_range
    params = inspect.signature(core.step).parameters   # 예전 코드(main)와 비교할 때 없는 인자는 빼고
    yc = lambda lane: (2 - lane) * W  # noqa: E731   1차선 = 왼쪽 (+y)
    rng = np.random.default_rng(args.seed + 1000)
    x, y, yaw, steer_act, s = 0.0, yc(args.start_lane), 0.0, 0.0, 0.0
    tl = args.start_lane          # 차선 노드가 따라가는 차로
    blind = 0                     # /lane/change 0 뒤 재획득까지 프레임
    dt = 1 / 30
    v_lane = args.lane_speed
    hits, off, stop_t, traj, events = set(), False, 0.0, [], []
    bx = np.array([b[0] for b in boxes])
    by = np.array([yc(b[1]) for b in boxes])
    perim = []
    for t in np.linspace(-0.5, 0.5, 9):
        perim += [(t * BOX_DEPTH, -BOX_WIDTH / 2), (t * BOX_DEPTH, BOX_WIDTH / 2),
                  (-BOX_DEPTH / 2, t * BOX_WIDTH), (BOX_DEPTH / 2, t * BOX_WIDTH)]
    perim = np.array(perim)
    car_outline = np.array([(px, py) for px in np.linspace(-args.car_rear, args.car_front, 9)
                            for py in (-args.car_half, args.car_half)] +
                           [(px, py) for px in (-args.car_rear, args.car_front)
                            for py in np.linspace(-args.car_half, args.car_half, 5)])
    x_end = bx.max() + 2.0
    steer_cmd = 0.0
    for i in range(int(args.time / dt)):
        now = i * dt
        # --- 차선 노드 ---
        c, sn = math.cos(yaw), math.sin(yaw)
        dy = yc(tl) - y

        def lane_y_at(vx):
            dx = (vx - sn * dy) / c
            return -sn * dx + c * dy
        lat = lane_y_at(0.55)
        ld = 0.5
        lane_steer = float(np.clip(math.atan(2 * wb * lane_y_at(ld) / ld ** 2), -0.349, 0.349))
        path = np.array([[vx, lane_y_at(vx)] for vx in np.linspace(0.40, 1.2, 12)])
        aligned = abs(lat) < 0.2 and abs(yaw) < 0.35 and blind == 0
        left_tr = aligned
        left_dash = tl != 1
        right_tr = aligned and tl != 3 and not (args.right_lost and tl == 1)
        right_dash = True
        lat_out = lat if blind == 0 else None
        blind = max(0, blind - 1)
        # --- 센서 ---
        fx, fy_r = to_vehicle(bx - BOX_DEPTH / 2, by - BOX_WIDTH / 2, x, y, yaw)
        _, fy_l = to_vehicle(bx - BOX_DEPTH / 2, by + BOX_WIDTH / 2, x, y, yaw)
        mx, my = to_vehicle(bx - BOX_DEPTH / 2, by, x, y, yaw)
        vis = (mx > 0.3) & (np.hypot(mx, my) < cam_range) & (np.abs(np.arctan2(my, mx)) < 0.87)
        cam = np.column_stack([mx, np.minimum(fy_r, fy_l), np.maximum(fy_r, fy_l)])[vis]
        cam = cam + rng.normal(0, args.noise, cam.shape)
        wx = (bx[:, None] + perim[None, :, 0]).ravel()
        wy = (by[:, None] + perim[None, :, 1]).ravel()
        lx, ly = to_vehicle(wx, wy, x, y, yaw)
        near = np.hypot(lx - 0.26, ly) < 3.0
        pts = np.column_stack([lx, ly])[near]
        # --- objavoid ---
        extra = {k: v for k, v in (('lane_path', path), ('center', not args.no_center)) if k in params}
        v, change = core.step(s, pts, left_dash, right_dash, v_lane, True, course_known=True, cam_obs=cam,
                              lat=lat_out, lane_ok=True, steer=steer_cmd, left_tracked=left_tr,
                              right_tracked=right_tr, now=now, scan_fresh=True, **extra)
        if core.info.get('cancel_change'):
            tl = int(np.clip(round(2 - y / W), 1, 3))
            blind = 3
            events.append((x, 'reacquire'))
        elif change:
            tl = int(np.clip(tl - change, 1, 3))
            events.append((x, f'{core.reason} {change:+d}'))
        if v is None:
            speed, steer_cmd = min(v_lane, watch_speed), lane_steer
        else:
            speed = v
            steer_cmd = core.planned_steer if core.planned_steer is not None else lane_steer
        # --- 차 ---
        steer_act += (1 - math.exp(-dt / args.steer_tau)) * (steer_cmd - steer_act)
        x += speed * dt * math.cos(yaw)
        y += speed * dt * math.sin(yaw)
        yaw += speed * dt * math.tan(steer_act) / wb
        s += speed * dt
        if speed == 0.0:
            stop_t += dt
        c, sn = math.cos(yaw), math.sin(yaw)
        ox = x + c * car_outline[:, 0] - sn * car_outline[:, 1]
        oy = y + sn * car_outline[:, 0] + c * car_outline[:, 1]
        for k in range(len(boxes)):
            inside = (np.abs(ox - bx[k]) < BOX_DEPTH / 2) & (np.abs(oy - by[k]) < BOX_WIDTH / 2)
            if inside.any():
                hits.add(k)
        if np.abs(oy).max() > 1.5 * W:
            off = True
        if record:
            traj.append((x, y, yaw, speed))
        if x > x_end:
            break
    lane_now = int(np.clip(round(2 - y / W), 1, 3))
    return dict(done=x > x_end, hits=len(hits), off=off, stop=stop_t, lane=lane_now, x=x,
                traj=np.array(traj), events=events)


def plot(boxes, res, args, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    W = 0.62
    fig, ax = plt.subplots(figsize=(14, 3.6))
    xe = max(b[0] for b in boxes) + 2.5
    ax.plot([0, xe], [1.5 * W] * 2, color='#d4a017', lw=3, label='yellow solid')
    ax.plot([0, xe], [-1.5 * W] * 2, color='0.4', lw=3)
    for yy in (0.5 * W, -0.5 * W):
        ax.plot([0, xe], [yy] * 2, color='0.6', lw=1.5, ls=(0, (4, 4)))
    for bxx, lane in boxes:
        ax.add_patch(plt.Rectangle((bxx - BOX_DEPTH / 2, (2 - lane) * W - BOX_WIDTH / 2), BOX_DEPTH, BOX_WIDTH,
                                   color='#333'))
    t = res['traj']
    if len(t):
        ax.plot(t[:, 0], t[:, 1], color='#1f5fbf', lw=2, label='car (rear axle)')
        stop = t[:, 3] == 0
        ax.scatter(t[stop, 0], t[stop, 1], s=6, color='#c0392b', label='stopped')
    for ex, label in res['events']:
        ax.annotate(label, (ex, 1.6 * W), fontsize=7, rotation=30)
    ax.set_aspect('equal')
    ax.set_ylim(-1.2, 1.5)
    ax.set_title(f'objavoid_sim seed {args.seed}: hits {res["hits"]}, stopped {res["stop"]:.1f} s, '
                 f'final lane {res["lane"]}')
    ax.legend(loc='lower right', fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'그림: {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=None, help='한 배치만 (없으면 --n 개 요약)')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--gap-min', type=float, default=0.8, help='박스 앞뒤 간격 최소 (m)')
    ap.add_argument('--gap-max', type=float, default=2.0, help='박스 앞뒤 간격 최대 (m)')
    ap.add_argument('--start-lane', type=int, default=1, help='3차선 들어설 때 차로 (실제로는 1)')
    ap.add_argument('--right-lost', type=int, default=1, help='1차선에서 오른쪽 점선 못 잡음 (bag 그대로 = 1)')
    ap.add_argument('--no-center', action='store_true', help='가운데 차로 기본 끔')
    ap.add_argument('--lane-speed', type=float, default=0.8)
    ap.add_argument('--noise', type=float, default=0.02)
    ap.add_argument('--steer-tau', type=float, default=0.08)
    ap.add_argument('--time', type=float, default=40.0)
    ap.add_argument('--car-front', type=float, default=0.33)
    ap.add_argument('--car-rear', type=float, default=0.08)
    ap.add_argument('--car-half', type=float, default=0.10)
    ap.add_argument('--cam-range', type=float, default=0.0, help='카메라 장애물 거리 (0 = objavoid.yaml cam_max_range)')
    ap.add_argument('--min-hits', type=int, default=0, help='0 = objavoid.yaml min_hits')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()
    seeds = [args.seed] if args.seed is not None else list(range(args.n))
    ok = hit = off = stuck = center = 0
    stops = []
    for sd in seeds:
        args.seed = sd
        boxes = layout(np.random.default_rng(sd), gap=(args.gap_min, args.gap_max))
        res = run(boxes, args, record=args.plot)
        good = res['done'] and not res['hits'] and not res['off']
        ok += good
        hit += res['hits'] > 0
        off += res['off']
        stuck += not res['done']
        center += res['lane'] == 2
        stops.append(res['stop'])
        if len(seeds) == 1 or not good:
            print(f'seed {sd:3d}: 박스 {[(round(b[0], 1), b[1]) for b in boxes]} → '
                  f'{"완주" if res["done"] else f"못 감 (x={res[chr(120)]:.1f})"} 충돌 {res["hits"]} '
                  f'이탈 {res["off"]} 정지 {res["stop"]:.1f}s 마지막 차로 {res["lane"]}')
        if args.plot:
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
            os.makedirs(out, exist_ok=True)
            plot(boxes, res, args, os.path.join(out, 'objavoid_sim.png'))
    n = len(seeds)
    print(f'{n} 개 중 성공 {ok}  충돌 {hit}  이탈 {off}  못 감 {stuck}  끝에 가운데 차로 {center}  '
          f'평균 정지 {np.mean(stops):.1f}s')


if __name__ == '__main__':
    main()
