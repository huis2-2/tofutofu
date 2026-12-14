#!/usr/bin/env python3
"""라바콘 S자 시뮬레이션 (ROS 없이): cone_ws 의 실제 ConeCourse 코드 + cone.yaml 값으로 S자 콘 통과.

가짜인 것: 차량 (자전거 모델, 명령 속도·조향 그대로. 콘 거리 = 차 중심선 - 차 폭/2 - 콘 반지름 근사), 카메라 (앞 0.35~1.8 m, ±50° 안의 콘을
           위치 잡음 noise 로 관측. YOLO 박스 → 지면 변환 오차를 흉내)
보는 것  : 끝까지 통과하는지, 차 몸통과 콘 최소 거리, 통로 중앙에서 얼마나 벗어나는지

  python3 tools/sim/cone_sim.py                          # 기본 S자 → tools/sim/out/cone_sim.png
  python3 tools/sim/cone_sim.py --amp 0.5 --period 2.4   # 더 급한 S (최소 회전 반경 0.71 m 넘으면 실패)
  python3 tools/sim/cone_sim.py --speed 0.8 --noise 0.04 # 빠르게 / 카메라 오차 크게
  python3 tools/sim/cone_sim.py --half 0.22 --spacing 0.35   # 통로 폭/2, 콘 간격 (실제 배치 재서 넣기)
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ros_stubs  # noqa: E402


def s_course(n, spacing, half, amp, period):
    """S자 콘 두 줄. 중앙선 y = amp * sin(2π(x-0.6)/period)."""
    xs = 0.6 + spacing * np.arange(n)
    k = 2 * np.pi / period
    f = lambda x: amp * np.sin(k * (x - 0.6))  # noqa: E731
    df = amp * k * np.cos(k * (xs - 0.6))
    nrm = np.column_stack([-df, np.ones_like(xs)]) / np.sqrt(1 + df ** 2)[:, None]
    c = np.column_stack([xs, f(xs)])
    return c + half * nrm, c - half * nrm, f


def run(args):
    ros_stubs.install()
    ros_stubs.load_params()
    from autorace_cone.core import ConeCourse, ConeMap
    P = ros_stubs.Node.PARAMS.get('cone_node', {})
    g = lambda k, d: P.get(k, d)  # noqa: E731
    wb = float(g('wheelbase', 0.26))
    cc = ConeCourse(
        wheelbase=wb, roi_x=(g('roi_x_min', -0.3), g('roi_x_max', 2.0)), roi_y=g('roi_y', 1.2),
        lookahead=args.lookahead if args.lookahead else g('lookahead', 0.6),
        half_gap=g('half_gap', 0.25), min_cones=g('min_cones', 1),
        exit_distance=g('exit_distance', 0.6),
        speed=args.speed if args.speed else g('speed', 0.5), max_steer=g('max_steer', 0.349),
        steer_filter=g('steer_filter', 0.5), steer_gain=g('steer_gain', 1.0),
        max_steer_step=g('max_steer_step', 0.0), lock_sides=g('lock_sides', False),
        blind_speed=g('blind_speed', 0.25), start_max_y=g('start_max_y', 0.6), require_yolo=False, link_max=g('link_max', 0.7),
        max_turn_deg=g('max_turn_deg', 75.0),
        seen_x=g('seen_x', -0.05), min_target_x=g('min_target_x', 0.0),
        min_row_sep=g('min_row_sep', 0.0), row_tol=g('row_tol', 0.12), pair_max=g('pair_max', 0.0), lidar_create=g('lidar_create', False), lidar_create_max_x=g('lidar_create_max_x', 1.2), seen_max_y=g('seen_max_y', 0.0), blind_exit_distance=g('blind_exit_distance', 0.0),
        body=(g('body_x_min', -0.10), g('body_x_max', 0.34), g('body_half_width', 0.0)),
        cone_map=ConeMap(wb, assoc_dist=g('assoc_dist', 0.12), min_hits=g('min_hits', 2),
                         side_lock_votes=g('side_lock_votes', 3)))
    left, right, f = s_course(args.n, args.spacing, args.half, args.amp, args.period)
    world = np.vstack([left, right])
    rng = np.random.default_rng(args.seed)
    x = y = yaw = s = 0.0
    dt = 1.0 / 30.0
    traj, min_clear, worst_off, ran = [], 9.0, 0.0, False
    for _ in range(int(60 / dt)):
        c, sn = math.cos(yaw), math.sin(yaw)
        rel = world - [x, y]
        veh = np.column_stack([c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]])
        vis = (veh[:, 0] > 0.35) & (veh[:, 0] < 1.8) & (np.abs(np.arctan2(veh[:, 1], veh[:, 0])) < 0.87)
        obs = veh[vis] + rng.normal(0, args.noise, (int(vis.sum()), 2))
        out = cc.step(s, obs, None, course_known=True)
        if out is None:
            if ran:
                break
            v, steer = cc.speed, 0.0
        else:
            ran = True
            v, steer = out
        x += v * dt * math.cos(yaw)
        y += v * dt * math.sin(yaw)
        yaw += v * dt * math.tan(steer) / wb
        s += v * dt
        traj.append((x, y, yaw))
        for t in np.linspace(-args.car_rear, args.car_front, 8):
            px, py = x + t * math.cos(yaw), y + t * math.sin(yaw)
            min_clear = min(min_clear, float(np.min(np.hypot(world[:, 0] - px, world[:, 1] - py))))
        if 0.8 < x < left[-1, 0] - 0.3:
            worst_off = max(worst_off, abs(y - f(x)))
    # 통과 = 차 앞 끝이 마지막 콘을 지난 뒤 종료 (12-09 seen_x 0.4: 마지막 콘 옆에서 일찍 끝내 차선이 우커브를 바로 잡게)
    print("앞끝-마지막콘", round(x + args.car_front * math.cos(yaw) - max(left[-1, 0], right[-1, 0]), 3), "최종 reason", cc.reason)
    passed = ran and x + args.car_front * math.cos(yaw) > max(left[-1, 0], right[-1, 0])
    body_clear = min_clear - args.car_half_width - args.cone_radius
    kappa = args.amp * (2 * np.pi / args.period) ** 2
    print(f'S자: 진폭 {args.amp} m, 주기 {args.period} m, 통로 폭 {2 * args.half:.2f} m, 콘 간격 {args.spacing} m')
    print(f'  통로 중앙선 최소 회전 반경 {1 / kappa:.2f} m  (차 최소 약 {wb / math.tan(g("max_steer", 0.349)):.2f} m)')
    print(f'  통과: {"✅" if passed else "❌"}   차 몸통 ↔ 콘 최소 거리 {100 * body_clear:.1f} cm '
          f'{"✅" if body_clear > 0.02 else "❌ (닿음)"}   중앙에서 최대 {100 * worst_off:.1f} cm')
    return left, right, f, np.array(traj), passed, body_clear


def plot(left, right, f, traj, args, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4.5))
    xs = np.linspace(0, left[-1, 0] + 0.5, 300)
    ax.plot(xs, f(xs), color='0.7', ls='--', lw=1, label='corridor center')
    ax.scatter(*left.T, marker='^', s=60, color='#e67e22', label='cones (left)')
    ax.scatter(*right.T, marker='^', s=60, color='#c0392b', label='cones (right)')
    if len(traj):
        ax.plot(traj[:, 0], traj[:, 1], color='#1f5fbf', lw=2, label='car (rear axle)')
        for x, y, yaw in traj[::25]:   # 차 몸통 사각형
            cs, sn = math.cos(yaw), math.sin(yaw)
            pts = np.array([[-args.car_rear, -args.car_half_width], [args.car_front, -args.car_half_width],
                            [args.car_front, args.car_half_width], [-args.car_rear, args.car_half_width],
                            [-args.car_rear, -args.car_half_width]])
            ax.plot(x + cs * pts[:, 0] - sn * pts[:, 1], y + sn * pts[:, 0] + cs * pts[:, 1],
                    color='#1f5fbf', lw=0.6, alpha=0.5)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(f'cone_sim: amp {args.amp} m, period {args.period} m, speed {args.speed or "yaml"} m/s')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f'그림: {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--amp', type=float, default=0.35, help='S 진폭 (m)')
    ap.add_argument('--period', type=float, default=3.0, help='S 한 주기 길이 (m)')
    ap.add_argument('--half', type=float, default=0.27, help='통로 폭 / 2 (m)')
    ap.add_argument('--spacing', type=float, default=0.3, help='같은 줄 콘 간격 (m)')
    ap.add_argument('--n', type=int, default=16, help='줄당 콘 개수')
    ap.add_argument('--speed', type=float, default=0.0, help='0 = cone.yaml 값')
    ap.add_argument('--lookahead', type=float, default=0.0, help='0 = cone.yaml 값')
    ap.add_argument('--noise', type=float, default=0.02, help='카메라 콘 위치 잡음 (m)')
    ap.add_argument('--car-front', type=float, default=0.33, help='뒷바퀴 축 → 앞 끝')
    ap.add_argument('--car-rear', type=float, default=0.08, help='뒷바퀴 축 → 뒤 끝')
    ap.add_argument('--car-half-width', type=float, default=0.10, help='차 폭 / 2')
    ap.add_argument('--cone-radius', type=float, default=0.03, help='콘 바닥 반지름 (실측해서)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-plot', action='store_true')
    args = ap.parse_args()
    left, right, f, traj, _, _ = run(args)
    if not args.no_plot:
        try:
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
            os.makedirs(out, exist_ok=True)
            plot(left, right, f, traj, args, os.path.join(out, 'cone_sim.png'))
        except ImportError:
            print('그림은 matplotlib 필요: pip install matplotlib')


if __name__ == '__main__':
    main()
