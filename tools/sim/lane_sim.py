#!/usr/bin/env python3
"""차선 주행 폐루프 시뮬레이션 (ROS 없이): 실제 lane_core + control_core + lane.yaml 로 트랙을 돈다.

진짜인 것: 카메라 시야 (camera_calib.yaml 의 어안 K·D + 바닥 H 로 마스크 픽셀마다 바닥 좌표 → 트랙 선 위의
           픽셀만 '선'으로), LaneEstimator (차선 추적·2차식·한쪽 선 경로), LaneController (조향·속도)
가짜인 것: 마스크 (선 픽셀을 무작위로 일부 빼서 인식 잡음 흉내), 차량 (자전거 모델 + 서보 지연 + 언더스티어),
           속도 PID (1차 지연), 타이밍 (bag 실측: 차선 계산 약 17 번/초, 카메라 → 경로 약 0.08 s + 카메라 자체 지연)
트랙   : 시계방향 둥근 사각형 (커브는 전부 우회전). 직선 길이·커브 반지름·차선 폭은 옵션

  python3 tools/sim/lane_sim.py                         # 기본 → 결과 표 + tools/sim/out/lane_sim.png
  python3 tools/sim/lane_sim.py --radius 0.625 --v-max 1.5 --understeer 0.03
  python3 tools/sim/lane_sim.py --seeds 10              # 잡음 시드 여러 개로 이탈 횟수
  python3 tools/sim/lane_sim.py --controller /path/to/old_control_core.py --yaml old_lane.yaml   # 예전 코드와 비교

판정: 차 몸통 네 귀퉁이 중 하나가 선 바깥 끝을 넘으면 '이탈', 0.5 초 넘게 멈추면 '정지'.
"""

import argparse
import importlib.util
import math
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LANE_PKG = os.path.join(ROOT, 'lane_ws', 'src', 'autorace_lane')
sys.path.insert(0, LANE_PKG)

from autorace_lane.ground import GroundModel  # noqa: E402
from autorace_lane.lane_core import (T_BIAS, T_HEADING, T_LAT, T_LEFT, T_RIGHT, T_VALID,  # noqa: E402
                                     YELLOW, LaneEstimator, LaneParams)

LANE_YAML = os.path.join(LANE_PKG, 'config', 'lane.yaml')
CALIB = os.path.join(LANE_PKG, 'config', 'camera_calib.yaml')
MASK_W, MASK_H, STRIDE = 320, 240, 2
CAR_FRONT, CAR_REAR, CAR_HALF_W = 0.33, 0.08, 0.10   # 뒷바퀴 축 기준 (parking.yaml 값, 폭은 대략)
LINE_W = 0.025


def load_control_module(path=None):
    if path is None:
        from autorace_lane import control_core
        return control_core
    spec = importlib.util.spec_from_file_location('control_core_alt', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_params(yaml_path, cc):
    with open(yaml_path) as f:
        y = yaml.safe_load(f)
    lane = y.get('lane_node', {}).get('ros__parameters', {})
    ctrl = y.get('controller_node', {}).get('ros__parameters', {})
    lp = LaneParams()
    for k in lp.__dataclass_fields__:
        if k in lane:
            setattr(lp, k, type(getattr(lp, k))(lane[k]))
    cp = cc.ControlParams()
    for k in cp.__dataclass_fields__:
        if k in ctrl:
            setattr(cp, k, float(ctrl[k]))
    return lp, cp


class Track:
    """시계방향 둥근 사각형. sdf(p) = 중앙선에서 바깥(왼쪽) + 거리."""

    def __init__(self, straight_x=3.0, straight_y=2.0, radius=0.625, width=0.50):
        self.r = radius
        self.w = width
        self.hx = straight_x / 2 + radius     # 중앙선 반폭
        self.hy = straight_y / 2 + radius
        self.length = 2 * straight_x + 2 * straight_y + 2 * math.pi * radius

    def sdf(self, p):
        q = np.abs(p) - np.array([self.hx - self.r, self.hy - self.r])
        out = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return out + inside - self.r

    def start_pose(self, lat=0.0):
        # 위쪽 직선 왼쪽 끝 근처, 오른쪽(+x)으로 진행 = 시계방향. 바깥(왼쪽) = +y
        return np.array([-(self.hx - self.r) + 0.3, self.hy + lat]), 0.0

    def centerline(self, step=0.02):
        """중앙선 점들 (월드, 시계방향 진행 순서)."""
        if not hasattr(self, '_cl'):
            ax, ay, r = self.hx - self.r, self.hy - self.r, self.r
            pts = []
            # 위 직선 (왼→오), 오른쪽 위 코너, 오른쪽 직선 (위→아래), ... 시계방향
            for cx, cy, a0, sx, sy, ex, ey in [(ax, ay, math.pi / 2, -ax, ay + r, ax, ay + r),
                                               (ax, -ay, 0.0, ax + r, ay, ax + r, -ay),
                                               (-ax, -ay, -math.pi / 2, ax, -ay - r, -ax, -ay - r),
                                               (-ax, ay, math.pi, -ax - r, -ay, -ax - r, ay)]:
                n = max(2, int(math.hypot(ex - sx, ey - sy) / step))
                pts += [(sx + (ex - sx) * i / n, sy + (ey - sy) * i / n) for i in range(n)]
                m = max(2, int(r * math.pi / 2 / step))
                pts += [(cx + r * math.cos(a0 - math.pi / 2 * i / m), cy + r * math.sin(a0 - math.pi / 2 * i / m))
                        for i in range(m)]
            self._cl = np.array(pts)
        return self._cl

    def true_path(self, pos, th, x_lo=0.30, x_hi=1.5):
        """실제 중앙선을 차 좌표로 (앞쪽 보이는 범위만). 인식이 완벽할 때의 상한 비교용."""
        cl = self.centerline()
        i0 = int(np.argmin(np.linalg.norm(cl - pos, axis=1)))
        idx = (i0 + np.arange(int(2.0 / 0.02))) % len(cl)
        c, s = math.cos(th), math.sin(th)
        q = (cl[idx] - pos) @ np.array([[c, -s], [s, c]])
        q = q[(q[:, 0] >= x_lo) & (q[:, 0] <= x_hi) & (np.abs(q[:, 1]) < 1.5)]
        if len(q) < 3:
            return None
        sel = np.linspace(0, len(q) - 1, 16).astype(int)
        return q[sel]

    def progress(self, p):
        """중앙선을 따라 간 각도 (시계방향 +, rad). 바퀴 수 셈용."""
        return -math.atan2(p[1], p[0])


class Car:
    def __init__(self, a):
        self.L = a.wheelbase
        self.us = a.understeer
        self.servo_rate = a.servo_rate
        self.servo_tau = a.servo_tau
        self.speed_tau = a.speed_tau
        self.speed_gain = a.speed_gain
        self.lim_l, self.lim_r = a.max_left, a.max_right
        self.pos, self.th = None, 0.0
        self.delta = 0.0       # 실제 바퀴 각
        self.delta_t = 0.0     # 서보 목표 (속도 제한 후)
        self.v = 0.0
        self.odo = 0.0

    def step(self, dt, steer_cmd, v_cmd):
        cmd = float(np.clip(steer_cmd, -self.lim_r, self.lim_l))
        dmax = self.servo_rate * dt
        self.delta_t += float(np.clip(cmd - self.delta_t, -dmax, dmax))
        self.delta += (self.delta_t - self.delta) * (1 - math.exp(-dt / self.servo_tau))
        self.v += (self.speed_gain * v_cmd - self.v) * (1 - math.exp(-dt / self.speed_tau))
        self.v = max(0.0, self.v)
        k = math.tan(self.delta) / (self.L + self.us * self.v * self.v)
        self.th += self.v * k * dt
        self.pos = self.pos + self.v * dt * np.array([math.cos(self.th), math.sin(self.th)])
        self.odo += self.v * dt

    def corners(self):
        c, s = math.cos(self.th), math.sin(self.th)
        R = np.array([[c, -s], [s, c]])
        local = np.array([[CAR_FRONT, CAR_HALF_W], [CAR_FRONT, -CAR_HALF_W],
                          [-CAR_REAR, CAR_HALF_W], [-CAR_REAR, -CAR_HALF_W]])
        return self.pos + local @ R.T


def build_lut(lp):
    g = GroundModel(640, 480, CALIB)
    lut = g.build_lut(MASK_W, MASK_H, lp.x_min - 0.05, lp.x_max + 0.05, 1.5)
    lut = lut[::STRIDE, ::STRIDE].reshape(-1, 2)
    return lut[np.isfinite(lut[:, 0])].astype(np.float64)


def sense(track, lut, pos, th, rng, drop):
    """이 자세에서 카메라에 보이는 선 픽셀 (차 좌표). drop: 픽셀을 뺄 확률."""
    c, s = math.cos(th), math.sin(th)
    world = pos + lut @ np.array([[c, s], [-s, c]])
    d = track.sdf(world)
    half = track.w / 2
    on = (np.abs(d - half) < LINE_W / 2) | (np.abs(d + half) < LINE_W / 2)
    if drop > 0:
        on &= rng.random(len(on)) > drop
    xy = lut[on]
    return xy, np.full(len(xy), YELLOW, np.uint8)


def run_once(a, cc, lp, cp, seed=0, record=False):
    rng = np.random.default_rng(seed)
    track = Track(a.straight_x, a.straight_y, a.radius, a.width)
    lut = build_lut(lp)
    est = LaneEstimator(lp)
    ctrl = cc.LaneController(cp)
    import inspect
    sig = inspect.signature(ctrl.step).parameters
    takes_age = 'age' in sig or any(v.kind == v.VAR_KEYWORD for v in sig.values())
    car = Car(a)
    car.pos, car.th = track.start_pose(a.start_lat)
    car.th = a.start_heading

    dt = 0.005
    t = 0.0
    next_cap = 0.0
    pending = []               # (도착 시각, 결과)
    steer_cmd, v_cmd = 0.0, 0.0
    last_ctrl_t = None
    prog0 = track.progress(car.pos)
    turned = 0.0
    prev_prog = prog0
    max_over, over_time, max_lat_f = 0.0, 0.0, 0.0
    stopped_since = None
    result = 'ok'
    log = []
    while t < a.time_limit:
        # 카메라 → 차선 (지연 있음)
        if t >= next_cap:
            xy, cls = sense(track, lut, car.pos, car.th, rng, a.drop)
            if a.single_drop > 0 and rng.random() < a.single_drop:
                keep = xy[:, 1] > 0 if rng.random() < 0.5 else xy[:, 1] < 0   # 한쪽 선 통째로 놓침
                xy, cls = xy[keep], cls[keep]
            res = est.update(xy, cls, 0, 0.0)
            if a.true_path:
                tp = track.true_path(car.pos, car.th, lp.x_min, lp.x_max)
                res.valid = tp is not None
                if tp is not None:
                    res.path = tp
            tg = res.target_array(0)
            # 카메라 노드가 찍는 스탬프 = 실제 노출 + cam_latency. 경로는 스탬프 + 처리 지연 뒤 도착
            stamp = t + a.cam_latency
            lat = float(np.clip(rng.normal(a.latency, a.latency_jitter), 0.04, 0.20))
            pending.append((stamp + lat, stamp, tg, res.path.copy() if res.valid else None))
            next_cap = t + float(np.clip(rng.normal(a.period, 0.015), 0.028, 0.14))
        while pending and pending[0][0] <= t:
            _, stamp, tg, path = pending.pop(0)
            valid = tg[T_VALID] > 0.5
            single = valid and (tg[T_LEFT] > 0.5) != (tg[T_RIGHT] > 0.5)
            only_line = (1 if tg[T_LEFT] > 0.5 else -1) if single else 0
            cdt = 0.033 if last_ctrl_t is None else min(0.2, max(1e-3, t - last_ctrl_t))
            last_ctrl_t = t
            kw = dict(lat=tg[T_LAT] if valid else None, hint=None, odo=car.odo, single=single,
                      only_line=only_line, bias=int(round(tg[T_BIAS])))
            if takes_age:
                kw['age'] = t - stamp
            v_cmd, steer_cmd, info = ctrl.step(t, cdt, valid, path if valid else None,
                                               tg[T_HEADING] if valid else 0.0, car.v, a.boost, **kw)
            if record:
                log.append((t, valid, steer_cmd, v_cmd, info.get('pp', np.nan), info.get('ff', np.nan)))
        car.step(dt, steer_cmd, v_cmd)
        t += dt
        # 판정
        cd = track.sdf(car.corners())
        over = float(np.max(np.abs(cd)) - (track.w / 2 + LINE_W / 2))
        front = car.pos + CAR_FRONT * 0 + 0.26 * np.array([math.cos(car.th), math.sin(car.th)])
        max_lat_f = max(max_lat_f, abs(float(track.sdf(front[None])[0])))
        if over > 0:
            over_time += dt
            max_over = max(max_over, over)
            if over > a.fail_over:
                result = 'off'
                break
        if car.v < 0.05 and t > 1.0:
            stopped_since = stopped_since if stopped_since is not None else t
            if t - stopped_since > 0.5:
                result = 'stop'
                break
        else:
            stopped_since = None
        pr = track.progress(car.pos)
        dp = (pr - prev_prog + math.pi) % (2 * math.pi) - math.pi
        turned += dp
        prev_prog = pr
        if record and int(t / dt) % 4 == 0:
            log.append(('pose', t, car.pos.copy(), car.th, car.v, car.delta, over))
        if turned >= 2 * math.pi * a.laps:
            break
    return {'result': result, 'max_over_cm': 100 * max_over, 'over_s': over_time,
            'max_lat_front_cm': 100 * max_lat_f, 'laps': turned / (2 * math.pi), 't': t,
            'log': log, 'track': track}


def make_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controller', default=None, help='다른 control_core.py (비교용)')
    ap.add_argument('--yaml', default=LANE_YAML, help='lane.yaml 경로')
    ap.add_argument('--radius', type=float, default=0.625, help='커브 중앙선 반지름 m (도면 R0.625, TODO 실측)')
    ap.add_argument('--width', type=float, default=0.50, help='실제 차선 폭 m')
    ap.add_argument('--lane-width-param', type=float, default=None,
                    help='lane_node lane_width 덮어쓰기 (기본: --width 와 같게)')
    ap.add_argument('--straight-x', type=float, default=3.0)
    ap.add_argument('--straight-y', type=float, default=2.0)
    ap.add_argument('--laps', type=float, default=1.0)
    ap.add_argument('--time-limit', type=float, default=40.0)
    ap.add_argument('--v-max', type=float, default=None, help='controller v_max 덮어쓰기')
    ap.add_argument('--boost', action='store_true')
    ap.add_argument('--wheelbase', type=float, default=0.26)
    ap.add_argument('--max-left', type=float, default=0.349)
    ap.add_argument('--max-right', type=float, default=0.401)
    ap.add_argument('--understeer', type=float, default=0.02,
                    help='회전 반경 = (축거 + 이 값 × 속도²) / tan(조향). 0.02 면 1.5 m/s 에서 반경 +17%%')
    ap.add_argument('--servo-rate', type=float, default=5.0, help='서보 최대 속도 rad/s')
    ap.add_argument('--servo-tau', type=float, default=0.04, help='서보 1차 지연 s')
    ap.add_argument('--speed-tau', type=float, default=0.25, help='속도 PID 1차 지연 s')
    ap.add_argument('--speed-gain', type=float, default=1.0, help='실제 속도 / 명령 속도')
    ap.add_argument('--period', type=float, default=0.058, help='차선 계산 주기 s (bag 실측 중간값)')
    ap.add_argument('--latency', type=float, default=0.075, help='카메라 시각 → 경로 s (bag 실측 중간값)')
    ap.add_argument('--latency-jitter', type=float, default=0.02)
    ap.add_argument('--cam-latency', type=float, default=0.03, help='카메라 자체 지연 (노출·USB) s, 추정')
    ap.add_argument('--drop', type=float, default=0.3, help='선 픽셀을 뺄 확률 (인식 잡음)')
    ap.add_argument('--single-drop', type=float, default=0.05, help='한 프레임에 한쪽 선을 통째로 놓칠 확률')
    ap.add_argument('--start-lat', type=float, default=0.0)
    ap.add_argument('--start-heading', type=float, default=0.0)
    ap.add_argument('--fail-over', type=float, default=0.10, help='선 바깥으로 이만큼(m) 넘으면 중단')
    ap.add_argument('--true-path', action='store_true', help='인식 대신 실제 중앙선을 경로로 (인식이 완벽할 때 상한)')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--plot', action='store_true')
    return ap.parse_args(argv)


def setup(a):
    cc = load_control_module(a.controller)
    lp, cp = load_params(a.yaml, cc)
    lp.lane_width = a.lane_width_param if a.lane_width_param else a.width
    if a.v_max is not None:
        cp.v_max = a.v_max
    return cc, lp, cp


def summarize(a, runs):
    n_off = sum(r['result'] == 'off' for r in runs)
    n_stop = sum(r['result'] == 'stop' for r in runs)
    return {'n': len(runs), 'off': n_off, 'stop': n_stop,
            'max_over_cm': max(r['max_over_cm'] for r in runs),
            'over_s': float(np.mean([r['over_s'] for r in runs])),
            'max_lat_front_cm': max(r['max_lat_front_cm'] for r in runs),
            'laps': float(np.mean([r['laps'] for r in runs]))}


def main(argv=None):
    a = make_args(argv)
    cc, lp, cp = setup(a)
    runs = [run_once(a, cc, lp, cp, seed=s, record=a.plot and s == 0) for s in range(a.seeds)]
    for s, r in enumerate(runs):
        print(f'seed {s}: {r["result"]:4s}  선 넘음 최대 {r["max_over_cm"]:5.1f} cm  넘은 시간 {r["over_s"]:4.2f} s  '
              f'앞바퀴 중앙선 오차 최대 {r["max_lat_front_cm"]:5.1f} cm  {r["laps"]:.2f} 바퀴')
    sm = summarize(a, runs)
    print(f'이탈 {sm["off"]}/{sm["n"]}, 정지 {sm["stop"]}/{sm["n"]}')
    if a.plot:
        plot(runs[0], os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'lane_sim.png'))
    return sm


def plot(r, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tr = r['track']
    poses = [e for e in r['log'] if e[0] == 'pose']
    xs = np.array([e[2] for e in poses])
    gx, gy = np.meshgrid(np.linspace(-tr.hx - 0.6, tr.hx + 0.6, 400), np.linspace(-tr.hy - 0.6, tr.hy + 0.6, 300))
    d = tr.sdf(np.stack([gx, gy], -1))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].contour(gx, gy, d, levels=[-tr.w / 2, 0, tr.w / 2], colors=['k', '0.7', 'k'])
    if len(xs):
        sc = ax[0].scatter(xs[:, 0], xs[:, 1], c=[e[4] for e in poses], s=2, cmap='viridis')
        fig.colorbar(sc, ax=ax[0], label='speed m/s')
    ax[0].set_aspect('equal')
    ax[0].set_title(f'{r["result"]}  max over {r["max_over_cm"]:.1f} cm')
    ts = [e[1] for e in poses]
    ax[1].plot(ts, [math.degrees(e[5]) for e in poses], label='wheel deg')
    ctl = [e for e in r['log'] if e[0] != 'pose']
    ax[1].plot([e[0] for e in ctl], [math.degrees(e[2]) for e in ctl], '.', ms=2, label='cmd deg')
    ax[1].plot(ts, [100 * e[6] for e in poses], label='over line cm')
    ax[1].legend()
    ax[1].grid(True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    main()
