"""Pure Pursuit + 곡률 기반 속도. ROS 와 무관."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class ControlParams:
    wheelbase: float = 0.26
    lookahead_min: float = 0.35
    lookahead_max: float = 1.20
    lookahead_base: float = 0.25   # Ld = base + gain * v
    lookahead_gain: float = 0.45
    max_steer: float = 0.349       # rad 왼쪽 한계 (실측 좌 20도)
    max_steer_right: float = 0.401  # rad 오른쪽 한계 (실측 우 23도). 0 이하면 max_steer 와 같게
    sat_slowdown: float = 0.6      # 조향 한계에 걸리면 v *= (한계/필요각)^이 값 (0 = 감속 안 함)
    steer_filter: float = 0.6      # 0~1, 1 = 필터 없음
    v_max: float = 1.2             # m/s 직선 최고 속도
    v_min: float = 0.35            # 커브 최저 속도
    v_boost: float = 1.6           # no_speed_limit 구간
    a_lat_max: float = 1.6         # 횡가속도 한계 → 커브 속도
    accel: float = 1.5             # 가속 제한 m/s^2 (감속은 즉시)
    start_speed: float = 0.4       # 정지·저속에서 출발할 때 0 부터가 아니라 이 속도부터 바로 (0 = 끔)
    heading_speed_gain: float = 0.6  # 헤딩 오차가 크면 감속
    lost_hold_sec: float = 0.4     # 차선 놓치면 이 시간 동안 직전 조향 유지
    lost_speed: float = 0.3
    # 차선 신뢰: 차선을 다시 잡은 직후나 차선 위치가 갑자기 바뀌면 (엉뚱한 선을 잡았을 수 있음)
    # trust_frames 동안 연속으로 안정될 때까지 trust_speed 이하로 (그 사이 추정이 바로잡힐 시간)
    trust_speed: float = 0.5       # m/s. v_boost 이상이면 사실상 끔
    trust_frames: float = 10.0     # 연속 안정 프레임 수 (약 30 프레임/초 → 0.33 초)
    jump_lat: float = 0.10         # m. 한 프레임 사이 횡오차 변화가 이보다 크면 '급변'
    jump_heading: float = 0.30     # rad (17도). 한 프레임 사이 헤딩 변화가 이보다 크면 '급변'


def lookahead_point(path, ld):
    """path: (N,2), 원점에서 거리 ld 인 경로 위 점 (선형 보간, 짧으면 연장)."""
    d = np.hypot(path[:, 0], path[:, 1])
    idx = np.nonzero(d >= ld)[0]
    if len(idx) == 0:
        # 경로 끝을 마지막 방향으로 연장
        if len(path) >= 2:
            p1, p0 = path[-1], path[-2]
            v = p1 - p0
            n = np.linalg.norm(v)
            if n > 1e-6:
                v = v / n
                # |p1 + t v| = ld 를 푸는 t
                b = 2 * p1.dot(v)
                c = p1.dot(p1) - ld * ld
                t = (-b + math.sqrt(max(0.0, b * b - 4 * c))) / 2
                return p1 + t * v
        return path[-1]
    i = idx[0]
    if i == 0:
        return path[0]
    p0, p1 = path[i - 1], path[i]
    d0, d1 = d[i - 1], d[i]
    t = (ld - d0) / max(1e-6, d1 - d0)
    return p0 + t * (p1 - p0)


def pure_pursuit(path, speed, p: ControlParams):
    ld = float(np.clip(p.lookahead_base + p.lookahead_gain * max(0.0, speed),
                       p.lookahead_min, p.lookahead_max))
    tx, ty = lookahead_point(path, ld)
    ld_act = max(1e-3, math.hypot(tx, ty))
    alpha = math.atan2(ty, tx)
    delta = math.atan2(2.0 * p.wheelbase * math.sin(alpha), ld_act)
    return float(delta), (tx, ty), ld


def steer_limits(p: ControlParams):
    right = p.max_steer_right if p.max_steer_right > 0 else p.max_steer
    return -right, p.max_steer


def curve_speed(path, heading, p: ControlParams, v_cap):
    """경로 전체의 최대 곡률로 횡가속도 한계 속도."""
    if len(path) >= 3:
        poly = np.polyfit(path[:, 0], path[:, 1], 2)
        xs = path[:, 0]
        d1 = np.polyval(np.polyder(poly), xs)
        d2 = np.polyval(np.polyder(poly, 2), xs)
        kappa = float(np.max(np.abs(d2) / (1 + d1 * d1) ** 1.5))
    else:
        kappa = 0.0
    v = v_cap if kappa < 1e-3 else min(v_cap, math.sqrt(p.a_lat_max / kappa))
    v *= max(0.3, 1.0 - p.heading_speed_gain * abs(heading))
    return float(np.clip(v, p.v_min, v_cap)), kappa


class SignGate:
    """표지판 하나를 '코스상 위치 + 주행당 횟수'로 거른다 (오검출 방지).

    - stages: 이 코스 구간(course_ws /course/stage)에서만 받음
    - max_uses: 주행 한 번에 몇 번 (같은 표지를 여러 프레임 보는 건 merge_distance 안이면 한 번으로 침)
    - require_course: 코스 구간을 모르면(코스 노드 없음, missions:=false) 무시
    """

    def __init__(self, stages=(), max_uses=1, require_course=True, merge_distance=2.0):
        self.stages = tuple(stages)
        self.max_uses = max_uses
        self.require_course = require_course
        self.merge_distance = merge_distance
        self.uses = 0
        self.last_s = None

    def accept(self, stage, s):
        if stage < 0:
            if self.require_course:
                return False
        elif self.stages and stage not in self.stages:
            return False
        if self.last_s is not None and s - self.last_s < self.merge_distance:
            self.last_s = s          # 같은 표지를 계속 보는 중
            return True
        if self.max_uses > 0 and self.uses >= self.max_uses:
            return False
        self.uses += 1
        self.last_s = s
        return True


class LaneController:

    def __init__(self, params=None):
        self.p = params or ControlParams()
        self.steer = 0.0
        self.speed_cmd = 0.0
        self.last_valid_t = None
        self.prev_valid = False
        self.prev_lat = None
        self.prev_heading = None
        self.stable = 0
        self.distrust = ''           # 마지막으로 신뢰를 잃은 이유 ('재획득' / '급변')

    def _trust(self, lat, heading):
        """이번 프레임까지 연속 안정 프레임 수를 갱신. 반환: 신뢰하면 True."""
        p = self.p
        if not self.prev_valid:
            self.stable, self.distrust = 0, '재획득'
        elif (lat is not None and self.prev_lat is not None and abs(lat - self.prev_lat) > p.jump_lat) \
                or (self.prev_heading is not None and abs(heading - self.prev_heading) > p.jump_heading):
            self.stable, self.distrust = 0, '급변'
        else:
            self.stable += 1
        self.prev_valid, self.prev_lat, self.prev_heading = True, lat, heading
        return self.stable >= p.trust_frames

    def step(self, t, dt, valid, path, heading, measured_speed, boost=False, lat=None):
        """lat: 횡오차 (m, /lane/target). 반환: (speed m/s, steering rad, info dict)."""
        p = self.p
        info = {}
        if valid and path is not None and len(path) >= 2:
            self.last_valid_t = t
            trusted = self._trust(lat, heading)
            want, target, ld = pure_pursuit(path, measured_speed, p)
            lo, hi = steer_limits(p)
            delta = float(np.clip(want, lo, hi))
            self.steer += p.steer_filter * (delta - self.steer)
            v_cap = p.v_boost if boost else p.v_max
            v, kappa = curve_speed(path, heading, p, v_cap)
            sat = abs(delta) / abs(want) if abs(want) > abs(delta) + 1e-6 else 1.0
            if sat < 1.0 and p.sat_slowdown > 0:
                # 필요한 조향각을 못 내면 회전 반경이 모자람 → 감속해서 바깥으로 밀리는 것 줄이기
                v = max(p.v_min, v * sat ** p.sat_slowdown)
            if not trusted:
                v = min(v, p.trust_speed)
            info = {'target': target, 'ld': ld, 'kappa': kappa, 'want': want, 'sat': sat,
                    'trusted': trusted}
        elif self.last_valid_t is not None and t - self.last_valid_t < p.lost_hold_sec:
            self.prev_valid = False
            v = min(self.speed_cmd, p.lost_speed)
        else:
            self.prev_valid = False
            v = 0.0
        # 가속만 제한 (감속은 즉시). 출발할 때는 start_speed 까지 바로 (바퀴가 겨우 도는 느린 구간 건너뛰기)
        if v > self.speed_cmd:
            floor = min(v, p.start_speed) if p.start_speed > 0 else 0.0
            v = max(min(v, self.speed_cmd + p.accel * dt), floor)
        self.speed_cmd = v
        return v, self.steer, info
