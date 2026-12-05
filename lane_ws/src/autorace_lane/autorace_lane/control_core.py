"""차선 추종 제어: 지연 보상 Pure Pursuit + 곡률 피드포워드 + 곡률 기반 속도. ROS 와 무관.

조향 = PP(지연 보상한 경로) + 곡률 피드포워드 → 시간 상수 필터 → 변화율 제한
  1) 지연 보상: 경로는 카메라가 찍은 순간의 차 기준이다. 그 뒤 인식 지연(age) + 서보 지연(actuator_delay) 동안
     차가 지금 속도·조향으로 더 간 위치로 경로를 옮겨 놓고 PP 를 계산한다
  2) PP: lookahead = base + gain × 속도
  3) 곡률 피드포워드: 카메라가 본 경로 앞부분 곡률을 그 지점의 엔코더 거리로 기억해 두고,
     차가 거기 닿기 actuator_delay 전에 그 곡률이 요구하는 조향(× ff_gain)을 더한다
시간에 관한 값은 전부 초 단위 (차선 계산이 초당 몇 번이든 같게 동작).
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class ControlParams:
    wheelbase: float = 0.26
    lookahead_min: float = 0.30
    lookahead_max: float = 1.20
    lookahead_base: float = 0.20   # Ld = base + gain * v
    lookahead_gain: float = 0.30
    max_steer: float = 0.349       # rad 왼쪽 한계 (실측 좌 20도)
    max_steer_right: float = 0.401  # rad 오른쪽 한계 (실측 우 23도). 0 이하면 max_steer 와 같게
    # 지연 보상
    latency_comp: float = 1.0      # 1 = 켬, 0 = 끔
    actuator_delay: float = 0.08   # s. 명령 → 바퀴가 실제로 도는 지연 + 카메라 자체 지연 (age 에 더함)
    latency_default: float = 0.08  # s. age(카메라 시각 → 지금)를 모를 때 쓰는 값
    # 곡률 피드포워드: 조향 += ff_gain × atan(축거 × 곡률). 0 = 끔
    #   카메라가 본 곡률을 그 지점의 엔코더 거리로 기억했다가 차가 닿기 직전에 씀 (_ff_from_memory). odo 가 없으면 끔
    ff_gain: float = 0.0
    ff_span: float = 0.40          # m. 경로 시작부터 이 길이 구간의 국소 곡률
    ff_kmax: float = 2.0           # 1/m. 곡률 상한 (R0.5). 엉터리 곡률로 끝까지 꺾는 것 방지
    ff_min_path: float = 0.30      # m. 보이는 경로가 이보다 짧으면 곡률을 안 씀
    # 횡오차 적분: 작은 조향각이 바퀴에 안 먹어서(서보·링크 유격) 한쪽으로 붙은 채 가는 것 보정
    lat_ki: float = 0.0            # rad / (m·s). 0 = 끔
    lat_i_max: float = 0.06        # rad. 적분 조향 최대
    lat_i_steer: float = 0.15      # rad. 조향이 이보다 크면(커브) 적분 멈춤
    lat_i_decay: float = 0.0       # 1/s. 커브에서 적분값을 이 비율로 줄임
    # 조향 출력
    steer_tau: float = 0.06        # s. 조향 1차 필터 시간 상수 (0 = 필터 없음)
    steer_rate_max: float = 0.0    # rad/s. 조향이 1 초에 바뀔 수 있는 최대량 (0 = 제한 없음)
    # 속도
    sat_slowdown: float = 0.6      # 조향 한계에 걸리면 v *= (한계/필요각)^이 값 (0 = 감속 안 함)
    v_max: float = 1.2             # m/s 직선 최고 속도
    v_min: float = 0.35            # 커브 최저 속도
    v_boost: float = 1.6           # no_speed_limit 구간
    a_lat_max: float = 1.6         # 횡가속도 한계 → 커브 속도
    accel: float = 1.5             # 가속 제한 m/s^2 (감속은 즉시)
    start_speed: float = 0.4       # 정지·저속에서 출발할 때 0 부터가 아니라 이 속도부터 바로 (0 = 끔)
    heading_speed_gain: float = 0.6  # 헤딩 오차가 크면 감속
    # 차선을 놓쳤을 때
    lost_hold_sec: float = 0.4     # 이 시간 동안 직전 조향 유지
    lost_speed: float = 0.3
    # 커브에서 놓치면(안쪽 선이 화면 밖으로 빠짐) 커브 쪽으로 끝까지 꺾고 이 거리까지 다시 찾기. 0 = 끔
    #   방향: 마지막 경로 끝이 lost_search_heading 넘게 꺾여 있으면 그쪽, 아니면 직전 조향이 lost_search_steer 넘으면 그쪽.
    #   둘 다 아니면(직선에서 놓침) 예전처럼 lost_hold_sec 뒤 정지
    lost_search_dist: float = 0.0  # m
    lost_search_speed: float = 0.3  # m/s
    lost_search_heading: float = 0.35  # rad (20°)
    lost_search_steer: float = 0.20  # rad
    # 차선 신뢰: 다시 잡은 직후나 위치가 갑자기 바뀌면 trust_sec 동안 연속으로 안정될 때까지 trust_speed 이하
    trust_speed: float = 0.5       # m/s. v_boost 이상이면 사실상 끔
    trust_sec: float = 0.3         # s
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
                b = 2 * p1.dot(v)
                c = p1.dot(p1) - ld * ld
                t = (-b + math.sqrt(max(0.0, b * b - 4 * c))) / 2
                return p1 + t * v
        return path[-1]
    i = idx[0]
    if i == 0:
        # 경로가 lookahead 보다 멀리서 시작 (커브에서 바깥 선만 멀리 보일 때 흔함).
        # path[0] 를 겨누면 경로 방향(커브)을 무시하고 직진 → 경로 시작점에서 경로를 따라 ld 만큼 더 간 점을 겨눈다.
        seg = np.hypot(*np.diff(path, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 1e-6:
            return path[0]
        a = min(ld, s[-1])
        j = int(np.searchsorted(s, a))
        j = min(max(j, 1), len(path) - 1)
        t = (a - s[j - 1]) / max(1e-6, s[j] - s[j - 1])
        return path[j - 1] + t * (path[j] - path[j - 1])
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


def predict_path(path, speed, steer, wheelbase, tau):
    """차가 지금 속도·조향으로 tau 초 더 간 뒤의 차 좌표로 경로를 옮긴다 (자전거 모델 원호)."""
    s = max(0.0, speed) * max(0.0, tau)
    if s < 1e-4:
        return path
    k = math.tan(steer) / wheelbase
    dth = k * s
    if abs(k) < 1e-6:
        dx, dy = s, 0.0
    else:
        dx, dy = math.sin(dth) / k, (1.0 - math.cos(dth)) / k
    c, sn = math.cos(dth), math.sin(dth)
    q = path - np.array([dx, dy])
    return np.column_stack([c * q[:, 0] + sn * q[:, 1], -sn * q[:, 0] + c * q[:, 1]])


def local_curvature(path, span):
    """경로 시작점부터 경로를 따라 span 구간의 부호 있는 곡률 (1/m, + 왼쪽). 시작·중간·끝 세 점을 지나는 원.

    경로 전체 2차식 곡률을 쓰면 '직선 다음 급커브'에서 먼 커브의 곡률이 가까운 직선까지 번진다."""
    if path is None or len(path) < 3:
        return 0.0
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    span = min(max(span, 0.15), s[-1])
    if span < 0.1:
        return 0.0

    def at(a):
        j = min(max(int(np.searchsorted(s, a)), 1), len(path) - 1)
        t = (a - s[j - 1]) / max(1e-9, s[j] - s[j - 1])
        return path[j - 1] + t * (path[j] - path[j - 1])

    a, b, c = path[0], at(0.5 * span), at(span)
    ab, bc, ca = b - a, c - b, a - c
    den = np.linalg.norm(ab) * np.linalg.norm(bc) * np.linalg.norm(ca)
    if den < 1e-9:
        return 0.0
    return float(2.0 * (ab[0] * bc[1] - ab[1] * bc[0]) / den)


def ff_curvature(path, p: ControlParams):
    """경로 앞부분(ff_span)의 곡률 (1/m, ff_kmax 로 자름). 보이는 경로가 ff_min_path 보다 짧으면 None."""
    if path is None or len(path) < 3 or path[-1, 0] - path[0, 0] < p.ff_min_path:
        return None
    k = local_curvature(path, p.ff_span)
    return float(np.clip(k, -p.ff_kmax, p.ff_kmax)) if p.ff_kmax > 0 else k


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
        self.stable_since = None     # 연속 안정 시작 시각
        self.distrust = ''           # 마지막으로 신뢰를 잃은 이유 ('재획득' / '급변')
        self.lat_i = 0.0             # 횡오차 적분 조향 (rad)
        self.lost_odo = None         # 지도 보조(lost_follow): 차선을 놓친 순간의 엔코더 거리
        self.search_dir = 0          # 차선 다시 찾기: 꺾는 방향 (0 = 안 함)
        self.search_odo = None
        self.search_done = False
        self.path_end_dir = 0.0      # 마지막 유효 경로 끝의 방향 (rad, + 왼쪽)
        self.kmem = []               # 곡률 피드포워드: [(그 곡률이 있는 곳의 엔코더 거리, 곡률)], 거리 순

    def _trust(self, t, lat, heading):
        p = self.p
        if not self.prev_valid:
            self.stable_since, self.distrust = t, '재획득'
        elif (lat is not None and self.prev_lat is not None and abs(lat - self.prev_lat) > p.jump_lat) \
                or (self.prev_heading is not None and abs(heading - self.prev_heading) > p.jump_heading):
            self.stable_since, self.distrust = t, '급변'
        self.prev_valid, self.prev_lat, self.prev_heading = True, lat, heading
        return t - self.stable_since >= p.trust_sec

    def _filter(self, target, dt):
        p = self.p
        lo, hi = steer_limits(p)
        target = float(np.clip(target, lo, hi))
        a = 1.0 if p.steer_tau <= 0 else 1.0 - math.exp(-dt / p.steer_tau)
        new = self.steer + a * (target - self.steer)
        if p.steer_rate_max > 0:
            dmax = p.steer_rate_max * dt
            new = float(np.clip(new, self.steer - dmax, self.steer + dmax))
        self.steer = new

    def step(self, t, dt, valid, path, heading, measured_speed, boost=False, lat=None,
             hint=None, odo=None, age=None, **_ignored):
        """lat: 횡오차 (m, /lane/target). age: 경로의 카메라 시각 → 지금 (s, 모르면 None).
        hint: 지도 보조 (map_node /map/hint 를 dict 로, 없으면 None)
              {'speed_cap': m/s, 'lost_steer': rad, 'lost_speed': m/s (0 = 끔), 'lost_dist': m}
        odo: 엔코더 누적 거리. 반환: (speed m/s, steering rad, info dict)."""
        p = self.p
        info = {}
        if valid and path is not None and len(path) >= 2:
            self.last_valid_t = t
            trusted = self._trust(t, lat, heading)
            if len(path) >= 2:
                e = path[-1] - path[-2]
                self.path_end_dir = math.atan2(e[1], e[0])
            if p.latency_comp > 0:
                tau = (p.latency_default if age is None else age) + p.actuator_delay
                path_c = predict_path(path, measured_speed, self.steer, p.wheelbase, tau)
            else:
                path_c = path
            pp, target, ld = pure_pursuit(path_c, measured_speed, p)
            ff = p.ff_gain * self._ff_from_memory(path, measured_speed, odo, age)
            want = pp + ff
            if p.lat_ki > 0 and lat is not None:
                if abs(want) < p.lat_i_steer and measured_speed > 0.2:
                    self.lat_i = float(np.clip(self.lat_i + p.lat_ki * lat * dt, -p.lat_i_max, p.lat_i_max))
                elif p.lat_i_decay > 0:
                    self.lat_i *= max(0.0, 1.0 - p.lat_i_decay * dt)
                want += self.lat_i
            lo, hi = steer_limits(p)
            delta = float(np.clip(want, lo, hi))
            self._filter(delta, dt)
            self.search_odo, self.search_done, self.search_dir = None, False, 0
            v_cap = p.v_boost if boost else p.v_max
            v, kappa = curve_speed(path, heading, p, v_cap)
            sat = abs(delta) / abs(want) if abs(want) > abs(delta) + 1e-6 else 1.0
            if sat < 1.0 and p.sat_slowdown > 0:
                # 필요한 조향각을 못 내면 회전 반경이 모자람 → 감속해서 바깥으로 밀리는 것 줄이기
                v = max(p.v_min, v * sat ** p.sat_slowdown)
            if not trusted:
                v = min(v, p.trust_speed)
            if hint is not None:
                v = min(v, hint['speed_cap'])   # 지도: 코너 전 감속 / 카메라 의심 (낮추기만)
            self.lost_odo = None
            info = {'target': target, 'ld': ld, 'kappa': kappa, 'want': want, 'sat': sat, 'ff': ff,
                    'lat_i': self.lat_i, 'pp': pp, 'delta': delta, 'trusted': trusted}
        elif self._map_lost_follow(hint, odo):
            # 지도 보조: 차선을 놓쳐도 lost_dist 까지는 지도 곡률대로 천천히 가며 다시 찾기
            self.prev_valid = False
            self.lat_i = 0.0
            self._filter(hint['lost_steer'], dt)
            v = hint['lost_speed']
            info = {'map_lost_follow': True}
        elif self._lost_search(odo):
            # 크게 꺾던 중에 놓침 = 커브 안쪽 선이 화면 밖으로 빠짐 → 그쪽으로 끝까지 꺾어 천천히 다시 찾기
            self.prev_valid = False
            self.lat_i = 0.0
            lo, hi = steer_limits(p)
            self._filter(hi if self.search_dir > 0 else lo, dt)
            v = p.lost_search_speed
            info = {'lost_search': self.search_dir}
        elif self.last_valid_t is not None and t - self.last_valid_t < p.lost_hold_sec:
            self.prev_valid = False
            self.lat_i = 0.0
            v = min(self.speed_cmd, p.lost_speed)
        else:
            self.prev_valid = False
            self.lat_i = 0.0
            v = 0.0
        # 가속만 제한 (감속은 즉시). 출발할 때는 start_speed 까지 바로 (바퀴가 겨우 도는 느린 구간 건너뛰기)
        if v > self.speed_cmd:
            floor = min(v, p.start_speed) if p.start_speed > 0 else 0.0
            v = max(min(v, self.speed_cmd + p.accel * dt), floor)
        self.speed_cmd = v
        return v, self.steer, info

    def _ff_from_memory(self, path, speed, odo, age):
        """곡률 피드포워드 (ff_gain 곱하기 전, rad).

        카메라는 뒷바퀴 0.5 m 앞부터 보므로, 지금 본 경로 앞부분 곡률은 차가 그만큼 더 가야 필요한 값이다.
        곡률을 '그 지점의 엔코더 거리'로 기억해 두고, 차가 거기 닿기 actuator_delay 만큼 전에 꺼내 쓴다."""
        p = self.p
        if p.ff_gain <= 0 or odo is None:
            return 0.0
        v = max(0.0, speed)
        k = ff_curvature(path, p)
        if k is not None:
            a = p.latency_default if age is None else age
            s_obs = odo - v * a + math.hypot(path[0, 0], path[0, 1]) + 0.5 * p.ff_span
            self.kmem = [e for e in self.kmem if e[0] < s_obs - 1e-6]   # 더 가까이서 다시 본 값으로 바꿈
            self.kmem.append((s_obs, k))
        s_q = odo + v * p.actuator_delay
        self.kmem = [e for e in self.kmem if e[0] > s_q - 1.0]          # 1 m 넘게 지난 건 버림
        past = [e for e in self.kmem if e[0] <= s_q]
        return math.atan(p.wheelbase * past[-1][1]) if past else 0.0

    def _lost_search(self, odo):
        """차선을 놓친 이번 프레임에 다시 찾기를 할지. 방향은 놓친 순간 한 번 정하고 lost_search_dist 까지만."""
        p = self.p
        if p.lost_search_dist <= 0 or odo is None or self.search_done:
            return False
        if self.search_odo is None:
            if abs(self.path_end_dir) >= p.lost_search_heading:
                d = 1 if self.path_end_dir > 0 else -1
            elif abs(self.steer) >= p.lost_search_steer:
                d = 1 if self.steer > 0 else -1
            else:
                self.search_done = True
                return False
            self.search_dir, self.search_odo = d, odo
        if abs(odo - self.search_odo) >= p.lost_search_dist:
            self.search_done = True
            return False
        return True

    def _map_lost_follow(self, hint, odo):
        """차선을 놓친 이번 프레임에 지도 보조로 이어 갈지. 처음 놓친 순간부터 lost_dist 까지만."""
        if hint is None or hint['lost_speed'] <= 0 or odo is None:
            self.lost_odo = None
            return False
        if self.lost_odo is None:
            self.lost_odo = odo
        return abs(odo - self.lost_odo) < hint['lost_dist']
