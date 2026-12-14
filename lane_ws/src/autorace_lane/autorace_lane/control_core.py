"""Pure Pursuit + 곡률 기반 속도. ROS 와 무관."""

from dataclasses import dataclass, replace
import math

import numpy as np


@dataclass
class ControlParams:
    wheelbase: float = 0.26
    straight_lookahead: float = 0.0   # m. 직선(경로 방향 변화 < straight_max_turn, 앞 곡률 0, 지도 코너 아님)이고
                                      #   straight_min_speed 이상이면 Ld 를 이만큼 이상으로. 0 = 끔
    straight_max_turn: float = 0.12   # rad
    straight_min_speed: float = 0.5   # m/s
    lookahead_min: float = 0.35
    lookahead_max: float = 1.20
    lookahead_base: float = 0.25   # Ld = base + gain * v
    lookahead_gain: float = 0.45
    max_steer: float = 0.349       # rad 왼쪽 한계 (실측 좌 20도)
    max_steer_right: float = 0.401  # rad 오른쪽 한계 (실측 우 23도). 0 이하면 max_steer 와 같게
    # 곡률 바닥값: 커브 방향으로는 최소 curv_ff * atan(축거 * 경로곡률) 만큼은 꺾는다 (0 = 끔).
    # pure pursuit 은 목표점 하나만 겨눠서, 바깥 선만 보이고 차가 경로 바깥에 있는 급커브에서 조향이 작게 나온다.
    # 더하지 않고 '최소값'으로만 써서, 경로 위에 잘 있을 때(PP ≈ 곡률 조향)는 두 배로 꺾지 않는다.
    curv_ff: float = 0.0
    curv_ff_x: float = 0.5         # 경로 시작에서 경로를 따라 이 거리(m) 구간의 국소 곡률을 쓴다
    curv_ff_min: float = 0.3       # 1/m. 이보다 완만한 곡률(R 3.3 m 이상)은 무시 (직선 잡음)
    curv_ff_inside: float = 0.10   # m. 경로 시작점이 커브 반대쪽으로 이만큼 넘으면(차가 확실히 안쪽) 끔
    curv_ff_span: float = 0.30     # m. 경로가 이보다 짧으면 곡률이 튀어서 안 씀
    curv_ff_kmax: float = 2.0      # 1/m. 곡률 상한 (R0.5). 엉터리 곡률(12-04 bag 에서 6~9)로 끝까지 꺾지 않게. 0 = 상한 없음
    curv_ff_inside_single: float = 0.20  # m. 한쪽 선만 보일 때의 curv_ff_inside. 한쪽 선 2차식 경로는 커브 직전에
                                         #   시작점이 커브 반대쪽으로 9~16 cm 밀려 보여서 '이미 안쪽'으로 잘못 판정됨 (12-04 bag 164418)
    curv_block_counter: float = 1.0      # 1 = 앞에 커브가 보이면(|곡률| >= curv_ff_min) 커브 반대쪽으로는 안 꺾고 0 으로 묶음. 0 = 끔
    curv_block_max: float = 0.0    # rad. 0 묶음은 반대 조향이 이보다 작을 때만 (0 = 크기 상관없이 묶음).
                                   #   크게 반대로 꺾으려는 건 착시가 아니라 실제로 차가 커브 안쪽에 있는 것
    curv_ff_pp_tol: float = 0.02   # rad. PP 가 이보다 크게 반대 방향을 원하면 ff 를 안 씀
                                   #   (PP 가 왼쪽을 원한다 = 이미 우커브 안쪽으로 파고든 상태)
    curv_ff_sharp_k: float = 0.0   # 1/m. 앞 곡률이 이보다 급하면(급커브) 위 PP 반대 게이트를 건너뛰고 ff 유지. 0 = 끔
    head_floor_gain: float = 0.0   # 오른쪽(안쪽) 선만 보이고 경로 방향(heading)이 오른쪽으로 head_floor_dead 보다 크면
                                   #   최소 이만큼 × (|heading| − dead) 오른쪽 조향 (PP 는 가까운 점만 봐서 0 일 때). 0 = 끔
    head_floor_dead: float = 0.10  # rad. 이보다 작은 heading 은 무시 (직선 흔들림)
    fork_a_right_limit: float = 0.0  # A 구간 단일 왼쪽 선에서 허용하는 우조향 (0 = 보호 끔)
    fork_b_turn_gain: float = 0.0  # B 출구에서 우커브가 확인될 때 경로 방향에 비례하는 최소 우조향
    fork_b_turn_dead: float = 0.10  # B 출구 우조향 보조를 시작할 경로 방향 오차
    outer_far_x: float = 0.0       # m. 왼쪽(우커브 바깥) 선만 보이고 경로가 이보다 멀리서 시작하면 = 우커브 한가운데서
                                   #   바깥을 향함 → 오른쪽으로 최소 outer_far_steer. 0 = 끔 (curve_right_only 일 때만)
    outer_far_steer: float = 0.25  # rad. 그때 오른쪽 최소 조향
    outer_far_frames: float = 4.0  # 이 프레임 수만큼 연속일 때만 (커브 아닌 곳에서 1~3 프레임 잠깐 걸리는 것 무시)
    outer_head_min: float = 0.0    # rad. 왼쪽(바깥) 선만 보이고 차선 heading 이 오른쪽으로 이보다 크면 = 우커브 한가운데
                                   #   → 오른쪽 최소 outer_head_steer. 0 = 끔. 경로가 짧고 휘어 PP 가 직진만 겨눌 때
                                   #   (12-07 bag 140237 라바콘 전 우커브: heading −0.6~−1.2 인데 조향 −0.07 → 바깥으로)
    outer_head_steer: float = 0.35 # rad. 그때 오른쪽 최소 조향
    map_corner_gain: float = 0.0   # 지도상 코너 안(/map/hint lost_steer)인데 바깥 선만 보이면 지도 조향 × 이 값을 최소 조향으로. 0 = 끔
    map_corner_min: float = 0.2    # rad. 지도 조향이 이보다 클 때만 (코너 안)
    map_corner_min_head: float = 0.0  # rad. 카메라 경로 방향 |heading| 이 이보다 클 때만 (바깥 선이 앞을 가로지름). 0 = 검사 안 함
    head_floor_map_gate: float = 0.0  # 1 = 지도(/map/hint)가 있으면 코너 감속 거리(speed_cap < 99) 안에서만 head_floor. 0 = 지도 무시
    outer_head_frames: float = 3.0 # 연속 프레임 수
    curv_ff_hold: float = 0.0      # s. ff 가 약해지거나 꺼지면 바로 떨어뜨리지 않고 이 시간에 걸쳐 줄임 (0 = 바로).
                                   #   선이 깜빡여(바깥 선만 ↔ 양쪽) ff 가 −20° ↔ 0 으로 튀며 와리가리하는 것 방지
    curv_ff_outer: float = 0.0     # 커브 바깥 선만 보일 때 쓰는 ff 세기 (0 = curv_ff 그대로).
                                   #   바깥 선만 보임 = 이미 바깥으로 밀리는 중 → 진입 때 세게 (12-04 bag 204544 27 초)
    curv_ff_kmax_outer: float = 0.0  # 1/m. 그때의 곡률 상한 (0 = curv_ff_kmax 그대로)
    curve_right_only: float = 0.0  # 1 = 왼쪽 곡률은 커브로 안 봄 (트랙 커브가 전부 우회전). 0 = 양쪽
    curv_ff_inside_fade: float = 0.0  # 1 = 커브 안쪽으로 들어간 만큼 ff 를 줄여 curv_ff_inside(_single) 에서 0.
                                   #   0 = 예전처럼 그 거리를 넘는 순간 끔 (켜졌다 꺼졌다 하며 12° 씩 튐)
    curv_ff_gate_heading: float = 0.0  # rad. 경로 방향(heading)이 이미 커브 쪽으로 이만큼 꺾여 있으면
                                   #   PP 가 반대를 겨눠도 ff 를 씀 (안쪽 선에 붙어 돌 때 PP 가 경로 앞부분만 보고
                                   #   반대쪽을 겨눔 → 직진해서 바깥으로 밀림). 0 = 끔
    # 횡오차 적분: 작은 조향각이 바퀴에 안 먹어서(서보·링크 유격) 한쪽으로 붙은 채 가는 것 보정
    lat_ki: float = 0.0            # rad / (m·s). 0 = 끔
    lat_i_max: float = 0.06        # rad. 적분 조향 최대
    lat_i_steer: float = 0.15      # rad. PP 조향이 이보다 크면(커브) 적분을 멈춤
    lat_i_decay: float = 0.0       # 1/s. 커브에서 적분값을 이 비율로 줄임 (0 = 예전처럼 유지).
                                   #   커브 전 직선에서 쌓인 값이 코너 출구·직선 복귀까지 남지 않게
    lat_i_curve_reset: float = 0.0  # 1 = 커브가 보이는데 적분이 커브 반대쪽이면 0 으로 (0 = 끔)
    sat_slowdown: float = 0.6      # 조향 한계에 걸리면 v *= (한계/필요각)^이 값 (0 = 감속 안 함)
    steer_filter: float = 0.6      # 0~1, 1 = 필터 없음
    steer_rate_max: float = 0.0    # rad/s. 조향이 1 초에 바뀔 수 있는 최대량 (0 = 제한 없음).
                                   #   곡률 ff·0 묶음이 한 프레임에 켜졌다 꺼지면 12° 씩 튐 → 몇 프레임에 나눠서
    v_max: float = 1.2             # m/s 직선 최고 속도
    v_min: float = 0.35            # 커브 최저 속도
    v_boost: float = 1.6           # no_speed_limit 구간
    a_lat_max: float = 1.6         # 횡가속도 한계 → 커브 속도
    turn_slow_steer: float = 0.18  # rad. 이 조향각부터 속도 상한을 낮춘다.
    turn_full_slow_steer: float = 0.30  # rad. 이 조향각부터 turn_speed 상한을 적용한다.
    turn_speed: float = 0.0       # m/s 급회전 상한. 0 = 끔.
    accel: float = 1.5             # 가속 제한 m/s^2 (감속은 즉시)
    start_speed: float = 0.4       # 정지·저속에서 출발할 때 0 부터가 아니라 이 속도부터 바로 (0 = 끔)
    heading_speed_gain: float = 0.6  # 헤딩 오차가 크면 감속
    lost_hold_sec: float = 0.4     # 차선 놓치면 이 시간 동안 직전 조향 유지
    lost_speed: float = 0.3
    # 커브에서 차선을 놓치면(안쪽 선이 화면 밖으로 빠짐) 바로 서지 않고 커브 쪽으로 끝까지 꺾어 다시 찾기
    lost_search_dist: float = 0.0  # m. 놓친 뒤 이 거리까지만 찾고 그래도 없으면 정지. 0 = 끔
    lost_search_speed: float = 0.3  # m/s
    lost_search_curve_sec: float = 1.0  # s. 놓치기 전 이 시간 안에 커브가 보였어야 그쪽으로 찾음
    lost_search_dir_sec: float = 2.0    # s. 찾는 방향 = 이 시간 동안 본 커브 곡률 합의 부호 (마지막 한 프레임 X)
    lost_creep_dist: float = 0.0   # m. 놓치고 찾기·유지까지 끝나도 못 찾으면 서지 않고 조향 0 으로 이 거리까지 천천히 직진하며
                                   #   다시 찾기 (선이 1 m 앞에만 보이면 서 있어서는 영영 못 잡음). 0 = 끔
    lost_creep_speed: float = 0.3  # m/s
    # 우커브 입구 미리 감속 (lane_core inner_curve_k → /lane/target T_INNER). 두 선 평균 경로엔 아직 커브가 안 보여도
    # 안쪽 선이 먼저 휘면 inner_slow_sec 동안 inner_slow_speed 이하로. 0 = 끔
    inner_slow_speed: float = 0.0  # m/s
    inner_slow_sec: float = 0.6    # s
    lost_search_heading: float = 0.26  # rad. 마지막 경로 방향이 커브 반대로 이보다 크면 찾지 않음 (엉뚱한 방향 방지)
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
        # 경로가 lookahead 보다 멀리서 시작 (커브에서 바깥 선만 멀리 보일 때 흔함).
        # path[0] 를 겨누면 경로 앞부분 방향(커브)을 무시하고 직진해 버린다
        # → 경로 시작점에서 경로를 따라 ld 만큼 더 간 점을 겨눈다.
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


def path_is_straight(path, p: ControlParams):
    """경로 첫 구간과 끝 구간 방향 차이가 straight_max_turn 보다 작고 길이가 0.4 m 이상이면 직선."""
    if path is None or len(path) < 4:
        return False
    if float(np.hypot(*(path[-1] - path[0]))) < 0.4:
        return False
    a0 = math.atan2(*(path[1] - path[0])[::-1])
    a1 = math.atan2(*(path[-1] - path[-2])[::-1])
    return abs(math.remainder(a1 - a0, 2 * math.pi)) < p.straight_max_turn


def pure_pursuit(path, speed, p: ControlParams, ld_floor=0.0):
    ld = float(np.clip(p.lookahead_base + p.lookahead_gain * max(0.0, speed),
                       p.lookahead_min, p.lookahead_max))
    ld = max(ld, ld_floor)
    tx, ty = lookahead_point(path, ld)
    ld_act = max(1e-3, math.hypot(tx, ty))
    alpha = math.atan2(ty, tx)
    delta = math.atan2(2.0 * p.wheelbase * math.sin(alpha), ld_act)
    return float(delta), (tx, ty), ld


def path_curvature_ahead(path, p: ControlParams):
    """경로 앞부분의 부호 있는 국소 곡률 (1/m, + 왼쪽).

    경로 전체를 2차식으로 다시 맞추면 '직선 다음 급커브' 모양에서 먼 커브의 곡률이 가까운 직선까지 번진다
    (직선 위인데 R1.1 커브로 나옴). 그래서 경로 시작점부터 경로를 따라 curv_ff_x 만큼의 구간만 보고,
    시작·중간·끝 세 점을 지나는 원의 곡률을 쓴다."""
    if path is None or len(path) < 3:
        return 0.0
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    span = min(max(p.curv_ff_x, 0.15), s[-1])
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


def curve_ahead(path, p: ControlParams, kmax=None):
    """앞쪽 국소 곡률 (1/m, + 왼쪽). 경로가 짧거나 곡률이 curv_ff_min 보다 완만하면 0 (커브 아님).
    kmax: 곡률 상한 (None = curv_ff_kmax)."""
    if path is None or len(path) < 3 or path[-1, 0] - path[0, 0] < p.curv_ff_span:
        return 0.0
    k = path_curvature_ahead(path, p)
    if abs(k) < p.curv_ff_min:
        return 0.0
    if p.curve_right_only > 0 and k > 0:
        return 0.0          # 트랙 커브는 전부 우회전 → 왼쪽 곡률은 인식 오차 (커브 아님)
    kmax = p.curv_ff_kmax if kmax is None else kmax
    if kmax > 0:
        k = float(np.clip(k, -kmax, kmax))
    return k


def fork_near_path(path):
    """Return at most the first 32 cm of a path when it starts near the car."""
    if len(path) < 3 or path[0, 0] > 0.85:
        return None
    distance = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if distance[-1] < 0.22:
        return None
    end = min(0.32, distance[-1])
    endpoint = [np.interp(end, distance, axis) for axis in path.T]
    return np.vstack((path[distance < end], endpoint))


def curvature_floor(want, path, p: ControlParams, single=False, heading=None, only_line=0):
    """pure pursuit 조향(want)이 경로 곡률이 요구하는 조향보다 작으면 그만큼으로 키운다.
    single: 한쪽 선만 보임 → '이미 안쪽' 판정 기준을 curv_ff_inside_single 로.
    heading: 경로 방향 (rad, /lane/target). 이미 커브 쪽을 향하면 PP 반대 게이트를 건너뜀.
    only_line: +1 왼쪽 선만 / −1 오른쪽 선만 보임 / 0 둘 다·모름. 커브 바깥 선만 보이면 curv_ff_outer 로."""
    if p.curv_ff <= 0 and p.curv_ff_outer <= 0:
        return want, 0.0
    k = curve_ahead(path, p)
    if k == 0.0:
        return want, 0.0
    # 우커브(k<0)의 바깥 = 왼쪽 선. 바깥 선만 보이면 이미 바깥으로 밀리는 중 → 세게, 곡률 상한도 따로
    outer = p.curv_ff_outer > 0 and only_line * k < 0
    gain = p.curv_ff_outer if outer else p.curv_ff
    if gain <= 0:
        return want, 0.0
    if outer and p.curv_ff_kmax_outer > 0:
        k = curve_ahead(path, p, kmax=p.curv_ff_kmax_outer)
    # PP 가 커브 반대쪽으로 꺾으려 하면 차가 이미 커브 안쪽을 향하고 있다 → 덮어쓰지 않는다
    # (12-04 bag: PP +0.03~+0.26 인데 ff 가 -0.2 로 덮어써서 우커브 안쪽 선으로 파고듦)
    heading_in = (p.curv_ff_gate_heading > 0 and heading is not None
                  and heading * k > 0 and abs(heading) >= p.curv_ff_gate_heading)
    # 12-04 bag 173155: 우커브 안쪽 선에 붙어 돌 때 PP +5~14° (왼쪽) → ff 꺼짐 → 7 초 직진 → 선 놓치고 정지.
    # 경로 방향이 이미 커브 쪽이면 PP 가 반대를 겨누는 건 경로 앞부분이 옆으로 비켜 있어서일 뿐 → ff 유지.
    # (아침 bag 105906 처럼 경로가 커브 반대쪽을 향하다 꺾이는 곳에서는 그대로 게이트가 막음)
    # 12-08 bag 164233 21.5 초·162209 41.3 초: 급커브(곡률 1.4~1.9) 직전 2차식 착시로 PP 가 왼쪽 +0.11~+0.21 →
    # ff 꺼짐 + 반대 조향 0 묶음 → 0.6 초 조향 0 으로 늦게 꺾어 바깥으로 (162209 는 차선 놓치고 정지)
    sharp = p.curv_ff_sharp_k > 0 and abs(k) >= p.curv_ff_sharp_k
    if want * k < 0 and abs(want) > p.curv_ff_pp_tol and not heading_in and not sharp:
        return want, 0.0
    # 차가 이미 커브 안쪽에 있으면(경로 시작점이 커브 반대쪽) 쓰지 않는다 → PP 가 되돌리게 둔다
    y0 = float(path[0, 1])
    inside = p.curv_ff_inside_single if single else p.curv_ff_inside
    if sharp:
        inside = max(inside, p.curv_ff_inside_single)   # 급커브: 안쪽 판정을 넉넉히 (6 cm 로는 커브 입구에서 바로 꺼짐)
    ff = gain * math.atan(p.wheelbase * k)
    if y0 * k < 0:
        if p.curv_ff_inside_fade > 0:
            # 안쪽으로 들어간 만큼 ff 를 줄여 inside 에서 0 (켜짐/꺼짐 대신 연속으로).
            # 12-04: 같은 우커브·안쪽 10 cm 에서 ff 꺼짐(173155) → 7 초 직진해 바깥으로, ff 켜짐(201255) → 안쪽 선 밟음
            ff *= max(0.0, 1.0 - abs(y0) / max(inside, 1e-3))
            if ff == 0.0:
                return want, 0.0
        elif abs(y0) > inside:
            return want, 0.0
    return (min(want, ff) if ff < 0 else max(want, ff)), ff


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
        self.lat_i = 0.0             # 횡오차 적분 조향 (rad)
        self.lost_odo = None         # 지도 보조(lost_follow): 차선을 놓친 순간의 엔코더 거리
        self.last_heading = 0.0      # 마지막 유효 프레임의 경로 방향
        self.curve_sign = 0          # 최근에 본 커브 방향 (+1 왼쪽 / -1 오른쪽)
        self.curve_t = None
        self.curve_hist = []         # (시각, 곡률) 최근 커브 기록 → 찾기 방향은 lost_search_curve_sec 동안의 합
        self.search_dir = 0          # 차선 다시 찾기: 꺾는 방향 (0 = 안 함)
        self.search_odo = None       # 찾기 시작한 엔코더 거리
        self.search_done = False     # 이번 놓침에서 찾기를 끝냈거나 안 하기로 함
        self.far_n = 0               # outer_far 연속 프레임 수
        self.far_t = None            # outer_far 가 마지막으로 걸린 시각
        self.head_n = 0              # outer_head 연속 프레임 수
        self.ff_mem, self.ff_t = 0.0, None   # curv_ff_hold: 최근 가장 센 ff 와 그 시각
        self.inner_t = None          # inner_slow: 마지막으로 우커브 입구(T_INNER)를 본 시각
        self.fork_a_guard = False
        self.fork_near_direction = 0
        self.fork_near_frames = 0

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

    def step(self, *args, free_lr=False, head_floor=True, creep=True, curve_preview=None,
             first_curve=False, curve_ff_scale=1.0, overrides=None, **kw):
        """free_lr: 왼쪽 조향이 정상인 미션 구간(갈림길 등)이면 True → 우커브 전용 처리
        (curve_right_only, curv_block_counter) 를 끈다. 12-07 bag 134403: 갈림길 B 경로 왼쪽 굽이에서
        PP 가 왼쪽 +0.2~+0.87 을 원했는데 0 으로 묶여 직진 → 경로 밖으로 0.55 m."""
        if (not free_lr and head_floor and creep and curve_preview is None and not first_curve
                and curve_ff_scale == 1.0 and not overrides):
            return self._step(*args, **kw)
        base = self.p
        ch = {} if head_floor else {'head_floor_gain': 0.0}   # head_floor_stages 밖이면 heading 바닥 조향 끔
        if curve_preview is not None:
            ch['curv_ff_x'] = curve_preview
        if curve_ff_scale != 1.0:
            ch.update(curv_ff=base.curv_ff * curve_ff_scale, curv_ff_outer=base.curv_ff_outer * curve_ff_scale)
        if first_curve:
            ch['curv_ff_sharp_k'] = 0.8
        if not creep:
            ch['lost_creep_dist'] = 0.0                      # lost_creep_stages 밖이면 직진 재탐색 끔
        if free_lr:
            ch.update(curve_right_only=0.0, curv_block_counter=0.0)
        if overrides:
            ch.update(overrides)
        self.p = replace(base, **ch)
        try:
            return self._step(*args, **kw)
        finally:
            self.p = base

    def _step(self, t, dt, valid, path, heading, measured_speed, boost=False, lat=None,
              hint=None, odo=None, single=False, only_line=0, bias=0, inner=False, fork_a=False, fork_b=False,
              fork_exit=False):
        """lat: 횡오차 (m, /lane/target).
        hint: 지도 보조 (map_node /map/hint 를 dict 로, 없으면 None → 예전과 완전히 같음)
              {'speed_cap': m/s, 'lost_steer': rad, 'lost_speed': m/s (0 = 끔), 'lost_dist': m}
        odo: 엔코더 누적 거리 (lost_follow 거리 제한용).
        반환: (speed m/s, steering rad, info dict)."""
        p = self.p
        info = {}
        steer_prev = self.steer
        mapped_right = hint is not None and hint.get('lost_steer', 0.0) < -p.map_corner_min
        path_valid = valid and path is not None and len(path) >= 2
        near = fork_near_path(path) if fork_exit and path_valid else None
        near_k = path_curvature_ahead(near, p)
        direction = int(math.copysign(1, near_k)) if abs(near_k) >= p.curv_ff_min and near_k else 0
        tangent = near[-1] - near[0] if near is not None else None
        if fork_b and direction == 0 and tangent is not None and heading is not None:
            near_heading = math.atan2(tangent[1], tangent[0])
            if near_heading < -p.fork_b_turn_dead and heading < -p.fork_b_turn_dead:
                direction = -1
        if direction and direction == self.fork_near_direction:
            self.fork_near_frames += 1
        else:
            self.fork_near_frames = int(bool(direction))
        self.fork_near_direction = direction
        fork_turn = direction if self.fork_near_frames >= 3 else 0
        if not fork_a or p.fork_a_right_limit <= 0 or mapped_right:
            self.fork_a_guard = False
        elif path_valid:
            self.fork_a_guard = single and only_line > 0
        if path_valid:
            self.last_valid_t = t
            trusted = self._trust(lat, heading)
            # 12-10 bag 001327 19.5·27.1·28.7 초: 직선 0.85 m/s 에서 Ld 0.46 m → 오른쪽으로 15 cm 밀린 걸 왼쪽 끝까지(+0.34)
            # 꺾고 (조향 반응 0.2~0.25 초 늦음) 넘어가서 와리가리. 직선에서 빠를 때만 멀리 본다 (커브 입구는 그대로)
            ld_floor = 0.0
            if p.straight_lookahead > 0 and measured_speed >= p.straight_min_speed and \
                    (hint is None or float(hint.get('speed_cap', 99.0)) >= 98.0) and \
                    curve_ahead(path, p) == 0.0 and path_is_straight(path, p):
                ld_floor = p.straight_lookahead
            want, target, ld = pure_pursuit(path, measured_speed, p, ld_floor)
            pp = want
            want, ff = curvature_floor(want, path, p, single, heading, only_line)
            if self.fork_a_guard and ff < 0.0:
                want, ff = pp, 0.0
            if self.fork_a_guard and self.ff_mem < 0.0:
                self.ff_mem, self.ff_t = 0.0, None
            if p.curv_ff_hold > 0:
                held = 0.0
                if self.ff_t is not None and t - self.ff_t < p.curv_ff_hold:
                    held = self.ff_mem * (1.0 - (t - self.ff_t) / p.curv_ff_hold)
                if ff != 0.0 and (held == 0.0 or (ff * held > 0 and abs(ff) >= abs(held))):
                    self.ff_mem, self.ff_t = ff, t          # 더 세거나 새로 켜짐 → 기억
                elif held != 0.0 and ff * held >= 0:
                    ff = held                               # 약해짐/꺼짐 → 서서히
                    want = min(want, ff) if ff < 0 else max(want, ff)
            kc_now = curve_ahead(path, p)
            if self.fork_a_guard:
                kc_now = max(0.0, kc_now)
                self.curve_hist = [(tt, k) for tt, k in self.curve_hist if k >= 0.0]
                if self.curve_sign < 0:
                    self.curve_sign, self.curve_t = 0, None
            if kc_now != 0.0:
                self.curve_sign, self.curve_t = (1 if kc_now > 0 else -1), t
                self.curve_hist.append((t, kc_now))
            self.curve_hist = [h for h in self.curve_hist if t - h[0] < p.lost_search_dir_sec]
            self.last_heading = heading
            self.search_odo, self.search_done, self.search_dir = None, False, 0
            self.creep_odo = None
            if p.lat_ki > 0 and lat is not None:
                if p.lat_i_curve_reset > 0 and kc_now != 0.0 and self.lat_i * kc_now < 0:
                    # 커브가 보이는데 적분이 반대쪽 → 비움. 긴 직선에서 쌓인 왼쪽 +3.4° 가 우커브 진입 조향을
                    # 상쇄해 0 으로 묶임 (12-04 bag 210001 두 번째 커브 34.9~35.7 초, 첫 커브는 적분이 안 쌓여 괜찮음)
                    self.lat_i = 0.0
                elif abs(pp) < p.lat_i_steer and measured_speed > 0.2:
                    self.lat_i = float(np.clip(self.lat_i + p.lat_ki * lat * dt, -p.lat_i_max, p.lat_i_max))
                elif abs(pp) >= p.lat_i_steer and p.lat_i_decay > 0:
                    self.lat_i *= max(0.0, 1.0 - p.lat_i_decay * dt)
                want += self.lat_i
            # 12-09 bag 193115 36.0 초: 3구간 시작(코너 4.3 m 앞) 오른쪽 선만 멀리 보여 heading −0.47 로 잘못 나옴 →
            # head_floor 가 −0.37 rad 로 꺾어 와리가리 시작. 지도가 있으면 코너 근처에서만
            near_corner = (p.head_floor_map_gate <= 0 or hint is None or
                           float(hint.get('speed_cap', 99.0)) < 98.0)
            if p.head_floor_gain > 0 and heading is not None and bias == 0 and only_line < 0 and \
                    p.curve_right_only > 0 and heading < -p.head_floor_dead and near_corner:
                # 12-08 bag 170521 17.6~18.8 초: 3구간 끝 우커브 입구, 안쪽(오른쪽) 선만 보이고 경로 방향 −0.15~−0.31 rad 인데
                # 경로 시작이 0.6 m 앞이라 PP 가 그 시작점만 겨눠 −0.02 → 1.3 m/s 로 1.2 초 직진 → 선이 화면 밖 → 정지
                # 오른쪽(안쪽) 선만 보이고 경로가 오른쪽으로 꺾여 있을 때만 (우커브 입구). 갈림길(bias)·free_lr 구간 제외
                want = min(want, -p.head_floor_gain * (-heading - p.head_floor_dead))
            far_now = (p.outer_far_x > 0 and p.curve_right_only > 0 and only_line > 0 and bias == 0
                       and float(path[0, 0]) > p.outer_far_x)
            self.far_n = self.far_n + 1 if far_now else 0
            if far_now and self.far_n >= p.outer_far_frames:
                # 바깥(왼쪽) 선만 멀리 앞을 가로질러 보임: 2차식 경로는 거의 직진으로 나오지만 실제로는 우커브 바깥을 향함
                # (12-04 bag 210830 횡단보도 뒤 우커브 52~58 초: 경로 시작 0.8 m·왼쪽 +11 cm → −5~−10° 만 꺾다 바깥 선에 닿음)
                want = min(want, -p.outer_far_steer)
                outer_far = True
                self.far_t = t
            else:
                outer_far = False
            head_now = (p.outer_head_min > 0 and only_line > 0 and bias == 0 and heading is not None
                        and heading < -p.outer_head_min)
            self.head_n = self.head_n + 1 if head_now else 0
            outer_head = head_now and self.head_n >= p.outer_head_frames
            if outer_head:
                want = min(want, -p.outer_head_steer)
            map_corner = False
            if p.map_corner_gain > 0 and hint is not None and bias == 0:
                # 12-09 bag 193115 3구간 우커브 40.7~41.8 초: 지도는 코너 안(−0.39 rad)인데 바깥(왼쪽) 선만 보여
                # 경로가 왼쪽(+0.25~+0.8 rad)을 향함 → 1.3 초 직진하다 바깥 선까지 밀림
                ms = float(hint.get('lost_steer', 0.0))
                # 12-10 bag 002518 26.7~27.1 초: 지도가 코너를 0.4 초 일찍 잡음. 경로는 거의 직진(+0.12~−0.15)인데
                # −0.39 로 미리 꺾음 → 양쪽 선 보이자 풀림 → 실제 코너에서 다시 꺾음. 경로가 크게 틀어져 보일 때만
                head_ok = p.map_corner_min_head <= 0 or (heading is not None and abs(heading) >= p.map_corner_min_head)
                if abs(ms) > p.map_corner_min and only_line * ms < 0 and head_ok:
                    floor = ms * p.map_corner_gain
                    want = min(want, floor) if floor < 0 else max(want, floor)
                    map_corner = True
            if p.curv_block_counter > 0 and not map_corner:
                # 앞에 커브가 보이는데 반대쪽으로 꺾으려 하면 0 으로 묶음 (커브 직전 2차식 착시로 PP 가 반대쪽을 겨눔.
                # 12-04 bag 164418: 우커브 직전 0.45 초 왼쪽/직진 → 바깥 선 넘음)
                kc = curve_ahead(path, p)
                if want * kc < 0 and (p.curv_block_max <= 0 or abs(want) < p.curv_block_max):
                    want = 0.0
            # A short right-facing path can confirm the B exit even if its fitted curvature is nearly zero.
            if (fork_b and p.fork_b_turn_gain > 0 and heading < -p.fork_b_turn_dead
                    and fork_turn < 0):
                turn = min(0.30, p.fork_b_turn_gain * (-heading - p.fork_b_turn_dead))
                want = min(want, -turn)
            if near is not None and (not fork_turn or want * fork_turn < 0.0):
                # Follow the near tangent until the turn reaches the car.
                tangent_path = np.vstack((near[0], near[0] + 4.0 * tangent))
                want, target, ld = pure_pursuit(tangent_path, measured_speed, p)
                want = float(np.clip(want, -0.12, 0.12))
            if self.fork_a_guard:
                want = max(want, -p.fork_a_right_limit)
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
            if inner:
                self.inner_t = t
            if p.inner_slow_speed > 0 and self.inner_t is not None and t - self.inner_t < p.inner_slow_sec:
                # 12-08 bag 184830 26.2 초: 첫 커브 안쪽 선이 휘는 게 보였는데 경로는 곧아서 1.1 m/s 로 들어가 바깥 선까지 감
                v = min(v, p.inner_slow_speed)
            if 0.0 < p.turn_speed < v_cap and p.turn_full_slow_steer > p.turn_slow_steer:
                # 곡률 추정이 작아져도 실제 조향 명령이 큰 동안에는 가속하지 않는다.
                angle = max(abs(delta), abs(steer_prev), abs(self.steer))
                fraction = np.clip((angle - p.turn_slow_steer) /
                                   (p.turn_full_slow_steer - p.turn_slow_steer), 0.0, 1.0)
                v = min(v, (1.0 - fraction) * v_cap + fraction * p.turn_speed)
            if hint is not None:
                v = min(v, hint['speed_cap'])   # 지도: 코너 전 감속 / 카메라 의심 (낮추기만)
            self.lost_odo = None
            info = {'outer_far': outer_far, 'outer_head': outer_head, 'map_corner': map_corner, 'target': target, 'ld': ld, 'kappa': kappa, 'want': want, 'sat': sat, 'ff': ff, 'lat_i': self.lat_i,
                    'pp': pp, 'delta': delta,
                    'trusted': trusted}
        elif self._map_lost_follow(hint, odo):
            # 지도 보조: 차선을 놓쳐도 lost_dist 까지는 지도 곡률대로 천천히 가며 다시 찾기
            self.prev_valid = False
            self.lat_i = 0.0
            lo, hi = steer_limits(p)
            self.steer += p.steer_filter * (float(np.clip(hint['lost_steer'], lo, hi)) - self.steer)
            v = hint['lost_speed']
            info = {'map_lost_follow': True}
        elif self._lost_search(t, odo):
            # 커브에서 놓침: 안쪽 선이 커브 쪽 화면 밖으로 빠진 것 → 그쪽으로 끝까지 꺾어 천천히 다시 찾기
            self.prev_valid = False
            self.lat_i = 0.0
            lo, hi = steer_limits(p)
            self.steer += p.steer_filter * ((hi if self.search_dir > 0 else lo) - self.steer)
            v = p.lost_search_speed
            info = {'lost_search': self.search_dir}
        elif self.last_valid_t is not None and t - self.last_valid_t < p.lost_hold_sec:
            self.prev_valid = False
            self.lat_i = 0.0
            v = min(self.speed_cmd, p.lost_speed)
        elif self._lost_creep(odo):
            # 12-08 bag 174810 87 초: 갈림길 코너 뒤 선이 1 m 앞에만 남아 차선을 놓침 → 찾기 끝나고 28 초 정지.
            # 조향 0 으로 천천히 직진하면 선이 가까워져 다시 잡힘
            self.prev_valid = False
            self.lat_i = 0.0
            self.steer += p.steer_filter * (0.0 - self.steer)
            v = p.lost_creep_speed
            info = {'lost_creep': True}
        else:
            self.prev_valid = False
            self.lat_i = 0.0
            v = 0.0
        if self.fork_a_guard:
            self.steer = max(self.steer, -p.fork_a_right_limit)
            if not path_valid and (self.last_valid_t is None or t - self.last_valid_t >= p.lost_hold_sec):
                v = 0.0
        # 가속만 제한 (감속은 즉시). 출발할 때는 start_speed 까지 바로 (바퀴가 겨우 도는 느린 구간 건너뛰기)
        if v > self.speed_cmd:
            floor = min(v, p.start_speed) if p.start_speed > 0 else 0.0
            v = max(min(v, self.speed_cmd + p.accel * dt), floor)
        self.speed_cmd = v
        if p.steer_rate_max > 0:
            dmax = p.steer_rate_max * dt
            self.steer = float(np.clip(self.steer, steer_prev - dmax, steer_prev + dmax))
        return v, self.steer, info

    def _lost_creep(self, odo):
        """찾기·유지가 끝나도 못 찾았을 때 lost_creep_dist 까지 직진 재탐색할지 (놓칠 때마다 한 번)."""
        p = self.p
        if p.lost_creep_dist <= 0 or odo is None:
            return False
        if getattr(self, 'creep_odo', None) is None:
            self.creep_odo = odo
        return abs(odo - self.creep_odo) < p.lost_creep_dist

    def _lost_search(self, t, odo):
        """차선을 놓친 이번 프레임에 다시 찾기를 할지. 놓친 순간 방향을 정하고 lost_search_dist 까지만."""
        p = self.p
        if p.lost_search_dist <= 0 or odo is None or self.search_done:
            return False
        if self.search_odo is None:
            # 마지막 한 프레임 방향이 아니라 최근 lost_search_curve_sec 동안 곡률 합의 부호.
            # 12-09 bag 235735 63.1~63.3 초: 갈림길 뒤 우커브(k −1~−3, 0.6 초) 끝에 2차식 오차로 왼쪽 +0.5~0.8 이
            # 0.17 초 → 63.76 초 놓치자 왼쪽으로 끝까지 꺾음 (콘 입구에서 왼쪽으로 감)
            recent = self.curve_t is not None and t - self.curve_t < p.lost_search_curve_sec
            ksum = sum(k for tt, k in self.curve_hist if t - tt < p.lost_search_dir_sec)
            d = (1 if ksum > 0 else -1) if (recent and ksum != 0.0) else 0
            if p.curve_right_only > 0:
                # 커브는 전부 우회전 → 찾는 방향은 오른쪽뿐. 바깥 선만 멀리 가로질러 보이다 놓치면 마지막 경로 방향이
                # 왼쪽 +49° 같은 착시라 방향 검사는 건너뜀 (12-04 bag 212715 48.8 초: 검사에 걸려 안 찾고 정지)
                recent_far = self.far_t is not None and t - self.far_t < p.lost_search_curve_sec
                d = -1 if (d < 0 or recent_far) else 0
                heading_bad = False
            else:
                heading_bad = self.last_heading * d < -p.lost_search_heading
            if d == 0 or heading_bad:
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
