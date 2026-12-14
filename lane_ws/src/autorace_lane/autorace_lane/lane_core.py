"""지면 좌표의 차선 점들 → 좌/우 경계 → 중앙 경로. ROS 와 무관 (테스트 가능).

좌표: x 앞, y 왼쪽, 원점 = 뒷바퀴 축 (m)

알고리즘
1) 경계선 점 = yellow_line + dashed_line + zigzag_line
2) 좌/우 경계를 앞쪽으로 bin 단위 추적 (sliding window). 시작 예상 위치는
   직전 프레임 다항식 (없으면 중심 ± 차선폭/2)
3) 각 경계를 y = a x^2 + b x + c 로 피팅. 지그재그 쪽은 1차(직선)로 피팅 → 직진 헤딩 유지
4) 중앙 경로: 양쪽 다 있으면 평균, 한쪽만 있으면 경계에서 법선 방향으로 차선폭/2
5) 갈림길 bias: +1(A) 왼쪽 경계만, -1(B) 오른쪽 경계만 사용
6) 차선 변경 요청(+1 왼쪽 / -1 오른쪽): 추적 상태를 차선폭만큼 옮겨 옆 차선을 잡는다
7) 특징 거리: 정지선/횡단보도/주차선/마름모의 앞바퀴 기준 거리
"""

from dataclasses import dataclass, field
import math

import numpy as np

YELLOW, DASHED, HORIZONTAL, ZIGZAG, CROSSWALK, PARKING, DIAMOND = 1, 2, 3, 4, 5, 6, 7
BOUNDARY_IDS = (YELLOW, DASHED, ZIGZAG)

# /lane/target (Float32MultiArray) 인덱스
T_VALID, T_LAT, T_HEADING, T_CURV, T_STOP, T_CROSS, T_PARK, T_DIAMOND, \
    T_LEFT, T_RIGHT, T_LEFT_DASHED, T_RIGHT_DASHED, T_ZIGZAG, T_BIAS, T_WIDTH, T_INNER = range(16)
TARGET_LEN = 16


@dataclass
class LaneParams:
    lane_width: float = 0.50        # 도면: 차선 500 mm
    x_min: float = 0.32          # 카메라에 보이는 가장 가까운 지면 (뒷바퀴 기준)
    x_max: float = 1.20
    bin_size: float = 0.08
    margin: float = 0.12         # 예상 위치 ± margin 안의 점만 사용
    first_margin: float = 0.20   # 이전 추정이 없을 때 첫 bin 탐색 폭
    min_points_bin: int = 3
    min_bins: int = 3
    max_gap_bins: int = 5        # 점선 틈 허용
    quad_min_span: float = 0.32  # 선이 이 길이(m) 이상 보일 때만 2차 피팅
    start_window: float = 0.35   # 이전 추정이 없으면 차 가까이(x_min+이 값 안)에서 시작해야 함
    start_window_initial: float = 0.0  # 켠 뒤 처음 차선을 잡기 전까지만 쓰는 start_window (0 = 같음). 출발선에 놓은 위치에 따라
                                       # 선이 0.65~0.75 m 부터 보여 영영 못 잡고 출발 안 함 (12-09 bag 191635)
    wheelbase: float = 0.26      # 원점(뒷바퀴) → 앞바퀴
    x_ref: float = 0.55          # 횡오차/헤딩을 재는 앞쪽 거리
    feature_min_points: int = 15
    zigzag_min_points: int = 30
    width_min_ratio: float = 0.6  # 좌우 간격이 이보다 좁으면 같은 선을 잡은 것
    width_max_ratio: float = 1.6
    path_points: int = 16
    # 커브 바깥 붙기: 차 최소 회전 반경(좌 0.71 / 우 0.61 m)이 커브보다 커서, 바깥쪽으로 붙어 반경을 늘린다
    hug_kappa0: float = 0.4      # 이 곡률(1/m, R2.5m)보다 급한 커브부터
    hug_gain: float = 0.10       # 곡률 1 당 이동 (m)
    hug_max: float = 0.10        # 최대 이동 (m). 차선폭 0.5 에서 차가 선을 밟지 않을 만큼
    hug_filter: float = 0.3      # 0~1, 프레임마다 목표로 다가가는 비율 (갑자기 튀지 않게)
    # 한쪽 선만 보일 때 횡오차가 한 프레임에 (차선 폭 × 이 값)보다 크게 튀면 그 프레임은 버림 (valid = 0).
    # 커브에서 안쪽 선을 반대편 선으로 잘못 잡으면 경로가 차선 밖으로 넘어가 탈선한다 (12-04 bag). 0 = 끔
    flip_jump_ratio: float = 0.5
    # 한쪽 선만 보일 때, 그 선이 가까운 끝(x_near)에서 반대쪽에 이만큼(m) 넘어가 있으면 좌우를 바꿔 붙인다. 0 = 끔
    # (12-10 bag 153206 23.7 초: 우커브에서 선을 놓친 뒤 차 왼쪽 0.63 m 의 바깥 노란선을 '오른쪽 선'으로 잡아
    #  경로가 트랙 밖으로 → 탈선. 오른쪽 경계가 차 왼쪽에 있을 수는 없음)
    side_swap_margin: float = 0.10
    # 차선 모드 커브는 전부 우커브라 실제로 생기는 오인식은 '바깥(왼쪽) 선을 오른쪽 선으로' 뿐.
    # True 면 그 방향(오른쪽→왼쪽)만 바꾼다. 장애물·갈림길에서 차가 선을 넘을 때 왼쪽 선을 잘못 옮기지 않게
    side_swap_right_only: bool = True
    # 우커브 입구 감지: 안쪽(오른쪽) 선은 이미 오른쪽으로 휘는데 바깥(왼쪽) 선은 아직 곧게 보임 (바깥 선이 휘는 곳은 더 멀다).
    # 두 선 평균 경로에는 커브가 거의 안 나타나 (12-08 bag 184830 26.2 초 첫 커브: 안쪽 곡률 −0.45, 바깥 +0.2, 경로 끝 −0.03 m)
    # 1.1 m/s 그대로 들어가 바깥 선까지 감. 감지하면 /lane/target T_INNER = 1 → controller 가 inner_slow_speed 로 미리 감속.
    # 경로는 바꾸지 않는다 (안쪽 선 경로로 바꿔도 PP 는 0.5 m 앞만 봐서 조향이 거의 안 바뀜). 0 = 끔
    inner_curve_k: float = 0.0       # 1/m. 오른쪽 선의 보인 끝 곡률이 이보다 오른쪽으로 급하고
    inner_curve_diff: float = 0.4    # 1/m. 왼쪽 선 곡률보다 이만큼 더 오른쪽일 때
    # 차선 변경 직후 새 차로 선이 하나도 안 보이면, 변경 전에 따라가던 선을 계속 추적하고 경로만 차로 폭만큼 옮긴다
    # (12-10 bag 134340 55.94 초: 박스가 흰 점선을 가려 마스크에 노란선만 → 오른쪽 변경 즉시 차선 놓침 → 0.7 초 뒤
    #  노란선을 다시 왼쪽 선으로 잡아 원래(박스) 차로로 복귀, 42.9 초엔 6 초 정지). 이 프레임 수 동안만. 0 = 끔
    change_anchor_frames: int = 90


@dataclass
class Side:
    poly: np.ndarray = None      # y(x) 계수 (np.polyfit 순서)
    n_bins: int = 0
    x_far: float = 0.0           # 실제로 점을 찾은 가장 먼 x
    x_near: float = 0.0          # 실제로 점을 찾은 가장 가까운 x
    dashed_ratio: float = 0.0
    zigzag: bool = False
    virtual: bool = False        # 변경 전 선을 차로 폭만큼 옮긴 가상 선 (종류 모름으로 보냄)


@dataclass
class LaneResult:
    valid: bool = False
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    left: Side = field(default_factory=Side)
    right: Side = field(default_factory=Side)
    lateral_error: float = 0.0
    heading: float = 0.0
    curvature: float = 0.0
    stop_line: float = -1.0
    crosswalk: float = -1.0
    parking: float = -1.0
    diamond: float = -1.0
    zigzag: int = 0
    inner_curve: bool = False    # (inner_curve_k) 우커브 입구: 안쪽 선만 먼저 휨
    width: float = 0.50
    flip_rejected: bool = False  # 한쪽 선 횡오차 급변으로 이번 프레임을 버림
    side_swapped: bool = False   # 한쪽 선이 반대편에 있어 좌우를 바꿔 붙임 (_fix_side)

    def target_array(self, bias):
        t = [0.0] * TARGET_LEN
        t[T_VALID] = 1.0 if self.valid else 0.0
        t[T_LAT] = self.lateral_error
        t[T_HEADING] = self.heading
        t[T_CURV] = self.curvature
        t[T_STOP] = self.stop_line
        t[T_CROSS] = self.crosswalk
        t[T_PARK] = self.parking
        t[T_DIAMOND] = self.diamond
        t[T_LEFT] = 1.0 if self.left.poly is not None and not self.left.virtual else 0.0
        t[T_RIGHT] = 1.0 if self.right.poly is not None and not self.right.virtual else 0.0
        t[T_LEFT_DASHED] = self.left.dashed_ratio
        t[T_RIGHT_DASHED] = self.right.dashed_ratio
        t[T_ZIGZAG] = float(self.zigzag)
        t[T_BIAS] = float(bias)
        t[T_WIDTH] = self.width
        t[T_INNER] = 1.0 if self.inner_curve else 0.0
        return t


def _polyval(poly, x):
    return np.polyval(poly, x)


def curve_hug(path, p):
    """경로 앞쪽에서 가장 급한 곡률 → 바깥쪽 이동량 (m, + 왼쪽). 오른쪽 커브면 + (왼쪽으로 붙기)."""
    if path is None or len(path) < 3 or p.hug_max <= 0:
        return 0.0
    cpoly = np.polyfit(path[:, 0], path[:, 1], 2)
    xs = path[:, 0]
    d1 = np.polyval(np.polyder(cpoly), xs)
    d2 = np.polyval(np.polyder(cpoly, 2), xs)
    kappa = d2 / (1.0 + d1 * d1) ** 1.5
    k = float(kappa[np.argmax(np.abs(kappa))])
    mag = float(np.clip(p.hug_gain * (abs(k) - p.hug_kappa0), 0.0, p.hug_max))
    return -math.copysign(mag, k)


def _end_curv(side):
    """선 다항식의 보인 끝(x_far) 곡률 (1/m, + 왼쪽)."""
    x = side.x_far
    d1 = 2.0 * side.poly[0] * x + side.poly[1]
    return float(2.0 * side.poly[0] / (1.0 + d1 * d1) ** 1.5)


def _shift_poly(poly, dy):
    if poly is None:
        return None
    p = np.array(poly, np.float64)
    p[-1] += dy
    return p


class LaneEstimator:

    def __init__(self, params=None):
        self.p = params or LaneParams()
        self.swap_hold = 0
        self.side_swap_enabled = True  # 노드가 장애물·갈림길·라바콘 구간에서 끈다 (side_swap_skip_stages)
        self.ever_valid = False      # 켠 뒤 한 번이라도 차선을 잡았는지 (start_window_initial). reset() 에서도 유지
        self.prev_left = None
        self.prev_right = None
        self.width = self.p.lane_width
        self.lost_frames = 0
        self.hug = 0.0
        self.prev_lat = None         # 마지막으로 받아들인 프레임의 횡오차 (hug·offset 전)
        self.anchor = None           # 차선 변경 전 추적 선 [왼쪽 poly, 오른쪽 poly, 옮긴 차로 수 (+ 왼쪽), 남은 프레임]

    # ----- 상태 조작 -----
    def lane_change(self, direction):
        """direction +1: 왼쪽 차선으로, -1: 오른쪽 차선으로."""
        w = self.width
        if self.p.change_anchor_frames > 0 and (self.prev_left is not None or self.prev_right is not None):
            if self.anchor is None:
                self.anchor = [self.prev_left, self.prev_right, 0, 0]
            self.anchor[2] += 1 if direction > 0 else -1
            self.anchor[3] = self.p.change_anchor_frames
        if direction > 0:
            base = self.prev_left if self.prev_left is not None else (
                _shift_poly(self.prev_right, w))
            self.prev_right = base
            self.prev_left = _shift_poly(base, w)
        elif direction < 0:
            base = self.prev_right if self.prev_right is not None else (
                _shift_poly(self.prev_left, -w))
            self.prev_left = base
            self.prev_right = _shift_poly(base, -w)
        self.swap_hold = 60          # 차선 변경 뒤 ~2 초는 옛 선이 반대편에 있는 게 정상 → 좌우 바꿈 안 함
        self.prev_lat = None         # 차선 변경은 횡오차가 차선 폭만큼 바뀌는 게 정상 → 급변 검사 건너뜀

    def reset(self):
        self.anchor = None
        self.prev_left = None
        self.prev_right = None
        self.prev_lat = None

    # ----- 추적 -----
    def _track(self, pts, cls, prev, y0, other_poly=None):
        p = self.p
        side = Side()
        if len(pts) == 0:
            return side
        edges = np.arange(p.x_min, p.x_max + 1e-6, p.bin_size)
        xs, ys, n_dashed, n_total, n_zig = [], [], 0, 0, 0
        gap = 0
        order = np.argsort(pts[:, 0])
        sx, sy, sc = pts[order, 0], pts[order, 1], cls[order]
        idx = np.searchsorted(sx, edges)
        for i in range(len(edges) - 1):
            xc = 0.5 * (edges[i] + edges[i + 1])
            if len(xs) >= 2:
                # 이번 프레임에서 찾은 점으로 선형 외삽 (+ 이전 다항식과 평균)
                slope = (ys[-1] - ys[-2]) / max(1e-6, xs[-1] - xs[-2])
                y_exp = ys[-1] + slope * (xc - xs[-1])
                if prev is not None:
                    y_exp = 0.5 * (y_exp + _polyval(prev, xc))
                margin = p.margin
            elif len(xs) == 1:
                y_exp = ys[-1] if prev is None else 0.5 * (ys[-1] + _polyval(prev, xc))
                margin = p.margin
            else:
                y_exp = _polyval(prev, xc) if prev is not None else y0
                margin = p.margin if prev is not None else p.first_margin
            window = p.start_window if self.ever_valid or p.start_window_initial <= 0 else \
                max(p.start_window, p.start_window_initial)
            if not xs and prev is None and xc > p.x_min + window:
                break  # 먼 곳에서 처음 잡히는 선은 반대편 선이 휘어 들어온 것일 수 있다
            a, b = idx[i], idx[i + 1]
            if b - a < p.min_points_bin:
                gap += 1
                if gap > p.max_gap_bins and xs:
                    break
                continue
            by, bc = sy[a:b], sc[a:b]
            sel = np.abs(by - y_exp) < margin
            if other_poly is not None:
                # 반대쪽 경계와 너무 가까운 점은 제외 (같은 선 두 번 잡기 방지)
                sel &= np.abs(by - _polyval(other_poly, xc)) > p.lane_width * 0.35
            if sel.sum() < p.min_points_bin:
                gap += 1
                if gap > p.max_gap_bins and xs:
                    break
                continue
            gap = 0
            xs.append(xc)
            ys.append(float(np.median(by[sel])))
            n_total += int(sel.sum())
            n_dashed += int((bc[sel] == DASHED).sum())
            n_zig += int((bc[sel] == ZIGZAG).sum())
        if len(xs) < p.min_bins:
            return side
        side.zigzag = n_zig >= p.zigzag_min_points and n_zig > 0.3 * n_total
        if side.zigzag:
            # 지그재그: 모든 점 직선 피팅 → 좌우 흔들림 평균 = 직진 헤딩
            deg = 1
        else:
            # 2차는 선이 충분히 길게 보일 때만 (짧은 구간 2차 피팅은 끝이 휘어 경로가 꺾임)
            deg = 2 if xs[-1] - xs[0] >= p.quad_min_span else 1
        poly = np.polyfit(xs, ys, deg)
        if deg == 1:
            poly = np.concatenate([[0.0], poly])
        side.poly = poly
        side.n_bins = len(xs)
        side.x_far = xs[-1]
        side.x_near = xs[0]
        side.dashed_ratio = n_dashed / max(1, n_total)
        return side

    def _adjacent_boundary(self, pts, cls, side, opposite, direction):
        """반대편 경계에서 한 차로 폭 떨어진 첫 경계를 확인한다."""
        if opposite.poly is None:
            return side
        expected = _shift_poly(opposite.poly, direction * self.width)
        if side.poly is not None:
            xs = np.linspace(side.x_near, side.x_far, 5)
            error = direction * (_polyval(side.poly, xs) - _polyval(expected, xs))
            if float(np.median(error)) <= self.width * 0.35:
                return side
        dashed = cls == DASHED
        adjacent = self._track(pts[dashed], cls[dashed], expected, 0.0, other_poly=opposite.poly)
        if adjacent.poly is not None:
            return adjacent
        # 반대쪽 점선 기준으로 한 차로 폭보다 멀리 있는 선은 인접 경계로 쓰지 않는다.
        return Side() if opposite.dashed_ratio > 0.5 else side

    # ----- 메인 -----
    def update(self, xy, cls, bias=0, offset=0.0, fork_zone=False):
        """xy: (N, 2) 지면 좌표, cls: (N,) 마스크 클래스 값. bias: +1 A(왼쪽) / -1 B(오른쪽) / 0.
        offset: 경로를 차선 중앙에서 옆으로 옮김 (m, + 왼쪽). 주차 전 왼쪽으로 붙기 등."""
        p = self.p
        res = LaneResult(width=self.width)
        bmask = np.isin(cls, BOUNDARY_IDS)
        bpts, bcls = xy[bmask], cls[bmask]

        half = self.width / 2.0
        left = self._track(bpts, bcls, self.prev_left, half)
        right = self._track(bpts, bcls, self.prev_right, -half,
                            other_poly=left.poly)

        # 두 경계가 너무 멀면 바깥 실선보다 현재 차로에 인접한 경계를 다시 찾는다.
        # 두 선이 잡히면 점선을 기준으로 삼고, 종류가 같으면 가까이 보이는 쪽을 쓴다.
        if bias == 0:
            left_priority = (left.poly is not None, left.dashed_ratio > 0.5, -left.x_near)
            right_priority = (right.poly is not None, right.dashed_ratio > 0.5, -right.x_near)
            if left_priority >= right_priority:
                right = self._adjacent_boundary(bpts, bcls, right, left, -1)
            else:
                left = self._adjacent_boundary(bpts, bcls, left, right, 1)

        # 같은 선을 양쪽에서 잡았거나 너무 넓으면 신뢰 낮은 쪽 버림
        if left.poly is not None and right.poly is not None:
            xm = np.linspace(p.x_min, min(p.x_max, p.x_min + 0.6), 5)
            gap = float(np.mean(_polyval(left.poly, xm) - _polyval(right.poly, xm)))
            if gap < p.width_min_ratio * p.lane_width or gap > p.width_max_ratio * p.lane_width:
                if bias > 0 or (bias == 0 and left.n_bins >= right.n_bins):
                    right = Side()
                else:
                    left = Side()
            else:
                self.width = 0.9 * self.width + 0.1 * float(np.clip(
                    gap, 0.8 * p.lane_width, 1.2 * p.lane_width))
        elif left.poly is not None or right.poly is not None:
            self.width += 0.05 * (p.lane_width - self.width)

        # 변경 직후에는 목표 차로의 오른쪽 경계가 아직 차의 왼쪽에 있을 수 있다.
        # 경계가 보인 첫 프레임에서 _anchor_lines가 anchor를 지우기 전에 확인한다.
        changing_lane = self.anchor is not None
        left, right = self._anchor_lines(bpts, bcls, left, right)
        if not changing_lane:
            left, right, res.side_swapped = self._fix_side(left, right)

        if fork_zone and bias:
            # The divider can be yellow too. Check one lane width farther out
            # for the outer boundary of the selected branch.
            chosen = left if bias > 0 else right
            inside = right if bias > 0 else left
            yellow = cls == YELLOW
            paired = Side()
            if bias < 0 and inside.poly is not None and not inside.virtual and inside.dashed_ratio >= 0.5:
                expected = _shift_poly(inside.poly, -self.width)
                outer = self._track(xy[yellow], cls[yellow], expected, 0.0, other_poly=inside.poly)
                lo, hi = max(inside.x_near, outer.x_near), min(inside.x_far, outer.x_far)
                if outer.poly is not None and hi - lo >= 0.12:
                    xs = np.linspace(lo, hi, 5)
                    gap = _polyval(inside.poly, xs) - _polyval(outer.poly, xs)
                    if np.all((gap >= 0.70 * self.width) & (gap <= 1.30 * self.width)):
                        paired = outer
            if paired.poly is not None:
                chosen = paired
            else:
                seed = None if chosen.poly is None else _shift_poly(chosen.poly, bias * self.width)
                outer = self._track(xy[yellow], cls[yellow], seed, bias * self.width)
                if outer.poly is not None and chosen.poly is not None:
                    xs = np.linspace(outer.x_near, outer.x_far, 5)
                    separation = bias * (_polyval(outer.poly, xs) - _polyval(chosen.poly, xs))
                    if np.min(separation) < 0.5 * self.width:
                        outer = Side()
                if outer.poly is not None:
                    chosen = outer
                elif chosen.dashed_ratio >= 0.5:
                    chosen = Side()
                if chosen.poly is not None or inside.dashed_ratio < 0.5:
                    inside = Side()
            left, right = (chosen, inside) if bias > 0 else (inside, chosen)
        elif bias > 0 and left.poly is not None:
            right = Side()
        elif bias < 0 and right.poly is not None:
            left = Side()

        res.left, res.right = left, right
        res.inner_curve = (p.inner_curve_k > 0 and bias == 0 and left.poly is not None and right.poly is not None
                           and _end_curv(right) <= -p.inner_curve_k
                           and _end_curv(left) - _end_curv(right) >= p.inner_curve_diff)
        res.zigzag = int(left.zigzag) + int(right.zigzag)
        res.width = self.width

        # 경로는 실제로 선이 보인 범위까지만 (보이지 않는 먼 곳으로 다항식 외삽 금지)
        x_far = max([s.x_far for s in (left, right) if s.poly is not None], default=p.x_max)
        x_end = float(np.clip(x_far + p.bin_size, p.x_min + 0.3, p.x_max))
        # 시작도 선이 보인 곳부터 (커브에서 선이 멀리서만 보이면, 가까운 쪽 외삽이 갈고리처럼 꺾임)
        x_near = min([s.x_near for s in (left, right) if s.poly is not None], default=p.x_min)
        x_start = float(np.clip(x_near - p.bin_size, p.x_min, x_end - 0.2))
        xs = np.linspace(x_start, x_end, p.path_points)
        half = self.width / 2.0
        if left.poly is not None and right.poly is not None:
            cy = 0.5 * (_polyval(left.poly, xs) + _polyval(right.poly, xs))
            path = np.column_stack([xs, cy])
        elif left.poly is not None or right.poly is not None:
            poly, sgn = (left.poly, -1.0) if left.poly is not None else (right.poly, 1.0)
            y = _polyval(poly, xs)
            dy = _polyval(np.polyder(poly), xs)
            norm = np.sqrt(1.0 + dy * dy)
            # 왼쪽 경계 → 오른쪽(법선 -)으로, 오른쪽 경계 → 왼쪽으로 half 만큼
            path = np.column_stack([xs - sgn * dy * half / norm, y + sgn * half / norm])
        else:
            path = None

        if path is not None and self._flip_jump(path, left, right):
            res.flip_rejected = True
            path = None              # 이전 추적 상태는 그대로 두고 이번 프레임만 버림

        if path is None:
            self.lost_frames += 1
            if self.lost_frames > 15:
                self.reset()
            res.valid = False
        else:
            self.lost_frames = 0
            # 추적 상태 갱신 (없는 쪽은 반대편에서 추정)
            self.prev_left = left.poly if left.poly is not None else _shift_poly(right.poly, p.lane_width)
            self.prev_right = right.poly if right.poly is not None else _shift_poly(left.poly, -p.lane_width)
            res.valid = True
            self.ever_valid = True
            res.path = path
            cpoly = np.polyfit(path[:, 0], path[:, 1], 2)
            xr = p.x_ref
            d1 = np.polyval(np.polyder(cpoly), xr)
            d2 = np.polyval(np.polyder(cpoly, 2), xr)
            res.lateral_error = float(np.polyval(cpoly, xr))
            self.prev_lat = res.lateral_error
            res.heading = float(math.atan(d1))
            res.curvature = float(d2 / (1.0 + d1 * d1) ** 1.5)

        self._features(xy, cls, res)
        if res.valid:
            target = 0.0 if offset else curve_hug(res.path, p)   # 주차 등 offset 요청 중엔 끔
            self.hug += p.hug_filter * (target - self.hug)
            res.path = res.path + np.array([0.0, self.hug])
            res.lateral_error += self.hug
        if offset and res.valid:
            res.path = res.path + np.array([0.0, offset])
            res.lateral_error += offset
        return res

    def _anchor_lines(self, bpts, bcls, left, right):
        """차선 변경 뒤 새 차로 선이 하나라도 보이면 anchor 해제. 하나도 안 보이면 변경 전 선을 추적해 차로 수 × 폭만큼 옮긴 가상 선."""
        a = self.anchor
        if a is None:
            return left, right
        if left.poly is not None or right.poly is not None or a[3] <= 0 or a[2] == 0:
            self.anchor = None
            return left, right
        a[3] -= 1
        half = self.width / 2.0
        al = self._track(bpts, bcls, a[0], half)
        ar = self._track(bpts, bcls, a[1], -half, other_poly=al.poly)
        if al.poly is None and ar.poly is None:
            return left, right
        w = self.p.lane_width
        a[0] = al.poly if al.poly is not None else _shift_poly(ar.poly, w)
        a[1] = ar.poly if ar.poly is not None else _shift_poly(al.poly, -w)
        dy = a[2] * w                      # 왼쪽(+)으로 k 차로 = 새 차로 선은 옛 선에서 +k 폭
        src = al if al.poly is not None else ar
        nl = Side(poly=_shift_poly(a[0], dy), n_bins=src.n_bins, x_far=src.x_far, x_near=src.x_near, virtual=True)
        nr = Side(poly=_shift_poly(a[1], dy), n_bins=src.n_bins, x_far=src.x_far, x_near=src.x_near, virtual=True)
        return nl, nr

    def _fix_side(self, left, right):
        """한쪽 선만 보일 때 그 선이 차의 반대편에 있으면 (오른쪽 선이 차 왼쪽 / 왼쪽 선이 차 오른쪽) 좌우를 바꾼다."""
        m = self.p.side_swap_margin
        if self.swap_hold > 0:
            self.swap_hold -= 1
            return left, right, False
        if m <= 0 or not self.side_swap_enabled or (left.poly is None) == (right.poly is None):
            return left, right, False
        one = right if right.poly is not None else left
        if one.virtual:
            return left, right, False
        y = float(_polyval(one.poly, np.array([max(one.x_near, self.p.x_min)]))[0])
        if right.poly is not None and y > m:
            return right, Side(), True
        if left.poly is not None and y < -m and not self.p.side_swap_right_only:
            return Side(), left, True
        return left, right, False

    def _flip_jump(self, path, left, right):
        """한쪽 선만 보이는데 횡오차가 직전보다 차선 폭의 flip_jump_ratio 배 넘게 바뀌었으면 True."""
        p = self.p
        if p.flip_jump_ratio <= 0 or self.prev_lat is None:
            return False
        if (left.poly is None) == (right.poly is None):
            return False
        lat = float(np.polyval(np.polyfit(path[:, 0], path[:, 1], 2), p.x_ref))
        return abs(lat - self.prev_lat) > p.flip_jump_ratio * self.width

    def _features(self, xy, cls, res):
        """앞바퀴 → 특징 가장 가까운 가장자리 거리 (m). 없으면 -1."""
        p = self.p
        if res.valid:
            cpoly = np.polyfit(res.path[:, 0], res.path[:, 1], 2)
        else:
            cpoly = np.array([0.0, 0.0, 0.0])
        half = self.width / 2.0

        def dist(cid, lo, hi):
            sel = cls == cid
            if sel.sum() < p.feature_min_points:
                return -1.0
            pts = xy[sel]
            dy = pts[:, 1] - np.polyval(cpoly, pts[:, 0])
            pts = pts[(dy > lo) & (dy < hi)]
            if len(pts) < p.feature_min_points:
                return -1.0
            return float(np.percentile(pts[:, 0], 5) - p.wheelbase)

        res.stop_line = dist(HORIZONTAL, -half, half)
        res.crosswalk = dist(CROSSWALK, -half, half)
        res.diamond = dist(DIAMOND, -half, half)
        # 지그재그 선이 차선 근처에 보이면 경계로 추적하지 못해도 서행 신호로 (/lane/zigzag ≥ 1)
        if res.zigzag == 0 and dist(ZIGZAG, -half - 0.15, half + 0.15) >= 0.0:
            res.zigzag = 1
        res.parking = dist(PARKING, -half - 1.2, -half + 0.15)  # 오른쪽 주차 구역
