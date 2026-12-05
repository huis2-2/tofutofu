"""지면 좌표의 차선 점들 → 좌/우 경계 → 중앙 경로. ROS 와 무관 (테스트 가능).

좌표: x 앞, y 왼쪽, 원점 = 뒷바퀴 축 (m)

알고리즘
1) 경계선 점 = yellow_line + dashed_line + zigzag_line
2) 좌/우 경계를 앞쪽으로 bin 단위 추적 (sliding window). 시작 예상 위치는
   직전 프레임 다항식 (없으면 중심 ± 차선폭/2)
3) 각 경계를 y = a x^2 + b x + c 로 피팅 (다음 프레임 추적용). 지그재그 쪽은 1차(직선) → 직진 헤딩 유지
4) 중앙 경로 (path_from_points 1): 2차식 대신 칸마다 찾은 선 위치(점)를 부드럽게 이어서 만든다.
   2차식은 '직선 다음 커브'를 곡률이 고르게 퍼진 곡선으로 만들어 커브 0.7 m 전부터 휘어 보인다.
   양쪽 다 보이면 평균, 한쪽만 보이면 그 선에서 차선폭/2 만큼 옆 (두 경우가 이어지는 곳은 끊기지 않게 맞춤)
   path_from_points 0 = 예전처럼 2차식끼리 평균 / 법선 방향으로 차선폭/2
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
    T_LEFT, T_RIGHT, T_LEFT_DASHED, T_RIGHT_DASHED, T_ZIGZAG, T_BIAS, T_WIDTH = range(15)
TARGET_LEN = 15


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
    # 경로를 칸마다 찾은 점에서 만들기 (1) / 예전 2차식 (0)
    path_from_points: float = 1.0
    point_smooth: float = 0.15   # m. 점을 앞뒤 이 거리 안의 점들로 2차 피팅해 다듬음 (클수록 매끈, 커브 시작이 무뎌짐)


@dataclass
class Side:
    poly: np.ndarray = None      # y(x) 계수 (np.polyfit 순서)
    n_bins: int = 0
    x_far: float = 0.0           # 실제로 점을 찾은 가장 먼 x
    x_near: float = 0.0          # 실제로 점을 찾은 가장 가까운 x
    dashed_ratio: float = 0.0
    zigzag: bool = False
    px: np.ndarray = None        # 칸마다 찾은 선 위치 x (m)
    py: np.ndarray = None        # 다듬은 y
    pm: np.ndarray = None        # 다듬은 기울기 dy/dx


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
    width: float = 0.50
    flip_rejected: bool = False  # 한쪽 선 횡오차 급변으로 이번 프레임을 버림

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
        t[T_LEFT] = 1.0 if self.left.poly is not None else 0.0
        t[T_RIGHT] = 1.0 if self.right.poly is not None else 0.0
        t[T_LEFT_DASHED] = self.left.dashed_ratio
        t[T_RIGHT_DASHED] = self.right.dashed_ratio
        t[T_ZIGZAG] = float(self.zigzag)
        t[T_BIAS] = float(bias)
        t[T_WIDTH] = self.width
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


def smooth_points(xs, ys, span, zigzag=False):
    """칸 점들을 앞뒤 span 안의 점으로 국소 2차 피팅 → (다듬은 y, 기울기). 지그재그는 전체 직선."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if zigzag or len(xs) < 3:
        c = np.polyfit(xs, ys, 1) if len(xs) >= 2 else np.array([0.0, ys[0]])
        return np.polyval(c, xs), np.full(len(xs), c[0])
    yo, mo = np.empty(len(xs)), np.empty(len(xs))
    for i, x in enumerate(xs):
        sel = np.abs(xs - x) <= span + 1e-9
        if sel.sum() < 3:
            sel = np.argsort(np.abs(xs - x))[:3]
        deg = 2 if np.ptp(xs[sel]) >= span else 1
        c = np.polyfit(xs[sel] - x, ys[sel], deg)
        yo[i], mo[i] = c[-1], c[-2]
    return yo, mo


def side_at(side, x, ext):
    """다듬은 선 점에서 x 의 (y, 기울기, 유효). 점 범위 밖은 끝 기울기로 ext 까지만 직선 연장."""
    px, py, pm = side.px, side.py, side.pm
    y = np.interp(x, px, py)
    m = np.interp(x, px, pm)
    lo, hi = x < px[0], x > px[-1]
    y = np.where(lo, py[0] + pm[0] * (x - px[0]), y)
    y = np.where(hi, py[-1] + pm[-1] * (x - px[-1]), y)
    ok = (x >= px[0] - ext - 1e-9) & (x <= px[-1] + ext + 1e-9)
    return y, m, ok


def _offset_on_grid(side, xs, sgn, half, ext):
    """선 점을 법선 방향으로 half 만큼 옮긴 곡선을 xs 위에서 (y, 유효). sgn −1 = 왼쪽 선 → 오른쪽으로."""
    y, m, ok = side_at(side, xs, ext)
    n = np.sqrt(1.0 + m * m)
    ox, oy = xs - sgn * m * half / n, y + sgn * half / n
    ox, oy = ox[ok], oy[ok]
    keep = np.concatenate([[True], np.diff(np.maximum.accumulate(ox)) > 1e-6]) if len(ox) else ok[:0]
    ox, oy = ox[keep], oy[keep]                 # 급커브 안쪽으로 접히는 점은 버림
    if len(ox) < 2:
        return np.zeros_like(xs), np.zeros(len(xs), bool)
    return np.interp(xs, ox, oy), (xs >= ox[0] - 1e-9) & (xs <= ox[-1] + 1e-9)


def points_center(left, right, xs, half, ext):
    """점 기반 중앙선 y(xs). 반환 (cy, ok)."""
    est, oks, raw = [], [], []
    for side, sgn in ((left, -1.0), (right, 1.0)):
        if side.px is None:
            continue
        e, ok = _offset_on_grid(side, xs, sgn, half, ext)
        est.append(e)
        oks.append(ok)
        raw.append(side_at(side, xs, ext))
    if len(est) == 1:
        return est[0], oks[0]
    (yl, _, okl), (yr, _, okr) = raw
    both = okl & okr
    cy = np.where(both, 0.5 * (yl + yr), np.where(oks[0], est[0], est[1]))
    ok = both | oks[0] | oks[1]
    if both.any():
        # 한쪽만 보이는 구간은 양쪽 평균과 맞닿는 곳에서 끊기지 않게 차이만큼 옮김
        idx = np.nonzero(both)[0]
        for k in (0, 1):
            only = oks[k] & ~both & ~oks[1 - k]
            for j in np.nonzero(only)[0]:
                b = idx[np.argmin(np.abs(idx - j))]
                if oks[k][b]:
                    cy[j] = est[k][j] + (cy[b] - est[k][b])
    return cy, ok


def path_state(path, x_ref, span=0.25):
    """경로의 x_ref 에서 (횡오차, 헤딩, 곡률). x_ref 앞뒤 span 안의 점만 2차 피팅 (없으면 가까운 5점)."""
    d = np.abs(path[:, 0] - x_ref)
    sel = d <= span
    if sel.sum() < 4:
        sel = np.argsort(d)[:min(5, len(path))]
    pts = path[sel]
    deg = 2 if len(pts) >= 4 and np.ptp(pts[:, 0]) > 0.1 else 1
    c = np.polyfit(pts[:, 0], pts[:, 1], deg)
    d1 = np.polyval(np.polyder(c), x_ref)
    d2 = np.polyval(np.polyder(c, 2), x_ref) if deg == 2 else 0.0
    return float(np.polyval(c, x_ref)), float(math.atan(d1)), float(d2 / (1.0 + d1 * d1) ** 1.5)


def _shift_poly(poly, dy):
    if poly is None:
        return None
    p = np.array(poly, np.float64)
    p[-1] += dy
    return p


class LaneEstimator:

    def __init__(self, params=None):
        self.p = params or LaneParams()
        self.prev_left = None
        self.prev_right = None
        self.width = self.p.lane_width
        self.lost_frames = 0
        self.hug = 0.0
        self.prev_lat = None         # 급변 검사 기준 횡오차 (hug·offset 전). 양쪽 선이 보였거나 변화가 작았던
                                     #   프레임에서만 갱신 → 문턱 바로 아래로 두 번 나눠 뛰는 오인을 막음

    # ----- 상태 조작 -----
    def lane_change(self, direction):
        """direction +1: 왼쪽 차선으로, -1: 오른쪽 차선으로."""
        w = self.width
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
        self.prev_lat = None         # 차선 변경은 횡오차가 차선 폭만큼 바뀌는 게 정상 → 급변 검사 건너뜀

    def reset(self):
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
            if not xs and prev is None and xc > p.x_min + p.start_window:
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
        side.px = np.asarray(xs, float)
        side.py, side.pm = smooth_points(xs, ys, p.point_smooth, side.zigzag)
        side.n_bins = len(xs)
        side.x_far = xs[-1]
        side.x_near = xs[0]
        side.dashed_ratio = n_dashed / max(1, n_total)
        return side

    # ----- 메인 -----
    def update(self, xy, cls, bias=0, offset=0.0):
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

        # 같은 선을 양쪽에서 잡았거나 너무 넓으면 신뢰 낮은 쪽 버림
        if left.poly is not None and right.poly is not None:
            xm = np.linspace(p.x_min, min(p.x_max, p.x_min + 0.6), 5)
            gap = float(np.mean(_polyval(left.poly, xm) - _polyval(right.poly, xm)))
            if gap < p.width_min_ratio * p.lane_width or gap > p.width_max_ratio * p.lane_width:
                if left.n_bins >= right.n_bins:
                    right = Side()
                else:
                    left = Side()
            else:
                self.width = 0.9 * self.width + 0.1 * float(np.clip(
                    gap, 0.8 * p.lane_width, 1.2 * p.lane_width))
        elif left.poly is not None or right.poly is not None:
            self.width += 0.05 * (p.lane_width - self.width)

        # 갈림길: 지시 방향 경계만 사용
        if bias > 0 and left.poly is not None:
            right = Side()
        elif bias < 0 and right.poly is not None:
            left = Side()

        res.left, res.right = left, right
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
        if p.path_from_points > 0 and (left.poly is not None or right.poly is not None):
            cy, ok = points_center(left, right, xs, half, p.bin_size)
            path = np.column_stack([xs, cy])[ok] if ok.sum() >= 3 else None
        elif left.poly is not None and right.poly is not None:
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
            res.path = path
            res.lateral_error, res.heading, res.curvature = self._state(path)
            both = left.poly is not None and right.poly is not None
            if both or self.prev_lat is None or \
                    abs(res.lateral_error - self.prev_lat) < 0.5 * p.flip_jump_ratio * self.width:
                self.prev_lat = res.lateral_error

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

    def _flip_jump(self, path, left, right):
        """한쪽 선만 보이는데 횡오차가 직전보다 차선 폭의 flip_jump_ratio 배 넘게 바뀌었으면 True."""
        p = self.p
        if p.flip_jump_ratio <= 0 or self.prev_lat is None:
            return False
        if (left.poly is None) == (right.poly is None):
            return False
        lat = self._state(path)[0]
        return abs(lat - self.prev_lat) > p.flip_jump_ratio * self.width

    def _state(self, path):
        """/lane/target 의 횡오차·헤딩·곡률. 점 경로는 x_ref 근처만, 예전 2차식 경로는 전체 2차 피팅."""
        p = self.p
        if p.path_from_points > 0:
            return path_state(path, p.x_ref)
        c = np.polyfit(path[:, 0], path[:, 1], 2)
        d1 = np.polyval(np.polyder(c), p.x_ref)
        d2 = np.polyval(np.polyder(c, 2), p.x_ref)
        return float(np.polyval(c, p.x_ref)), float(math.atan(d1)), float(d2 / (1.0 + d1 * d1) ** 1.5)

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
        res.parking = dist(PARKING, -half - 1.2, -half + 0.15)  # 오른쪽 주차 구역
