"""고정장애물 회피 (교수님 규칙 6번). ROS 무관.

  - 카메라: YOLO `fixed_obstacle` 박스의 아래 가장자리(바닥 접점)를 바닥 좌표로 → 물체마다 위치·폭.
    cone / parking_obstacle 은 이 미션 대상이 아니다 (각자 미션이 씀).
  - 물체 지도(ObstacleMap): 바퀴 거리 + 조향으로 자기 위치를 적분해서 본 물체를 기억한다.
    카메라는 차 바로 옆을 못 보므로, 지나가는 장애물을 기억해야 옆 차선 판단이 된다.
  - 변경 중 정지는 목표 차로 및 차량 바로 앞의 카메라 박스로 판단한다.

가운데 차로 기본 (center): 3차선에서 가장자리 차로(한쪽 노란 실선)에 있으면 가운데로 한 칸 옮기고,
피한 뒤에도 앞이 비면 가운데로 돌아온다. 가운데는 양쪽이 점선이라 어느 쪽으로든 한 칸이면 피한다.
(12-07 bag 141204/142915: 3차선에 들어서면 오른쪽 선이 안 보여 노란선만 따라가 1차선에 붙음)

현재 차로가 막히면 확인된 점선 너머의 빈 인접 차로를 고른다.
차선 노드에 /lane/change (+1 왼쪽 / -1 오른쪽)를 보내고, 새 차로의 횡오차와 헤딩이
안정될 때까지 추가 변경을 요청하지 않는다. 가까운 장애물은 진행 중에도 정지한다.
가운데 차로 유지 구간이 끝나면 A/B 표지를 기준으로 갈림길 방향을 고른다.
"""

import math
import time

import numpy as np

DASHED, SOLID, UNKNOWN = 'dashed', 'solid', 'unknown'


def boxes_to_footprints(dets, cls_idx, width, height, ground, min_conf=0.3, max_range=2.0,
                        box_width=0.30, edge=0.005, merge_ratio=0.0):
    """/yolo/detections [cls, conf, x1, y1, x2, y2]*N (정규화) → 바닥 자국 (M,3) [x, y_right, y_left].

    박스 아래 가장자리의 왼쪽·가운데·오른쪽 픽셀을 바닥으로 투영. x = 가운데 점(앞면), y 는 양 끝.
    화면 가장자리에 잘린 박스는 보이는 부분만큼만 좁게 나오므로, 잘린 쪽을 실제 박스 폭(box_width)까지 늘린다
    (12-07 bag 140237 75.8 초: 옆 차로 박스가 화면 오른쪽 끝에 잘려 폭 16 cm 로만 잡힘).
    ground: GroundModel (image_to_ground)."""
    a = np.asarray(dets, np.float64).reshape(-1, 6)
    a = a[(np.round(a[:, 0]) == cls_idx) & (a[:, 1] >= min_conf)]
    if not len(a):
        return np.zeros((0, 3))
    v = a[:, 5] * height
    uv = np.vstack([np.column_stack([a[:, 2] * width, v]),
                    np.column_stack([(a[:, 2] + a[:, 4]) * 0.5 * width, v]),
                    np.column_stack([a[:, 4] * width, v])])
    xy = ground.image_to_ground(uv).reshape(3, -1, 2)
    left, mid, right = xy[0], xy[1], xy[2]     # 화면 왼쪽 = 차량 +y
    out = np.column_stack([mid[:, 0], np.minimum(left[:, 1], right[:, 1]),
                           np.maximum(left[:, 1], right[:, 1])])
    if box_width > 0:
        cut_right = a[:, 4] >= 1.0 - edge   # 화면 오른쪽 끝 = 차량 −y 쪽이 잘림
        cut_left = a[:, 2] <= edge
        out[cut_right, 1] = np.minimum(out[cut_right, 1], out[cut_right, 2] - box_width)
        out[cut_left, 2] = np.maximum(out[cut_left, 2], out[cut_left, 1] + box_width)
    if box_width > 0 and merge_ratio > 0:
        # YOLO 가 앞뒤로 겹친 박스 둘을 한 상자로 잡으면 아래 끝은 가까운 박스, 옆 끝은 먼 박스라 폭이 넓게 나옴
        # (12-09 bag 195702 45.4 초: 0.5 m 폭 → 1차로까지 걸쳐 내 차로 막힘 → 박스 쪽으로 변경해 갇힘).
        # 먼 박스는 화면 가운데 쪽 → 차 정면을 걸치지 않는 넓은 자국은 가운데 쪽을 box_width 로 자름
        wide = (out[:, 2] - out[:, 1]) > merge_ratio * box_width
        right = wide & (out[:, 2] < 0)
        left = wide & (out[:, 1] > 0)
        out[right, 2] = out[right, 1] + box_width
        out[left, 1] = out[left, 2] - box_width
    ok = np.isfinite(out).all(axis=1) & (out[:, 0] > 0) & (np.hypot(out[:, 0], mid[:, 1]) < max_range)
    return out[ok]


def scan_to_points(ranges, angle_min, angle_inc, lidar_x=0.26, lidar_yaw=math.pi, flip=False,
                   range_min=0.05, range_max=3.0, body=(-0.10, 0.34, 0.12)):
    """LaserScan → 차량 좌표 (뒷바퀴 원점, +y 왼쪽) (N,2). 차 몸통(body: x_min, x_max, half_w) 안의 점은 뺀다.
    cone_ws 의 scan_to_points·drop_body 와 같은 계산 (설정도 cone.yaml 과 같게)."""
    r = np.asarray(ranges, np.float64)
    a = angle_min + angle_inc * np.arange(len(r))
    if flip:
        a = -a
    a = a + lidar_yaw
    ok = np.isfinite(r) & (r > range_min) & (r < range_max)
    pts = np.column_stack([lidar_x + r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])])
    if body is not None and body[2] > 0 and len(pts):
        inside = (pts[:, 0] >= body[0]) & (pts[:, 0] <= body[1]) & (np.abs(pts[:, 1]) <= body[2])
        pts = pts[~inside]
    return pts


def _segments(pts, gap):
    """각도 순으로 정렬해서 이웃 점 간격이 gap 보다 크면 끊은 덩어리들."""
    if not len(pts):
        return []
    pts = pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]
    d = np.hypot(*np.diff(pts, axis=0).T)
    return np.split(pts, np.nonzero(d > gap)[0] + 1)


def lidar_boxes(pts, x_min=-0.2, x_max=2.4, half_w=1.3, gap=0.10, min_points=3, max_size=0.55):
    """LiDAR 점만으로 박스 후보 (M,3) [x 앞면, y_min, y_max]. 카메라 없이도 박스 위치를 안다.
    벽·트랙 가장자리처럼 긴 덩어리(가로·세로 max_size 넘음)는 뺀다."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2) if pts is not None else np.zeros((0, 2))
    if not len(pts):
        return np.zeros((0, 3))
    pts = pts[(pts[:, 0] > x_min) & (pts[:, 0] < x_max) & (np.abs(pts[:, 1]) < half_w)]
    out = []
    for seg in _segments(pts, gap):
        if len(seg) < min_points:
            continue
        dx, dy = np.ptp(seg[:, 0]), np.ptp(seg[:, 1])
        if dx > max_size or dy > max_size:
            continue
        out.append((seg[:, 0].min(), seg[:, 1].min(), seg[:, 1].max()))
    return np.asarray(out, np.float64).reshape(-1, 3)


def lidar_refine(footprints, pts, cam_x=0.33, gap=0.08, min_points=3, bearing_margin=0.04,
                 min_ratio=0.35, max_ratio=1.3):
    """카메라 바닥 자국 (M,3) [x, y_right, y_left] 의 거리를 LiDAR 로 다시 잰다. 반환: (고친 자국, 맞춘 여부 (M,) bool).

    카메라는 방향(좌우 각도)은 정확하지만 거리는 카메라 각도 오차에 민감해서 멀수록 크게 틀린다
    (12-14 bag 133919 41~43 초: 카메라 1.9~2.5 m, LiDAR 1.2~1.4 m. 0.7 m 안쪽은 0.05 m 차이).
    박스의 좌우 방향(카메라 위치에서 본 각도 ± bearing_margin rad) 안의 LiDAR 점을 gap 으로 끊어 덩어리로 보고,
    카메라 거리 대비 비율이 min_ratio~max_ratio 인 덩어리 중 가장 가까운 것의 앞면으로 x 를 바꾼다.
    좌우 폭은 카메라 시선 방향 그대로 거리 비율만큼 줄이고, LiDAR 덩어리 폭과 합친다.
    가까운 박스에 가려 먼 박스가 LiDAR 에 안 보이면 (비율이 너무 작음) 카메라 값 그대로 둔다."""
    fp = np.asarray(footprints, np.float64).reshape(-1, 3).copy()
    matched = np.zeros(len(fp), bool)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(fp) or not len(pts):
        return fp, matched
    rel = pts - np.array([cam_x, 0.0])
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    for i, (x, yr, yl) in enumerate(fp):
        dx = x - cam_x
        if dx <= 0.02:
            continue
        lo, hi = math.atan2(yr, dx) - bearing_margin, math.atan2(yl, dx) + bearing_margin
        sel = pts[(ang >= lo) & (ang <= hi) & (rel[:, 0] > 0.0)]
        d_cam = math.hypot(dx, 0.5 * (yr + yl))
        best = None   # (앞면 x, 덩어리, 거리 비율)
        for seg in _segments(sel, gap):
            if len(seg) < min_points:
                continue
            front = seg[np.argmin(seg[:, 0])]
            ratio = math.hypot(front[0] - cam_x, front[1]) / d_cam
            if min_ratio <= ratio <= max_ratio and (best is None or front[0] < best[0]):
                best = (front[0], seg, ratio)
        if best is None:
            continue
        fx, seg, ratio = best
        fp[i] = [fx, min(yr * ratio, seg[:, 1].min()), max(yl * ratio, seg[:, 1].max())]
        matched[i] = True
    return fp, matched


def filter_far(footprints, near_range, max_steer, steer):
    """먼 박스(뒷바퀴 기준 거리 > near_range)는 조향이 max_steer 이하일 때만 남긴다. near_range <= 0 이면 그대로."""
    fp = np.asarray(footprints, np.float64).reshape(-1, 3)
    if near_range <= 0 or abs(steer) <= max_steer or not len(fp):
        return fp
    far = np.hypot(fp[:, 0], 0.5 * (fp[:, 1] + fp[:, 2])) > near_range
    return fp[~far]


def sees_obstacle(detections, obstacle_idx, min_conf):
    """YOLO 검출 (N*6: cls, conf, x1, y1, x2, y2) 에 고정 장애물이 하나라도 있는지. 거리 제한 없음."""
    d = np.asarray(detections, np.float64).reshape(-1, 6)
    return bool(np.any((np.round(d[:, 0]) == obstacle_idx) & (d[:, 1] >= min_conf)))


def seen_cap(v, now, seen_t, hold, cap):
    """박스를 본 뒤 hold 초 동안 전진 속도를 cap 이하로. cap <= 0 이면 그대로."""
    if v is None or v <= 0.0 or cap <= 0.0 or now - seen_t >= hold:
        return v
    return min(v, cap)


def fork_sign_turn(side, sign_x):
    # Image x increases rightward. The sign stays on the other side of the car.
    sign_offset = side * (sign_x - 0.5)
    return side * float(np.clip(1.2 * (0.30 - sign_offset), 0.0, 0.32))


def fork_sign_steer(side, sign_x, scan, wheelbase, front, rear, half_width, horizon=0.30):
    """Slow approach on the selected side of a visible sign, with a clear swept path."""
    if side not in (-1, 1) or sign_x is None:
        return None
    steer = fork_sign_turn(side, sign_x)
    return steer if sweep_clear(steer, scan, wheelbase, front, rear, half_width, horizon) else None


def sweep_clear(steer, scan, wheelbase, front, rear, half_width, horizon=0.30):
    if scan is None or not len(scan):
        return False
    curvature = math.tan(steer) / wheelbase
    distance = np.linspace(0.0, horizon, 8)
    yaw = curvature * distance
    dx = distance * np.sinc(yaw / np.pi)
    dy = 0.5 * curvature * distance**2 * np.sinc(yaw / (2.0 * np.pi))**2
    x = scan[:, 0, None] - dx
    y = scan[:, 1, None] - dy
    local_x = np.cos(yaw) * x + np.sin(yaw) * y
    local_y = -np.sin(yaw) * x + np.cos(yaw) * y
    return not np.any((local_x >= -rear) & (local_x <= front) & (np.abs(local_y) <= half_width))


def change_steer(side, lat, heading, lane_steer, max_left, max_right, min_lat=0.15, max_yaw=0.6,
                 align=False, entry_clear=True, settle_gain=1.3, settle_look=0.50, settle_min=0.08,
                 max_lat=0.0, taper=0.0):
    """차선 변경 중 조향: 목표 차로가 아직 min_lat 넘게 남았고 차가 그쪽으로 max_yaw 보다 덜 틀어졌으면
    그 방향 최대 조향, 아니면 차선 추종 조향(lane_steer) 그대로. 회피는 빨리 옆으로 빠질수록 유리
    (12-10 bag 141146 40.9~41.6 초: Pure Pursuit 가 최대의 50~70 % 만 써서 0.66 m 앞 박스를 못 비킴).
    lat: 목표 경로 횡오차 (+ 왼쪽), heading: 차로 방향 (+ = 차로가 차 기준 왼쪽 → 차는 오른쪽으로 틀어짐).
    lat/heading 을 모르면 lane_steer. 반환: (조향, 최대 조향을 썼는지).
    max_lat > 0: 횡오차가 max_lat × |side| 보다 크면 차선 인식이 엉뚱한 선을 잡은 것으로 보고 lane_steer
    (12-14 bag 184302 61~63 초: 한 칸 변경인데 횡오차 -1.1 m → 끝까지 최대 조향, 차가 40~50° 틀어져 차선 놓침).
    taper > 0: 진입각이 max_yaw 에 taper 만큼 가까워지면 최대 조향을 lane_steer 쪽으로 서서히 풀어 지연으로 인한 넘침을 줄임."""
    def _limit(steer):
        # 진입(합류) 전에는 변경 반대 방향으로 틀지 않는다 (12-14 bag 142921: 회피 중 반대 조향 → 박스 쪽으로 밀림)
        if not entry_clear and side and steer * side < 0:
            return 0.0
        return steer

    if not side:
        return lane_steer, False
    if lat is None or heading is None or max_yaw <= 0:
        return _limit(lane_steer), False
    if max_lat > 0 and abs(lat) > max_lat * abs(side):
        return _limit(lane_steer), False
    if align:
        # Maintain the merge angle until the rear clears the entry boundary.
        desired_yaw = (float(np.clip(math.atan2(lat, 0.40), -max_yaw, max_yaw))
                       if entry_clear else math.copysign(max_yaw, side))
        steer = float(np.clip(max(1.55, settle_gain) * (desired_yaw + heading), -max_right, max_left))
        return steer, steer == (max_left if side > 0 else -max_right)
    sgn = 1.0 if side > 0 else -1.0
    remaining = lat * sgn          # 목표가 변경 방향으로 남은 거리
    yaw = -heading * sgn           # 차가 변경 방향으로 틀어진 각
    if remaining > min_lat and yaw < max_yaw:
        full = max_left if sgn > 0 else -max_right
        if taper > 0 and yaw > max_yaw - taper:
            k = max(0.0, (max_yaw - yaw) / taper)
            return _limit(k * full + (1.0 - k) * lane_steer), False
        return full, True
    if entry_clear and settle_gain > 0 and abs(lat) > settle_min:
        # 정렬: 차선 추종(Pure Pursuit)보다 세게 목표 차로 가운데로 (12-14 bag 175846: 변경 후 9 초 동안 정렬 못 함)
        fb = float(np.clip(settle_gain * (math.atan2(lat, settle_look) + heading), -max_right, max_left))
        if fb * lane_steer >= 0 and abs(fb) > abs(lane_steer):
            return fb, False
    return _limit(lane_steer), False


class ForkVote:
    """갈림길 A/B 표지 투표. 표지가 min_h px 이상으로 보인 프레임만 최근 window 개 중 need 개가 같으면 확정 (잠금).
    멀리서(≈20 px)는 YOLO 가 A/B 를 번갈아 냄 (12-10 bag 141146: 실제 A 인데 55~58 초 22 px 에서 B 다수 →
    objavoid 는 B, lane 은 A 로 따로 잠가 가운데 차로로 표지판 충돌)."""

    def __init__(self, min_h=20.0, window=8, need=7, unanimous=0):
        self.min_h, self.window, self.need = min_h, window, need
        # 표지가 몇 프레임만 잡혀도 최근 window 안에 반대 표가 하나도 없이 같은 방향이 unanimous 번이면 확정. 0 = 끔
        # (12-14 bag 135218: 표지가 화면 위에 잘려 B 가 81.1~82.3 초 5 프레임만 → 7 표를 못 채워 A 로 감.
        #  12-10 bag 141146 은 A/B 가 섞여 같은 방향 연속이 3 번까지라 4 면 잘못 확정 안 함)
        self.unanimous = unanimous
        self.votes = []
        self.side = 0

    def add(self, side, h):
        """side +1 A / -1 B, h: 박스 높이 px. 이번에 확정되면 그 방향, 아니면 0."""
        if self.side or not side or h < self.min_h:
            return 0
        self.votes = (self.votes + [1 if side > 0 else -1])[-self.window:]
        for s in (1, -1):
            if self.votes.count(s) >= self.need or (
                    self.unanimous > 0 and self.votes.count(s) >= self.unanimous and -s not in self.votes):
                self.side = s
                return s
        return 0


def lane_reference(path, max_shift=0.6, x_far=3.0):
    """차선 경로 (N,2, 차량 좌표) → 차로 판단용 기준선 (xs, ys). 없거나 쓸 수 없으면 None.

    차는 지금 차선을 따라 갈 것이므로, 앞 x 에서 '내 차로 가운데'는 차 앞으로 뻗은 직선(y=0)이 아니라 경로의 y 다.
    차(x=0)에서는 0, 경로 시작까지는 선형으로 잇고, 경로 끝 너머는 마지막 기울기로 연장. |y| 는 max_shift 로 자름."""
    if path is None:
        return None
    p = np.asarray(path, np.float64).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 0] > 0.05)]
    if len(p) < 2:
        return None
    keep = [p[0]]
    for q in p[1:]:           # x 가 늘어나는 점만 (경로가 접힌 부분은 버림)
        if q[0] > keep[-1][0] + 0.01:
            keep.append(q)
    p = np.array(keep)
    if len(p) < 2 or p[0, 0] > 1.0:
        return None
    slope = (p[-1, 1] - p[-2, 1]) / max(1e-3, p[-1, 0] - p[-2, 0])
    xs = np.r_[0.0, p[:, 0]]
    ys = np.r_[0.0, p[:, 1]]
    if xs[-1] < x_far:
        xs = np.r_[xs, x_far]
        ys = np.r_[ys, ys[-1] + slope * (x_far - p[-1, 0])]
    return xs, np.clip(ys, -max_shift, max_shift)


class ObstacleMap:
    """카메라 장애물을 세계 좌표로 기억 (출발 = 처음 본 시점). 자기 위치는 거리 + 조향 적분."""

    def __init__(self, wheelbase=0.26, assoc_dist=0.2, blend=0.4, behind=0.6, forget_dist=2.5,
                 min_hits=2, box_depth=0.40, far_x=0.0):
        self.L = wheelbase
        self.assoc_dist = assoc_dist
        self.blend = blend
        self.behind = behind
        self.forget_dist = forget_dist
        self.min_hits = min_hits
        self.box_depth = box_depth
        # 이보다 먼(차량 x) 새 관측은 한 번 더 봐야 쓴다 (0 = 끔). 먼 박스는 바닥 투영 오차가 커서 한 프레임 오검출이
        # 엉뚱한 차로를 막지 않게 (12-09: 계획용으로 cam_max_range 1.5 → 2.6)
        self.far_x = far_x
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = 0.0
        self.odo = 0.0
        self.obs = []   # [앞면 중심 wx, wy, 반폭, hits, last_odo, 처음 관측한 방향, 마지막 카메라 확인 시각]

    def move(self, ds, steer):
        if ds <= 0:
            return
        dyaw = ds * math.tan(steer) / self.L
        mid = self.yaw + 0.5 * dyaw
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.yaw += dyaw
        self.odo += ds

    def _to_world(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * x - s * y, self.y + s * x + c * y

    def _to_vehicle(self, wx, wy, heading):
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = wx - self.x, wy - self.y
        return c * dx + s * dy, -s * dx + c * dy

    def add(self, footprints, now=None):
        for x, y0, y1 in np.asarray(footprints, np.float64).reshape(-1, 3):
            wx, wy = self._to_world(x, 0.5 * (y0 + y1))
            half = min(0.5 * (y1 - y0), 0.18)   # 실측 박스 가로 30 cm → 반폭 0.15 (+여유)
            best, bd = None, self.assoc_dist
            for o in self.obs:
                d = math.hypot(o[0] - wx, o[1] - wy)
                if d < bd:
                    best, bd = o, d
            if best is None:
                hits = 0 if self.far_x > 0 and x > self.far_x else 1
                self.obs.append([wx, wy, half, hits, self.odo, self.yaw, now])
            else:
                best[0] += self.blend * (wx - best[0])
                best[1] += self.blend * (wy - best[1])
                best[2] = max(best[2], half)
                best[3] += 1
                best[4] = self.odo
                if len(best) > 6:
                    best[6] = now

    def bounds(self, heading=None):
        """차량을 원점으로 heading 방향 좌표계에서 박스 전체의 xmin,xmax,ymin,ymax."""
        heading = self.yaw if heading is None else heading
        keep, out = [], []
        for o in self.obs:
            vx, vy = self._to_vehicle(o[0], o[1], heading)
            angle = 0.0   # 박스는 차선과 나란하다고 봄 (조향 적분 오차로 돌아가 내 차선을 침범하지 않게)
            c, s = math.cos(angle), math.sin(angle)
            dx, dy = self.box_depth * c, self.box_depth * s
            half_x, half_y = abs(s) * o[2], abs(c) * o[2]
            rect = (vx + min(0, dx) - half_x, vx + max(0, dx) + half_x,
                    vy + min(0, dy) - half_y, vy + max(0, dy) + half_y)
            car_x, _ = self._to_vehicle(o[0], o[1], self.yaw)
            if car_x + math.hypot(self.box_depth, o[2]) < -self.behind or self.odo - o[4] > self.forget_dist:
                continue
            keep.append(o)
            if o[3] >= self.min_hits:
                out.append(rect)
        self.obs = keep
        return np.asarray(out).reshape(-1, 4)

    def vehicle(self):
        return self.bounds()[:, [0, 2, 3]]


class Boundary:
    """차선 경계 하나의 상태 (점선 / 실선 / 불확실). 잠깐 가려지면 직전 상태를 hold 거리 동안 사용.
    실선은 solid_confirm 프레임 이상 연속으로 봤을 때만 유지한다 (한두 프레임 실선 오검출이 그 방향을 계속 막지 않게).
    예전엔 실선을 한 프레임만 놓쳐도 바로 지워서 노란선 옆에서 '불확실'이 깜빡였고, 차로 번호(1차로)를 끝내 확정하지
    못해 두 칸 변경을 못 골랐다 (12-09 bag 133146 61.2~61.8 초)."""

    def __init__(self, hold=0.8, solid_confirm=3):
        self.hold = hold
        self.solid_confirm = solid_confirm
        self.reset()

    def update(self, s, tracked, dashed):
        if self.state != UNKNOWN and s - self.seen_s > self.hold:
            self.reset()
        if tracked:
            if dashed:
                self.state, self.solid_hits = DASHED, 0
            else:
                self.solid_hits = self.solid_hits + 1 if self.state == SOLID else 1
                self.state = SOLID
            self.seen_s = s
        elif self.state == SOLID and self.solid_hits < self.solid_confirm:
            self.reset()

    def get(self, s):
        return self.state if s - self.seen_s <= self.hold else UNKNOWN

    def reset(self):
        self.state = UNKNOWN
        self.seen_s = -1e9
        self.solid_hits = 0


class ObjAvoid:
    IDLE, ACTIVE, CHANGING = 'IDLE', 'ACTIVE', 'CHANGING'

    def __init__(self, lane_width=0.50, front=0.26, check_dist=1.3, side_extra=0.35,
                 corridor_half=0.17, change_cooldown=0.6, exit_distance=0.8,
                 avoid_speed=0.5, require_dashed=True, prefer=1, active_timeout_dist=2.5,
                 require_yolo=True, fork_distance=3.0, stop_gap=0.25, side_near=0.35,
                 boundary_hold=0.8, settle_lat=0.08, settle_frames=5,
                 wheelbase=0.26, obstacle_map=None, car_rear=0.08,
                 lane_frame=True, center_confirm=0.3, center_max_bend=0.12, advance_max_bend=0.25, align_bend=0.0, align_max_gap=0.0, center_clear=1.0,
                 blocked_approach_speed=0.20, blocked_approach_gap=0.50, creep_decide_gap=None,
                 change_clearance=1.0, change_stop_gap=0.18, change_front_stop_gap=0.10,
                 lat_x_ref=0.55, lane_recovery_speed=0.20, lane_recovery_distance=0.35,
                 lane_recovery_timeout=2.5, heading_recovery_min=0.0, heading_recovery_gain=1.5, recover_min_lat=0.15,
                 heading_recovery_distance=0.6, max_left=0.349, max_right=0.447, stale_clear_sec=2.0, stale_keep_x=0.0, side_box_margin=0.5, two_lane_gap=1.0,
                 two_lane_side_gap=1.6, solid_confirm=3, entry_lane_idx=0, stuck_sec=0.0, idx_confirm_frames=0,
                 wait_lane_idx=False, fork_wait_speed=0.0, prior_fix_frames=0,
                 change_block_sec=0.0, fork_block_sec=0.0, change_review_sec=0.0,
                 recover_block_gap=None, change_stall_sec=0.0, recover_wait_sec=0.0,
                 side_occupancy_hold_sec=0.0, best_effort_margin=0.0, wall_x2_gap=0.0, wall_tol=0.3,
                 lidar_lane_fix=0.0, lidar_fix_hold=1.0, lidar_fix_frames=3, merge_trigger_gap=0.0,
                 lidar_box_range=0.0, change_target_gap=0.0, fork_finish_change=False, merge_extra=0.0,
                 lidar_veto_gap=0.0, lidar_clear_range=0.0, lidar_x=0.35,
                 lidar_escape_speed=0.0, lidar_escape_side_gap=0.0, fork_detour=False):
        self.w = lane_width
        self.front = front
        self.check_dist = check_dist
        self.merge_trigger_gap = merge_trigger_gap
        self.side_extra = side_extra
        self.corridor_half = corridor_half
        self.change_cooldown = change_cooldown
        self.exit_distance = exit_distance
        self.avoid_speed = avoid_speed
        self.require_dashed = require_dashed
        self.prefer = 1 if prefer >= 0 else -1
        self.active_timeout_dist = active_timeout_dist
        self.require_yolo = require_yolo
        self.stop_gap = stop_gap
        self.side_near = side_near
        self.settle_lat = settle_lat
        self.settle_frames = settle_frames
        self.lane_frame = lane_frame
        self.lane_ref = None         # 차로 판단 기준선 (lane_reference). None = 차 앞 직선
        self.center_confirm = center_confirm
        self.idx_confirm_frames = idx_confirm_frames
        self.idx_cand_n = 0
        self.wait_lane_idx = wait_lane_idx
        self.prior_fix_frames = prior_fix_frames   # 사전 차로 번호와 모순되는 점선이 이 틱 이어지면 2차로로 (0 = 끔)
        self.prior_fix_n = 0
        # 갈림길 방향이 정해졌는데 그쪽 차로가 막혀(옆 박스 등) 못 옮기는 동안 이 속도로 (0 = 끔).
        # 12-09 bag 234818 49.9~51.75 초: A(왼쪽) 확정 때 방금 지난 박스가 왼쪽 옆(0.20 m)에 있어 변경 거부 → 0.4 m/s 로
        # 직진하다 표지 섬 앞에서야 변경 → 섬 노란 테두리를 차선으로 잡고 B 로 감
        self.fork_wait_speed = fork_wait_speed
        self.fork_waiting = False
        self.requested = False       # 이 구간에서 차선 변경을 한 번이라도 요청함
        self.idx_observed = False    # 차로 번호를 경계 관측으로 확정한 적 있음 (사전값 entry_lane_idx 만이 아니라)
        self.center_max_bend = center_max_bend
        self.advance_max_bend = advance_max_bend
        self.align_bend = align_bend
        # 박스가 이 거리 안이면 비스듬해도 똑바로 설 때까지 기다리지 않고 바로 판단 (12-14 bag 142921: 커브 출구 0.98 m 에서
        # 처음 보고 align_creep 1.5 초 → 0.83 m 에서 두 칸 변경, 못 비킴). 0 = 끔
        self.align_max_gap = align_max_gap
        self.center_clear = center_clear
        self.blocked_approach_speed = blocked_approach_speed
        self.blocked_approach_gap = blocked_approach_gap
        # align_creep / idx_creep 로 기어가다 방향을 정하는 앞 박스 거리 (None = blocked_approach_gap).
        # 12-10 bag 132325 41.0~45.4 초: 0.86 m 에서 본 박스를 0.50 m 까지 기어가 정함 → 오른쪽 변경 조향 −0.16 으로
        # 못 비키고 박스 앞 0.18 m 에 정지 (그 뒤 사람이 박스 치움). 변경엔 박스까지 0.5 m 로는 모자람
        self.creep_decide_gap = blocked_approach_gap if creep_decide_gap is None else creep_decide_gap
        self.change_clearance = change_clearance
        self.change_stop_gap = change_stop_gap
        self.change_front_stop_gap = change_front_stop_gap
        self.lat_x_ref = lat_x_ref
        self.lane_recovery_speed = lane_recovery_speed
        self.lane_recovery_distance = lane_recovery_distance
        self.lane_recovery_timeout = lane_recovery_timeout
        # 차선을 놓쳤을 때 마지막으로 본 차선 방향과 그 뒤 꺾은 양으로 차를 차선 방향으로 되돌리며 재탐색.
        # heading_recovery_min (rad) 보다 많이 틀어졌을 때만. 0 = 끔 (예전처럼 직진 재탐색만)
        self.heading_recovery_min = heading_recovery_min
        self.heading_recovery_gain = heading_recovery_gain
        self.heading_recovery_distance = heading_recovery_distance
        self.recover_min_lat = recover_min_lat
        self.max_left = max_left
        self.max_right = max_right
        self.lane_hd = None          # 마지막으로 본 차선 경로 방향 (rad, + 왼쪽)
        self.yaw_since_hd = 0.0      # 그 뒤 차가 돈 양 (조향 × 거리 적분)
        self.lat_est = None          # 마지막 목표 경로 횡오차 + 그 뒤 이동으로 추정한 값 (+ 왼쪽)
        self.hd_prev_s = None
        self.car_rear = car_rear
        # 서 있는 동안 카메라가 박스를 못 보면 장애물 기억을 비움 (0 = 끔). 기억은 주행 거리로만 지워져서
        # 서 있으면 영영 안 지워진다 (12-09 bag 131343 64.4 초~: YOLO 는 아무것도 못 보는데 기억 속 박스 '정면 0.05' 로 23 초 정지)
        self.stale_clear_sec = stale_clear_sec
        self.stale_keep_x = stale_keep_x
        self.side_box_margin = side_box_margin   # 옆 차로 박스가 내 차로 박스보다 이만큼 이상 멀어야 그 차로로 (0 = 끔)
        self.two_lane_gap = two_lane_gap         # 두 칸 변경: 내 차로 박스가 이만큼 이상 멀 때만 (0 = 끔)
        self.two_lane_side_gap = two_lane_side_gap   # 두 칸 변경: 건너가는 옆 차로 박스는 이만큼 이상 멀어야 함
        # 앞이 막혔는데 갈 곳이 없어(no_path) 이 시간(s) 넘게 서 있으면 '모름(unknown)' 경계도 넘는다 (실선은 여전히 X).
        # 12-09 bag 180944 60.7~68.5 초: 2차로에서 0.53 m 앞 박스, 오른쪽 경계가 unknown 이라 8 초 정지 (0 = 끔)
        self.stuck_sec = stuck_sec
        # 차선 변경 중 목표 차로 앞도 막혀 이 시간(s) 넘게 서 있으면 변경을 끝내고(ACTIVE) 다시 판단. 0 = 끔
        # (12-10 bag 142834 58.3~74 초: 오른쪽 변경한 차로에 세 번째 박스 → CHANGING 이라 다시 판단을 안 해 16 초 정지)
        self.change_block_sec = change_block_sec
        # 차선 변경 중 차선을 놓쳐 재탐색할 때 정면 박스가 이 거리(앞 범퍼 기준) 안이면 멈춤. None = blocked_approach_gap
        # (12-14 bag 184302 63.5~70.5 초: 박스 0.47 m < 0.5 m 라 재탐색이 안 움직이고, 안 움직이니 차선도 못 찾아 7 초 교착)
        self.recover_block_gap = recover_block_gap
        # 변경 중 obstacle_close / 재탐색 대기로 이 시간(s) 넘게 서 있으면 변경을 포기하고 ACTIVE 로 (0 = 끔)
        self.change_stall_sec = change_stall_sec
        self.change_stall_t = None
        # 변경 직후 새 차선을 한 번도 못 봐(재탐색 대기) 이 시간(s) 넘게 서 있으면 LiDAR 로 비는 쪽을 확인하고
        # 변경 방향으로 기어가며 재탐색 (0 = 끔). 서 있으면 카메라 화면이 안 바뀌어 차선이 영영 안 잡힘
        # (12-14 bag 204850 58.6~69.9 초: 오른쪽 변경 요청 직후 차선 놓침 → 대기 3 초 → change_stalled → no_path →
        #  같은 변경 → 대기 … 11 초 정지)
        self.recover_wait_sec = recover_wait_sec
        self.recovery_wait_t = None
        self.change_review_sec = change_review_sec
        self.change_review_until = -math.inf
        self.side_occupancy_hold_sec = side_occupancy_hold_sec
        self.side_occupancy = {}
        self.change_block_t = None
        # 갈림길 방향이 정해진 뒤(fork_distance 안) 회피가 반대쪽을 고르면 이 시간(s)까지 멈춰 기다리고 그 뒤에만 허용. 0 = 끔
        # (12-10 bag 142834 74.27 초: B 확정인데 오른쪽 차로 박스 때문에 왼쪽으로 회피 → A 로 감)
        self.fork_block_sec = fork_block_sec
        self.fork_block_t = None
        self.fork_change_block_t = None   # 변경 중 fork_block 시작 시각 (서 있으면 s 가 안 늘어 fork_until 에 영영 못 감)
        self.fork_change_released = False
        # 앞이 막혔는데 갈 곳이 없어(no_path) stuck_sec 넘게 서 있으면, 옆 차로 박스가 내 앞 박스보다 이만큼(m) 넘게 멀 때
        # 그쪽으로라도 피한다 (실선·트랙 밖·바로 옆 박스는 여전히 X). 0 = 끔
        # (12-14 bag 133919 45.4~48.8 초: 앞 0.42, 오른쪽 차로 0.67 인데 '여유 부족'으로 3.4 초 정지)
        self.best_effort_margin = best_effort_margin
        # 박스 벽 두 칸 변경: 가장자리 차로에서 내 차로·옆 차로 박스가 나란히(앞뒤 차이 wall_tol m 안) 막고 그 너머 차로가 비면
        # 내 차로 박스가 wall_x2_gap m 이상 남았을 때 두 칸 변경. 0 = 끔
        # (12-14 bag 135218 49.9 초: 1차로, 1·2차로 박스 나란히 0.76 m, 3차로 빔 → 갈 곳 없다고 28 초 정지)
        self.wall_x2_gap = wall_x2_gap
        self.wall_tol = wall_tol
        # LiDAR 우선 차로 판단: 박스는 차로 위에만 있으므로 LiDAR 로 확인된 박스(가운데)가 내 차로 경계보다
        # lidar_lane_fix m 넘게 바깥에 있으면 그쪽에도 차로가 있음 → 그쪽 '실선'은 잘못 읽은 점선, 차로 번호도 고침.
        # lidar_fix_hold m 동안 유지. 0 = 끔
        # (12-14 bag 141201 35.5~38.9 초: 2차로인데 왼쪽 1/2 점선을 실선으로 읽어 1차로로 믿고 3 초 서행 확인 →
        #  그사이 차선 노드가 1차로로 옮겨 1차로 박스 0.47 m 앞까지 감)
        self.lidar_lane_fix = lidar_lane_fix
        self.lidar_fix_hold = lidar_fix_hold
        self.lidar_obs = np.zeros((0, 3))
        # LiDAR 점만으로 만든 박스 후보로도 옆 차로 점유를 본다 (범퍼에서 이 거리까지). 0 = 끔
        self.lidar_box_range = lidar_box_range
        self.lidar_raw = np.zeros((0, 3))
        # 변경 중 목표 차로 앞 박스(카메라·LiDAR)가 이보다 가까우면 변경을 멈추고 다시 판단. 0 = 끔
        self.change_target_gap = change_target_gap
        # 갈림길 구간에 들어오면 남은 회피 변경을 완료 처리하고 차선 주행으로 넘김
        self.fork_finish_change = fork_finish_change
        self.change_kind = ''
        self.merge_extra = merge_extra    # 합류 확인 뒤 이 거리(m) 더 간 다음 정렬
        self.merge_in_s = None
        self.cur_s = 0.0
        # LiDAR 박스는 이 거리(범퍼 기준) 안일 때만 그 차로를 '못 감'으로. 더 멀면 lane_blocked 로 넘겨 best_effort 가능. 0 = 항상
        self.lidar_veto_gap = lidar_veto_gap
        # 범퍼 앞 이 거리 안 기억 박스는 LiDAR 점이 없으면 지움. 0 = 끔
        self.lidar_clear_range = lidar_clear_range
        self.lidar_escape_speed = lidar_escape_speed
        # 카메라 '앞막힘'이 이 값(m) 이하 = 박스 앞면이 범퍼 옆 → 정면이 아니라 모서리. LiDAR 탈출 기어가기 허용. 0 = 끔
        # (12-14 bag 195243 57.4~65 초: 왼쪽 박스 모서리가 앞막힘 0.02 ↔ 없음 깜빡여 탈출이 한 틱씩만 → 7 초 정지)
        self.lidar_escape_side_gap = lidar_escape_side_gap
        # 갈림길 표지 쪽이 박스로 못 갈 때만 반대쪽 회피 허용 (fork_block_sec 만큼 기다린 뒤). False = 예전처럼 표지 쪽만
        # (12-14 bag 195243 67.6 초~: B(오른쪽) 표지, 오른쪽 박스 occupied, 왼쪽 비었는데 fork_direction 으로 막혀 끝까지 정지)
        self.fork_detour = fork_detour
        self.lidar_x = lidar_x
        self.scan_points = None
        self.edge_fix = {1: -math.inf, -1: -math.inf}   # side → 이 s 까지 그쪽 경계는 점선으로 봄
        self.idx_from_lidar = False
        # 같은 쪽이 lidar_fix_frames 번 연속 보일 때만 (차선 경로가 한 프레임 한 차로 튀면 모든 박스가 옆 차로로 보임:
        #  bag 133919 41.97 초 재생에서 1차로를 2차로로 잘못 고침)
        self.lidar_fix_frames = lidar_fix_frames
        self.lidar_fix_n = {1: 0, -1: 0}
        self.fork_clear_frames = 0
        self.fork_clear_frame_t = None
        self.fork_visible_boxes = set()
        self.clear_side = None
        self.clear_side_since = None
        self.no_path_t = None
        self.stopped_since = None    # 이 클래스가 정지(0) 명령을 내기 시작한 시각
        self.cam_seen_t = None       # 카메라에 fixed_obstacle 이 마지막으로 보인 시각
        self.stale_clears = 0
        self._cleared_now = False
        self.lane_bend = None        # 차선 경로가 1.2 m 안에서 옆으로 벗어난 최대 거리 (직선 확인용)
        self.lane_idx = None         # 3차선 번호 1 왼쪽 끝 / 2 가운데 / 3 오른쪽 끝. None = 모름
        self.idx_cand = None
        self.idx_cand_s = 0.0
        self.map = obstacle_map or ObstacleMap(wheelbase)
        self.left = Boundary(boundary_hold, solid_confirm)
        self.right = Boundary(boundary_hold, solid_confirm)
        # 가운데 차로 구간(center)에 들어설 때 차로 번호 사전값 (0 = 끔). 횡단보도 뒤 우커브를 나오면 1차로로 들어간다
        # (12-09 bag 131343·133146). 경계 조합이 다른 번호를 center_confirm 동안 보이면 그 값으로 바뀐다
        self.entry_lane_idx = entry_lane_idx
        self.was_allowed = False
        self.state = self.IDLE
        self.armed_until = -1e9      # YOLO fixed_obstacle 로 무장된 거리 범위
        self.last_change_s = -1e9
        self.last_seen_s = -1e9
        self.change_side = 0
        self.change_origin_idx = None
        self.change_target_idx = None
        self.change_entry_clear = False
        self.merge_frames = 0
        self.merge_confirm_frames = 3   # 합류 완료: 새 차선 경로에서 연속 이 프레임 수 확인
        self.change_replanned = False
        self.settled = 0
        self.recovery_start = None
        self.recovery_wait_t = None
        self.last_straight_path_t = float('-inf')
        self.last_change_path_t = float('-inf')
        self.changes = 0
        self.fork_distance = fork_distance
        self.fork_side = 0
        self.fork_until = -1e9
        self.fork_override = False
        self.last_s = None
        self.reason = ''             # 이번 step 판단 이유 (진단)
        self.info = {}

    @property
    def active(self):
        return self.state != self.IDLE

    # ----- 외부 이벤트 -----
    def on_yolo(self, s):
        self.armed_until = s + self.active_timeout_dist

    def on_fork(self, side, s):
        """side +1 A(왼쪽) / -1 B(오른쪽)."""
        self.fork_side = 1 if side > 0 else -1
        self.fork_until = s + self.fork_distance
        self.fork_clear_frames = 0
        self.fork_clear_frame_t = None
        self.fork_visible_boxes.clear()
        # 장애물 회피로 반대쪽 변경 중이면 표지 방향으로 바꾼다 (12-10 bag 003359: B 표지인데 6번에서 시작한
        # 왼쪽 변경이 안 끝난 채 갈림길에 들어가 A 로 감)
        self.fork_override = self.state == self.CHANGING and self.change_side != self.fork_side

    # ----- 점유 검사 -----
    def _corridor(self, side):
        yc = side * self.w
        return yc - self.corridor_half, yc + self.corridor_half

    def _bounds(self, obs):
        """기존 호출자가 넘기는 카메라 앞면 [x, ymin, ymax]에도 박스 깊이를 적용."""
        obs = np.asarray(obs)
        if not obs.size:
            return np.empty((0, 4))
        if obs.shape[1] == 3:
            x, ymin, ymax = obs.T
            return np.column_stack((x, x + self.map.box_depth, ymin, ymax))
        return obs

    def _yref(self, x):
        if self.lane_ref is None:
            return np.zeros_like(np.asarray(x, np.float64))
        return np.interp(x, *self.lane_ref)

    def _lane_rects(self, obs):
        """[xmin, xmax, ymin, ymax] (차량 좌표) → y 를 차로 기준선(박스 가운데 x)에서 잰 값으로."""
        if self.lane_ref is None or not len(obs):
            return obs
        # (12-09) 박스 앞·뒤 기준선 중 넓게 잡던 것 → 박스 가운데 기준선. 커브 출구처럼 기준선이 급하게 휘면
        # 깊이 20 cm 사이 기준선 차이(최대 0.12 m)만큼 박스가 넓어져 옆 차로 박스가 내 차로까지 걸침
        # (bag 200550 46.1 초: 차 옆 2차로 박스로 1·2차로 둘 다 막힘 → 정지, 195702 45.4 초도 같은 자리)
        yc = self._yref(0.5 * (obs[:, 0] + obs[:, 1]))
        out = obs.copy()
        out[:, 2] = obs[:, 2] - yc
        out[:, 3] = obs[:, 3] - yc
        return out

    def cam_gap(self, obs, side, x0=None, x1=None, near_min=None, lane_relative=True):
        """side 차로(0 지금, ±1 옆)에서 가장 가까운 카메라 장애물까지 앞 범퍼 기준 거리 (없으면 None).
        차로는 차선 경로를 따라 휜 띠로 본다 (lane_ref). 차가 차선에 비스듬하면 직선 띠로는 내 차로 박스가
        옆 차로로 보인다 (12-07 bag 140237: 차선 대비 17° 틀어진 채 박스가 1 cm 차이로 막힘/안 막힘 깜빡임)."""
        if not len(obs):
            return None
        obs = self._bounds(obs)
        if lane_relative:
            obs = self._lane_rects(obs)
        y0, y1 = self._corridor(side)
        x0 = self.front - 0.3 if x0 is None else x0
        x1 = self.front + self.check_dist + (self.side_extra if side else 0.0) if x1 is None else x1
        m = (obs[:, 3] >= y0) & (obs[:, 2] <= y1) & (obs[:, 1] >= x0) & (obs[:, 0] <= x1)
        if near_min is not None:
            m &= obs[:, 0] >= near_min      # 앞면이 이보다 뒤 = 이미 차 옆 → 앞 막힘 아님
        return float(obs[m, 0].min() - self.front) if m.any() else None

    def _edge(self, side, s):
        """side 쪽 경계 종류. LiDAR 박스로 차로가 있다고 확인된 쪽의 '실선'은 점선으로 본다 (_lidar_lane_fix)."""
        kind = (self.left if side > 0 else self.right).get(s)
        if kind == SOLID and s <= self.edge_fix.get(side, -math.inf):
            return DASHED
        return kind

    def can_cross(self, side, s, use_known_edge=False, relax=False):
        if abs(side) != 1:
            return False
        near = self._edge(side, s)
        opposite = self._edge(-side, s)
        if near == UNKNOWN and self.idx_from_lidar and self.lane_idx == 2:
            return True     # LiDAR 박스 배치로 2차로 확인 → 양쪽 다 차로 (경계 모름이어도 넘음, 비었는지는 _reject 가 확인)
        if near == UNKNOWN and relax and (self.lane_idx is None or 1 <= self.lane_idx - side <= 3):
            return True     # 오래 막힘: 그쪽에 차로가 있으면 경계 모름이어도 넘음 (차로 비었는지는 _reject 가 확인)
        if near == UNKNOWN and use_known_edge and self.lane_idx == 2 + side and opposite == SOLID:
            return True
        return near == DASHED or (near == UNKNOWN and not self.require_dashed)

    def _reject(self, side, s, obs, clearance=None, use_known_edge=False, relax=False, respect_solid=False):
        if respect_solid and (self.left if side > 0 else self.right).get(s) == SOLID:
            return SOLID
        if not self.can_cross(side, s, use_known_edge=use_known_edge, relax=relax):
            return self._edge(side, s)
        if self.lane_idx is not None and not 1 <= self.lane_idx - side <= 3:
            # 차로 번호상 그쪽엔 차로가 없음 (1차로 왼쪽 / 3차로 오른쪽 = 트랙 밖). 경계를 점선으로 잘못 읽어도 X
            # (12-09 bag 133146 재생: cam_max_range 2.0 에서 1차로인데 왼쪽 경계를 dashed 로 읽고 왼쪽 변경)
            return 'off_track'
        x1 = None if clearance is None else self.front + clearance
        if self.cam_gap(obs, side, x0=-self.car_rear, x1=x1) is not None:
            return 'occupied'
        lg = self.cam_gap(self.lidar_raw, side, x0=-self.car_rear, x1=x1) if len(self.lidar_raw) else None
        if lg is not None:
            # 카메라가 놓친 박스도 LiDAR 로 (12-14 bag 175846 50.1 초: 2차로 박스 못 보고 그쪽으로)
            # 먼 LiDAR 박스는 lane_blocked 로 (12-14 bag 181303 63~80 초: 0.74 m 박스로 막혀 15 초 정지)
            if self.lidar_veto_gap > 0 and lg > self.lidar_veto_gap:
                return f'lane_blocked {lg:.2f}'
            return 'lidar_occupied'
        return None

    def _observed_lane_idx(self, s):
        left, right = self._edge(1, s), self._edge(-1, s)
        if left == SOLID and right == DASHED:
            return 1
        if right == SOLID and left == DASHED:
            return 3
        if left == DASHED and right == DASHED:
            return 2
        return None

    def _update_lane_idx(self, s, prior_observation=None):
        """경계 조합이 center_confirm 거리 동안 유지될 때 차로 번호를 확정한다."""
        if self.state == self.CHANGING or s - self.last_change_s < self.change_cooldown:
            return
        # 사전값(entry_lane_idx)뿐인데 그와 모순되는 점선이 보이면 (1차로인데 왼쪽 점선 = 최소 2차로) 고친다.
        # 12-10 bag 134340 41.9 초 · bag 132325 41.0 초: 사전값 1차로, 왼쪽 경계 점선 (실제 2차로) → 왼쪽을 off_track 로 빼고
        # 경계 모르는 오른쪽으로 0.66 m 앞 박스를 가로질러 변경 → 차선 놓치고 6 초 정지 / 박스 앞 갇힘
        if (prior_observation is not None and not self.idx_observed
                and self.lane_idx in (1, 3) and self.prior_fix_frames > 0):
            left_dashed, right_dashed = prior_observation
            hit = (self.lane_idx == 1 and left_dashed) or (self.lane_idx == 3 and right_dashed)
            self.prior_fix_n = self.prior_fix_n + 1 if hit else 0
            if self.prior_fix_n >= self.prior_fix_frames:
                self.info['idx_prior_fix'] = f'{self.lane_idx}->2'
                self.lane_idx = 2
                self.prior_fix_n = 0
        idx = self._observed_lane_idx(s)
        if idx is None:
            self.idx_cand = None
            return
        if idx != self.idx_cand:
            self.idx_cand, self.idx_cand_s, self.idx_cand_n = idx, s, 0
        self.idx_cand_n += 1
        # 거리로만 확정하면 서 있는 동안(no_path) 틀린 번호가 안 고쳐짐 (12-09 bag 201411 42.1 초~: 3차로인데
        # 경계 L=dashed R=solid 를 계속 보면서도 2차로로 믿고 10 초 정지). 같은 조합이 idx_confirm_frames 동안 이어져도 확정
        if s - self.idx_cand_s >= self.center_confirm or (
                self.idx_confirm_frames > 0 and self.idx_cand_n >= self.idx_confirm_frames):
            self.lane_idx = idx
            self.idx_observed = True

    def _lidar_lane_fix(self, s):
        """LiDAR 로 확인된 박스가 내 차로 밖(옆 차로 띠)에 있으면 그쪽 경계는 점선, 차로 번호는 그쪽에 차로가 있게 고친다."""
        if self.lidar_lane_fix <= 0 or not len(self.lidar_obs) or self.state != self.ACTIVE:
            if self.state != self.ACTIVE:
                self.lidar_fix_n = {1: 0, -1: 0}
            return
        rects = self._lane_rects(self._bounds(self.lidar_obs))
        yc = 0.5 * (rects[:, 2] + rects[:, 3])
        near = rects[:, 0] - self.front < 2.0
        for side in (1, -1):
            beyond = near & (side * yc > 0.5 * self.w + self.lidar_lane_fix) & (side * yc < 1.5 * self.w)
            self.lidar_fix_n[side] = self.lidar_fix_n[side] + 1 if beyond.any() else 0
            if self.lidar_fix_n[side] < self.lidar_fix_frames:
                continue
            fixed = []
            if (self.left if side > 0 else self.right).get(s) == SOLID:
                fixed.append('edge')
            self.edge_fix[side] = s + self.lidar_fix_hold
            if self.lane_idx is not None and not 1 <= self.lane_idx - side <= 3:
                fixed.append(f'idx {self.lane_idx}->{self.lane_idx + side}')
                self.lane_idx += side          # 왼쪽(+1)에 차로가 있으면 번호 +1 (1 → 2), 오른쪽이면 −1 (3 → 2)
                self.idx_observed = True
                self.idx_from_lidar = True
            elif self.lane_idx == 2 and self.edge_fix[-side] >= s:
                self.idx_from_lidar = True     # 양쪽 다 박스 → 2차로
            if fixed:
                self.info['lidar_fix'] = f'{"L" if side > 0 else "R"} ' + ' '.join(fixed)

    # ----- 경로 선택 -----
    def lane_obstacles(self, obs):
        """카메라 장애물(지도)이 어느 차로 위에 있는지: {side: 앞 범퍼 → 그 차로 가장 가까운 장애물 거리 (없으면 None)}.
        side 0 = 지금 차로, +1/+2 = 왼쪽 한·두 차로, -1/-2 = 오른쪽. 차로 띠는 차선 경로를 따라 휨 (cam_gap).
        한 장애물이 두 차로 띠에 걸치면 두 차로 모두에 셈."""
        return {side: self.cam_gap(obs, side, x1=self.front + 3.0) for side in (2, 1, 0, -1, -2)}

    def _lane_name(self, side):
        """side → 3차선 번호 (1 왼쪽 끝 ~ 3 오른쪽 끝). 번호를 모르면 상대 위치 문자열."""
        if self.lane_idx is not None:
            n = self.lane_idx - side
            return n if 1 <= n <= 3 else None
        return f'{side:+d}' if side else '0'

    def choose(self, s, obs, blocked_gap, center=False, relax=False, fork_direction=0, now=None):
        """인접 차로의 진입 공간을 확인하고, 먼 장애물은 방향의 우선순위에만 쓴다.
        옆 차로 박스가 내 차로 박스보다 side_box_margin 이상 멀지 않으면 그 차로는 뺀다 (12-09 bag 133146 61.79 초:
        2차로 박스 1.00 m < 내 차로 1.20 m 인데 2차로로 꺾어 충돌). 가장자리 차로에서 옆 차로가 박스로 막혔으면 두 칸."""
        lanes = self.lane_obstacles(obs)
        if center and now is not None and self.side_occupancy_hold_sec > 0 and self.lane_idx is not None:
            for side in (-1, 1):
                key = (self.lane_idx, side)
                if lanes[side] is not None:
                    self.side_occupancy[key] = (now, s, lanes[side])
                elif key in self.side_occupancy:
                    seen_t, seen_s, gap = self.side_occupancy[key]
                    gap -= s - seen_s
                    if now - seen_t < self.side_occupancy_hold_sec and gap >= -self.car_rear:
                        lanes[side] = gap
        self.info['lane_obs'] = {self._lane_name(sd): g for sd, g in lanes.items() if self._lane_name(sd) is not None}
        rejected = self.info['rejected'] = {}
        if blocked_gap is None:
            return 0
        rejected[0] = f'blocked {blocked_gap:.2f}'
        candidates = {}
        minimum_clearance = self.side_near + self.stop_gap
        clearance = max(self.change_clearance, minimum_clearance)
        if center and self.side_box_margin > 0:
            # 눈앞의 박스를 먼저 피할 공간이 있으면 다음 박스는 진입한 뒤 다시 판단한다.
            clearance = max(minimum_clearance, min(clearance, blocked_gap + self.side_box_margin))
        review_middle = center and self.change_review_sec > 0 and self.lane_idx == 2
        margin = self.side_box_margin if not center or (review_middle and blocked_gap > self.creep_decide_gap) else 0.0
        for side in ((fork_direction, -fork_direction) if fork_direction else (1, -1)):
            if fork_direction and side != fork_direction:
                if not self.fork_detour or fork_direction in candidates:
                    rejected[side] = 'fork_direction'
                    continue
                self.info['fork_detour'] = rejected.get(fork_direction)
            reason = self._reject(side, s, obs, clearance, use_known_edge=True, relax=relax, respect_solid=center)
            required_gap = max(clearance, blocked_gap + margin) if self.side_box_margin > 0 else clearance
            # Only relax the right-edge restriction with a measured next box
            # beyond the merge distance and the existing stopping margin.
            right_edge_occupied = review_middle and side == -1 and lanes[side] is not None
            if right_edge_occupied and not reason and len(self.lidar_obs):
                lidar_gap = self.cam_gap(self.lidar_obs, side, x0=-self.car_rear, x1=self.front + 3.0)
                next_box_gap = max(required_gap, blocked_gap + self.stop_gap)
                if lidar_gap is not None and min(lidar_gap, lanes[side]) >= next_box_gap:
                    right_edge_occupied = False
                    self.info['lidar_merge_gap'] = round(lidar_gap, 2)
            if not reason and lanes[side] is not None and (right_edge_occupied or lanes[side] < required_gap):
                reason = f'lane_blocked {lanes[side]:.2f}'
            # 박스 벽: 옆 차로 박스가 내 박스와 나란히(앞뒤 wall_tol 안) → 그 차로로 한 칸 가봐야 또 막힘 (두 칸은 _wall_side)
            # (12-14 bag 133919 41.9 초 재생: 1.15 m 나란히인데 1.0 m 여유만 보고 옆 차로로)
            if (not reason and self.wall_x2_gap > 0 and lanes[side] is not None
                    and abs(lanes[side] - blocked_gap) <= self.wall_tol):
                reason = f'lane_blocked {lanes[side]:.2f}'
            if reason:
                rejected[side] = reason
                continue
            candidates[side] = float('inf') if lanes[side] is None else lanes[side]
        if not candidates:
            return self._two_lane_side(s, obs, lanes, blocked_gap, rejected)
        if self.lane_idx in (1, 3) and self.lane_idx - 2 in candidates:
            return self.lane_idx - 2
        prefer = self.fork_side if not center and s < self.fork_until else 0
        prefer = prefer or self.prefer
        return max(candidates, key=lambda side: (candidates[side], side == prefer), default=None)

    def _edge_lane_toward(self, s, side):
        """지금 차로가 side 반대쪽 가장자리 차로인지 (side 쪽으로 두 차로가 있음)."""
        if self.lane_idx is not None:
            return 1 <= self.lane_idx - 2 * side <= 3
        far = (self.right if side > 0 else self.left).get(s)   # side 반대쪽 경계
        return far == SOLID

    def _two_lane_side(self, s, obs, lanes, blocked_gap, rejected):
        """가장자리 차로에서 내 차로·옆 차로가 모두 박스로 막혔으면 같은 방향 두 칸 (2·3차로 → 3·1차로).
        옆 차로를 비스듬히 건너가므로 옆 차로 박스는 two_lane_side_gap 이상 멀어야 하고 (반경 0.72 m 로 1.0 m 앞 옆 차로
        박스는 못 비킴: bag 133146), 두 칸 차로는 비어 있어야 함. 안 되면 None → 정지."""
        wall = self._wall_side(s, lanes, blocked_gap, rejected)
        if wall:
            return wall
        if self.two_lane_gap <= 0:
            return None
        for side in (-1, 1):
            if not str(rejected.get(side, '')).startswith('lane_blocked'):
                continue        # 실선·여유 부족 등으로 빠진 쪽은 두 칸도 X (점선 쪽이 박스로만 막혔을 때만)
            if not self._edge_lane_toward(s, side):
                rejected[2 * side] = 'not_edge'
                continue
            if blocked_gap < self.two_lane_gap or lanes[side] < self.two_lane_side_gap:
                rejected[2 * side] = f'x2_near {min(blocked_gap, lanes[side]):.2f}'
                continue
            far = lanes.get(2 * side)
            if far is not None and far < blocked_gap + self.side_box_margin:
                rejected[2 * side] = f'lane_blocked {far:.2f}'
                continue
            return 2 * side
        return None

    def _wall_side(self, s, lanes, blocked_gap, rejected):
        """박스 벽(내 차로·옆 차로 박스가 나란히)이면 비어 있는 두 칸 너머 쪽 (±2), 아니면 0."""
        if self.wall_x2_gap <= 0 or blocked_gap is None:
            return 0
        prefer = self.prefer if self.prefer in (-1, 1) else -1
        for side in sorted((-1, 1), key=lambda sd: sd != prefer):
            reason = str(rejected.get(side, ''))
            if not (reason == 'occupied' or reason.startswith('lane_blocked')):
                continue        # 실선·트랙 밖·갈림길 반대쪽은 X
            if lanes.get(side) is None or abs(lanes[side] - blocked_gap) > self.wall_tol:
                continue        # 옆 차로 박스가 나란히가 아님 (그냥 옆에 있는 박스)
            # 차로 번호(사전값일 수 있음)만 믿지 않고 반대쪽 경계가 실선으로 보일 때만 (가장자리 차로 확인).
            # 12-14 bag 141201 35.5 초: 실제 2차로인데 사전값 1차로 → 두 칸이면 트랙 밖
            if not self._edge_lane_toward(s, side) or (self.right if side > 0 else self.left).get(s) != SOLID:
                rejected[2 * side] = 'not_edge'
                continue
            far = lanes.get(2 * side)
            if far is not None and far < blocked_gap + self.side_box_margin:
                rejected[2 * side] = f'lane_blocked {far:.2f}'
                continue
            if blocked_gap < self.wall_x2_gap:
                rejected[2 * side] = f'wall_near {blocked_gap:.2f}'
                continue
            self.info['wall'] = round(blocked_gap, 2)
            return 2 * side
        return 0

    def _straight(self):
        return self.lane_bend is not None and self.lane_bend < self.center_max_bend

    def _can_advance_past_side_box(self, s, obs, blocked_gap):
        """옆 차로의 가까운 박스를 지나갈 공간이 있으면 현재 차로에서만 조금 더 전진한다."""
        gap = max(self.blocked_approach_gap, self.stop_gap)
        short_gap = max(gap - 0.20, self.stop_gap + 0.05)   # (12-14 bag 181303 52~59 초: 0.40 m 에서 7 초 정지)
        if short_gap < gap and self._lidar_front_clear(short_gap):
            gap = short_gap
        if self.blocked_approach_speed <= 0 or self.lane_ref is None or blocked_gap <= gap:
            return False
        reach = self.front + gap
        # 차선 따라 0.2 m/s 로 기는 것뿐이라 차로 옮기기(center_max_bend)보다 넉넉히.
        # (12-09 bag 192100 40.1 초~: 커브 출구 y(0.76)=-0.15 > 0.12 로 막혀 옆 박스 옆에서 영영 정지)
        if abs(self._yref(reach)) >= self.advance_max_bend:
            return False
        for side in (-1, 1):
            if not self.can_cross(side, s, use_known_edge=True):
                continue
            # 옆 차로 박스가 내 차로 박스보다 가까우면 (지나가야 옆으로 갈 수 있음) 내 차로에서 전진.
            # 예전엔 side_near(0.35 m) 안의 박스만 → cam_max_range 2.0 으로 일찍 멈추면 옆 박스 0.88 m 라 영영 정지
            # (12-09 bag 183059 40.8 초~: 1차로 1.13 m, 2차로 0.88 m 에서 11 초 정지)
            reach_side = self.front + max(self.side_near, blocked_gap)
            if self.cam_gap(obs, side, x0=-self.car_rear, x1=reach_side) is not None:
                return True
        return False

    def _lidar_front_clear(self, reach=None):
        if self.scan_points is None or not len(self.scan_points):
            return False
        x, y = self.scan_points.T
        reach = self.blocked_approach_gap if reach is None else reach
        ahead = (x >= self.front - 0.05) & (x <= self.front + reach)
        # Cover both straight travel and a short steering correction.
        return not np.any(ahead & (np.abs(y) <= self.corridor_half + 0.12))

    def _lidar_body_clear(self, reach):
        """차 폭 직진 통로(앞 범퍼 ~ reach) 에 LiDAR 점이 없으면 True. 스캔이 없으면 True (카메라 판단만)."""
        if self.scan_points is None or not len(self.scan_points):
            return True
        x, y = self.scan_points.T
        return not np.any((x >= self.front - 0.05) & (x <= self.front + reach) & (np.abs(y) <= self.corridor_half))

    def _lidar_escape_steer(self, obs, lane_steer):
        """정면 박스가 한쪽으로 치우쳐 있으면 그 반대쪽으로 점점 더 꺾은 조향 중 LiDAR 로 짧게(0.18 m) 비는 첫 조향.
        LiDAR 가 없거나, 박스가 가운데거나, 다 막히면 None."""
        if self.lidar_escape_speed <= 0 or self.lane_ref is None or self.scan_points is None \
                or len(self.scan_points) < 20:
            return None
        near = [b for b in self._bounds(obs) if b[0] < self.front + self.stop_gap + 0.10 and b[1] > -self.car_rear
                and b[2] < self.corridor_half + 0.10 and b[3] > -self.corridor_half - 0.10]
        if not near:
            return None
        cy = 0.5 * (min(b[2] for b in near) + max(b[3] for b in near))
        if abs(cy) < 0.05:
            return None
        away = -1.0 if cy > 0 else 1.0          # 박스가 왼쪽이면 오른쪽(-)으로
        lim = self.max_right if away < 0 else self.max_left
        # 박스 반대쪽으로 최소 0.15 rad (차선 조향이 이미 더 꺾으면 그대로) → 0.25 → 최대
        first = away * max(0.15, min(lim, lane_steer * away))
        for steer in (first, away * 0.25, away * lim):
            if sweep_clear(steer, self.scan_points, self.map.L, self.front, self.car_rear,
                           self.corridor_half + 0.02, horizon=0.18):
                return float(steer)
        return None

    def _short_path_clear(self, steer, cam_obs):
        if self.scan_points is None or not len(self.scan_points):
            return False
        points = self.scan_points
        for x, x_end, ymin, ymax in self._bounds(cam_obs):
            px, py = np.meshgrid(np.linspace(x, x_end, 9), np.linspace(ymin, ymax, 9))
            points = np.vstack((points, np.column_stack((px.ravel(), py.ravel()))))
        return sweep_clear(steer, points, self.map.L, self.front, self.car_rear,
                           self.corridor_half + 0.02, horizon=0.18)

    def _center_change(self, s, obs, center):
        if not center or self.lane_idx not in (1, 3) or not self._straight():
            return 0
        if s - self.last_change_s <= self.change_cooldown:
            return 0
        side = self.lane_idx - 2
        if self._reject(side, s, obs, self.check_dist + self.center_clear, respect_solid=True):
            return 0
        return self._request(s, side, 'center')

    def _best_effort_side(self, blocked_gap, fork_direction=0):
        """choose() 가 '옆 차로 박스까지 여유 부족(lane_blocked)'으로만 뺀 쪽 중, 박스가 내 앞 박스보다 best_effort_margin 넘게
        먼 쪽 (가장 먼 쪽). 실선·트랙 밖·바로 옆 박스(occupied)로 뺀 쪽은 안 고른다. 없으면 None."""
        if self.best_effort_margin <= 0 or blocked_gap is None:
            return None
        best = None
        for side, reason in self.info.get('rejected', {}).items():
            if side == 0 or not str(reason).startswith('lane_blocked'):
                continue
            if fork_direction and side != fork_direction:
                continue
            gap = float(str(reason).split()[1])
            if gap > blocked_gap + self.best_effort_margin and (best is None or gap > best[1]):
                best = (side, gap)
        if best is None:
            return None
        self.info['best_effort'] = round(best[1], 2)
        return best[0]

    def _request(self, s, side, reason):
        origin = self._observed_lane_idx(s) or self.lane_idx
        target = origin - side if origin is not None else None
        self.change_origin_idx = origin
        self.change_target_idx = target if target in (1, 2, 3) else None
        self.change_entry_clear = False
        self.merge_frames = 0
        self.merge_in_s = None
        self.state = self.CHANGING
        self.reason = reason
        self.change_kind = reason
        self.change_side = side
        self.change_replanned = False
        self.idx_cand = None
        self.last_change_s = s
        self.settled = 0
        self.recovery_start = None
        self.recovery_wait_t = None
        self.last_straight_path_t = float('-inf')
        self.last_change_path_t = float('-inf')
        self.lane_hd = None
        self.lat_est = None
        self.changes += 1
        self.requested = True
        self.change_block_t = None
        self.fork_change_block_t = None
        self.fork_change_released = False
        self.left.reset()
        self.right.reset()
        return side

    def _inside_target_lane(self, s, lat, heading):
        """새 경계 조합과 차체 폭으로, 중심 정렬 전에 합류가 끝났는지 확인한다."""
        if self.change_target_idx is None or self._observed_lane_idx(s) != self.change_target_idx:
            return False
        if lat is None or heading is None or abs(heading) >= 0.28:
            return False
        rear_offset = lat - self.lat_x_ref * math.tan(heading)
        # 뒤 차축과 전방 기준점이 모두 차체 폭을 남겨 두고 차로 안에 있어야 한다.
        return max(abs(lat), abs(rear_offset)) < self.w / 2 - self.corridor_half

    def _advance_merge_phase(self, lat, heading):
        if not self.change_side or abs(heading) >= math.pi / 4:
            self.merge_frames = 0
            return
        side = math.copysign(1.0, self.change_side)
        slope = math.tan(heading)
        rear_offset = lat - (self.lat_x_ref + self.car_rear) * slope
        inside = self.w / 2 - self.corridor_half - 0.03
        if rear_offset * side <= inside:
            self.merge_frames += 1
            if self.merge_frames >= self.merge_confirm_frames:
                # 들어온 뒤 merge_extra 만큼 더 가서 정렬 시작 (12-14 bag 181303: 너무 일찍 꺾어 정렬)
                s = getattr(self, 'cur_s', 0.0)
                if self.merge_in_s is None:
                    self.merge_in_s = s
                if s - self.merge_in_s >= self.merge_extra:
                    self.change_entry_clear = True
        else:
            self.merge_frames = 0
            self.merge_in_s = None

    def _track_heading(self, s, lat, heading, steer):
        """차선 방향 기억: 보이면 갱신, 안 보이면 그 뒤 돈 양을 조향·거리로 적분."""
        ds = 0.0 if self.hd_prev_s is None else s - self.hd_prev_s
        self.hd_prev_s = s
        if lat is not None and heading is not None:
            self.lane_hd, self.yaw_since_hd = heading, 0.0
            self.recovery_start = None
            self.recovery_wait_t = None
            self.lat_est = lat
        elif self.lane_hd is not None:
            self.yaw_since_hd += ds * math.tan(steer) / self.map.L
            if self.lat_est is not None:   # 목표 경로 횡오차 추정: 차가 차로 대비 오른쪽으로 틀어져 가면 + 쪽으로
                self.lat_est += ds * math.sin(self.lane_hd - self.yaw_since_hd)

    def _heading_error(self):
        """차선 방향 − 차 방향 (rad, + = 차선이 왼쪽). 모르면 None."""
        return None if self.lane_hd is None else self.lane_hd - self.yaw_since_hd

    def _recover_lane(self, s, now, obs, v_lane):
        """차선이 잠깐 끊겼을 때 짧게 이동하며 다시 찾는다. 확인된 직진 방향이면 직진,
        차가 차선에 비스듬하면(heading_recovery_min 이상) 차선 방향으로 되돌리며 (12-10 bag 001327)."""
        if min(self.lane_recovery_speed, self.lane_recovery_distance, self.lane_recovery_timeout) <= 0:
            return 0.0
        gap = self.blocked_approach_gap if self.recover_block_gap is None else self.recover_block_gap
        if self.cam_gap(obs, 0, x0=self.front - 0.05, x1=self.front + gap, lane_relative=False) is not None:
            self.reason = 'obstacle_close'
            return 0.0
        err = self._heading_error()
        turn = self.heading_recovery_min > 0 and err is not None and abs(err) >= self.heading_recovery_min
        side_steer = None
        if self.recovery_start is None:
            if not turn and now - self.last_straight_path_t > 0.5:
                if self.recovery_wait_t is None:
                    self.recovery_wait_t = now
                side_steer = self._recover_side_steer() if (
                    self.recover_wait_sec > 0 and now - self.recovery_wait_t >= self.recover_wait_sec) else None
                if side_steer is None:
                    self.reason = 'lane_recovery_wait'
                    return 0.0
            self.recovery_wait_t = None
            self.recovery_start = (s, now, turn) if side_steer is None else (s, now, False, side_steer)
        start_s, start_t, turned = self.recovery_start[:3]
        if side_steer is None and len(self.recovery_start) > 3:
            side_steer = self.recovery_start[3]
            if self.scan_points is not None and len(self.scan_points) and not sweep_clear(
                    side_steer, self.scan_points, self.map.L, self.front, self.car_rear, self.corridor_half, 0.15):
                self.reason = 'obstacle_close'   # 기어가는 중 LiDAR 로 막히면 멈춤 (대기 → change_stalled 로 재판단)
                return 0.0
        if turn and not turned:
            self.recovery_start = (start_s, start_t, True) + tuple(self.recovery_start[3:])
        # 한 번 방향 되돌리기로 시작했으면 오차가 줄어도 거리 제한을 줄이지 않음 (되돌린 직후 0.35 m 에 걸려 정지하던 것)
        limit = max(self.lane_recovery_distance, self.heading_recovery_distance if (turn or turned) else 0.0)
        if s - start_s >= limit or now - start_t >= self.lane_recovery_timeout:
            self.reason = 'lane_recovery_limit'
            return 0.0
        self.reason = 'lane_recovery'
        steer = 0.0
        if err is not None and self.heading_recovery_min > 0:
            steer = max(-self.max_right, min(self.max_left, self.heading_recovery_gain * err))
            if abs(err) < 0.5 * self.heading_recovery_min:
                steer = 0.0
            # 차선 변경 중엔 변경 반대쪽으로 되돌리지 않는다 (12-14 bag 142921: 42.9 초 회피 우변경 중 좌 최대 → 박스 0.08 m 정지,
            # 87.6 초 갈림길 A 좌변경 중 우 최대 0.3 초 → 표지판 쪽으로 직진). 반대쪽이면 직진으로 재탐색
            # 회피 변경은 목표 차로까지 (추정) recover_min_lat 넘게 남았을 때만 막고, 갈림길 변경은 항상 막음
            # (갈림 차로는 휘어 있어 예전 차로 방향으로 되돌리면 섬·표지판 쪽)
            if self.state == self.CHANGING and self.change_side and steer * self.change_side < 0:
                fork = self.change_side == self.fork_side and s < self.fork_until
                remaining = None if self.lat_est is None else self.lat_est * self.change_side
                if fork or remaining is None or remaining > self.recover_min_lat:
                    steer = 0.0
                    self.info['recover_hold'] = True
        if side_steer is not None and not (turn or turned):
            steer = side_steer
            self.info['recover_side'] = True
        self.info.update(lane_recovery=True, creep=True, recover_steer=steer, heading_err=err)
        return min(v_lane, self.avoid_speed, self.lane_recovery_speed) if v_lane > 0 else \
            min(self.avoid_speed, self.lane_recovery_speed)

    def _recover_side_steer(self):
        """재탐색 대기가 길어질 때 쓸 조향: 변경 방향 최대 → 절반 → 직진 중 LiDAR 로 짧게(0.15 m) 비는 첫 조향.
        변경 중이 아니거나 스캔이 없거나 다 막히면 None (계속 대기)."""
        if self.state != self.CHANGING or not self.change_side or self.scan_points is None \
                or not len(self.scan_points):
            return None
        full = self.max_left if self.change_side > 0 else -self.max_right
        for steer in (full, 0.5 * full, 0.0):
            if sweep_clear(steer, self.scan_points, self.map.L, self.front, self.car_rear,
                           self.corridor_half, 0.15):
                return steer
        return None

    def _replan_toward_center(self, s, obs, blocked_gap, lat):
        """바깥 차로 진입 중 앞이 막히면 확인된 점선 너머 가운데 차로를 다시 본다."""
        if (self.change_replanned or blocked_gap is None
                or blocked_gap > max(self.blocked_approach_gap, self.change_clearance)
                or self.lane_ref is None or lat is None or abs(lat) >= self.w * 0.4):
            return 0
        outer = self.left if self.change_side > 0 else self.right
        inner = self.right if self.change_side > 0 else self.left
        if outer.get(s) != SOLID or inner.get(s) != DASHED:
            return 0
        side = -self.change_side
        clearance = max(self.side_near + self.stop_gap, blocked_gap)
        reject = self._reject(side, s, obs, clearance)
        if reject:
            self.info['rejected'] = {side: reject}
            return 0
        self.lane_idx = 2 + side
        change = self._request(s, side, 'replan right' if side < 0 else 'replan left')
        self.change_replanned = True
        return change

    def _fork_change(self, s, obs):
        side = self.fork_side if s < self.fork_until else 0
        if not side or s - self.last_change_s <= self.change_cooldown:
            return 0
        reject = self._reject(side, s, obs)
        if reject:
            # 옆 박스 때문일 때만 기다림. 실선·차로 밖(이미 바깥 차로)이면 기다릴 이유 없음
            if reject == 'occupied' or str(reject).startswith('lane_blocked'):
                self.fork_waiting = True
                self.info['fork_wait'] = reject
            return 0
        return self._request(s, side, 'fork')

    def _clear_visible_fork_boxes(self, now, frame, visible):
        """B 쪽 진입 띠가 연속 검출 프레임에서 비어 있으면 그 안의 오래된 박스만 지운다."""
        if frame is None or visible is None or self.lane_ref is None:
            self.fork_clear_frames = 0
            return False
        frame_t, footprints = frame
        if frame_t == self.fork_clear_frame_t:
            return False
        if self.fork_clear_frame_t is not None and frame_t - self.fork_clear_frame_t > 0.20:
            self.fork_clear_frames = 0
        self.fork_clear_frame_t = frame_t
        near, far = self.front + 0.20, self.front + self.change_clearance
        if near >= far:
            return False
        y0, y1 = self._corridor(-1)
        if self.cam_gap(footprints, -1, x0=near, x1=far) is not None:
            self.fork_clear_frames = 0
            return False

        def verified_stale(o):
            if o[6] is None or now - o[6] < 0.45:
                return False
            x, y = self.map._to_vehicle(o[0], o[1], self.map.yaw)
            if not (near <= x and x + self.map.box_depth <= far
                    and y0 - o[2] <= y - self._yref(x) <= y1 + o[2]):
                return False
            # 기억된 박스 자리와 같은 거리의 진입 띠를 모두 확인한다.
            xs = np.linspace(x, x + self.map.box_depth, 3)
            ref = self._yref(xs)
            return visible(np.column_stack([np.tile(xs, 2),
                                            np.r_[np.minimum(ref + y0, y - o[2]),
                                                  np.maximum(ref + y1, y + o[2])]]))

        visible_boxes = {id(o) for o in self.map.obs if verified_stale(o)}
        if self.fork_clear_frames:
            common = self.fork_visible_boxes & visible_boxes
            if common:
                visible_boxes = common
            else:
                self.fork_clear_frames = 0
        self.fork_visible_boxes = visible_boxes
        self.fork_clear_frames = self.fork_clear_frames + 1 if visible_boxes else 0
        if self.fork_clear_frames < 3:
            return False
        self.map.obs = [o for o in self.map.obs if id(o) not in visible_boxes]
        self.fork_clear_frames = 0
        return True

    # ----- 메인 -----
    def step(self, s, left, right, v_lane, allowed=True, course_known=False, cam_obs=None,
             lat=None, lane_ok=True, steer=0.0, cone_active=False, left_tracked=True,
             right_tracked=True, lane_path=None, center=False, heading=None,
             camera_fresh=True, target_new=True, allow_lane_recovery=False, now=None,
             change_confirm_sec=0.0, fork_zone=False, fork_frame=None, fork_visible=None, lidar_obs=None,
             scan_points=None, lane_steer=0.0, merge_yaw=0.0, fresh_box_footprints=None):
        """lidar_obs: 이번 프레임 카메라 박스 중 LiDAR 로 거리까지 맞춘 것 (M,3), 차로 판단·빠른 결정에 우선 사용."""
        if now is None:
            now = time.monotonic()
        self.cur_s = s
        self.lidar_obs = np.zeros((0, 3)) if lidar_obs is None else np.asarray(lidar_obs, np.float64).reshape(-1, 3)
        self.scan_points = scan_points
        # x_min: 차 옆 점은 빼고 범퍼 앞만 (12-14 bag 181843 54~64 초: 차 오른쪽 (0.1, -0.4) 에 늘 찍히는 차체 부품을
        #  박스로 봐서 오른쪽 차로 lidar_occupied → 10 초 정지)
        self.lidar_raw = (lidar_boxes(scan_points, x_min=self.front - 0.02, x_max=self.front + self.lidar_box_range)
                          if self.lidar_box_range > 0 and scan_points is not None else np.zeros((0, 3)))
        self.sweep_boxes = cam_obs if fresh_box_footprints is None else fresh_box_footprints
        if camera_fresh and cam_obs is not None and len(cam_obs):
            self.cam_seen_t = now
        self._clear_stale_memory(now, camera_fresh, cam_obs, lane_ok, lat)
        self._lidar_clear_memory()
        v, change = self._step(s, left, right, v_lane, allowed, course_known, cam_obs, lat, lane_ok, steer,
                               cone_active, left_tracked, right_tracked, lane_path, center, heading,
                               camera_fresh, target_new, allow_lane_recovery, now,
                               change_confirm_sec, fork_zone, fork_frame, fork_visible, lane_steer, merge_yaw)
        if not self.info.get('confirming_change'):
            self.clear_side = self.clear_side_since = None
        self._track_change_stall(s, v, change, now)
        if v is not None and v <= 0.0:
            if self.stopped_since is None:
                self.stopped_since = now
        else:
            self.stopped_since = None
        if self._cleared_now:
            self.info['stale_clear'] = True
        return v, change

    _STALL_REASONS = ('obstacle_close', 'lane_recovery_wait', 'lane_recovery_limit')

    def _track_change_stall(self, s, v, change, now):
        """변경 중 정면 박스·재탐색 한계로 change_stall_sec 넘게 서 있으면 변경을 포기하고 ACTIVE 로 돌려
        차로를 다시 판단하게 한다 (12-14 bag 184302 63.5~70.5 초 교착)."""
        if (self.change_stall_sec <= 0 or self.state != self.CHANGING or change or v is None or v > 0.0
                or self.reason not in self._STALL_REASONS):
            self.change_stall_t = None
            return
        if self.change_stall_t is None:
            self.change_stall_t = now
            return
        if now - self.change_stall_t < self.change_stall_sec:
            return
        self.change_stall_t = None
        self.change_block_t = None
        self.state = self.ACTIVE
        self.lane_idx = self._observed_lane_idx(s) or self.change_origin_idx or self.lane_idx
        self.info['lane_idx'] = self.lane_idx
        self.reason = 'change_stalled'
        self.info['change_stalled'] = True

    def _clear_stale_memory(self, now, camera_fresh, cam_obs, lane_ok, lat):
        """정지한 채 stale_clear_sec 동안 카메라가 박스를 하나도 못 봤으면 기억을 지운다.
        차선이 보일 때만 (박스가 화면을 가려 차선이 끊긴 경우는 진짜 박스가 코앞일 수 있음: bag 131343 49.5~53 초,
        박스가 화면을 덮었는데 YOLO 가 못 잡음). 진짜 박스면 다음 프레임에 다시 보여 바로 기억된다."""
        self._cleared_now = False
        if self.stale_clear_sec <= 0 or self.stopped_since is None or not self.map.obs:
            return
        if not camera_fresh or cam_obs is None or not lane_ok or lat is None:
            return
        if len(cam_obs):
            self._clear_unconfirmed(now)
            return
        since_seen = now - (self.cam_seen_t if self.cam_seen_t is not None else self.stopped_since)
        if now - self.stopped_since < self.stale_clear_sec or since_seen < self.stale_clear_sec:
            return
        kept = [o for o in self.map.obs if self._keep_close_front(o)]
        self.stopped_since = now     # 다시 서면 처음부터 다시 셈
        if len(kept) == len(self.map.obs):
            return
        self.map.obs = kept
        self.stale_clears += 1
        self._cleared_now = True

    def _lidar_clear_memory(self):
        """LiDAR 가 확실히 봐야 할 자리(앞 lidar_clear_range 안, 가려지지 않음)에 점이 하나도 없는 기억 박스는 지운다.
        (12-14 bag 181843 65~71 초·72.5~75 초: 앞이 비었는데 기억 박스 0.53 m / 0.30 m 로 1·2차로 막힘 → 정지)"""
        pts = self.scan_points
        if self.lidar_clear_range <= 0 or pts is None or len(pts) < 20 or not self.map.obs:
            return
        pts = np.asarray(pts, np.float64)
        ang, rng = np.arctan2(pts[:, 1], pts[:, 0] - self.lidar_x), np.hypot(pts[:, 0] - self.lidar_x, pts[:, 1])
        kept, dropped = [], 0
        for o in self.map.obs:
            vx, vy = self.map._to_vehicle(o[0], o[1], self.map.yaw)
            half = o[2]
            x0, x1 = vx, vx + self.map.box_depth
            y0, y1 = vy - half, vy + half
            if not (self.front + 0.05 < x0 < self.front + self.lidar_clear_range) or abs(vy) > 0.9:
                kept.append(o)
                continue
            m = 0.08
            inside = ((pts[:, 0] > x0 - m) & (pts[:, 0] < x1 + m) & (pts[:, 1] > y0 - m) & (pts[:, 1] < y1 + m))
            if inside.any():
                kept.append(o)
                continue
            # 다른 물체에 가려졌으면(같은 방향에 더 가까운 점) 모른다 → 유지
            a0 = math.atan2(y0, x0 - self.lidar_x)
            a1 = math.atan2(y1, x0 - self.lidar_x)
            near = math.hypot(x0 - self.lidar_x, vy) - 0.05
            shadow = (ang > min(a0, a1)) & (ang < max(a0, a1)) & (rng < near)
            if shadow.any():
                kept.append(o)
                continue
            dropped += 1
        if dropped:
            self.map.obs = kept
            self.info['lidar_cleared'] = dropped

    def _clear_unconfirmed(self, now):
        """다른 박스는 보이지만, 정지한 채 stale_clear_sec 동안 카메라로 다시 확인되지 않은 기억 박스만 지운다.
        12-10 bag 003359 51~74 초: 정면에 붙었던 박스 기억이 차가 비킨 뒤에도 앞(x 0.3~0.5)에 남았는데, 옆 박스 2~3 개가
        계속 보여 '카메라 물체 0' 조건이 안 돼 20 초 넘게 섰다 갔다 함."""
        if now - self.stopped_since < self.stale_clear_sec:
            return
        old = [o for o in self.map.obs
               if len(o) > 6 and o[6] is not None and now - o[6] >= self.stale_clear_sec and not self._keep_close_front(o)]
        if not old:
            return
        self.map.obs = [o for o in self.map.obs if not any(o is q for q in old)]
        self.stopped_since = now
        self.stale_clears += 1
        self._cleared_now = True

    def _keep_close_front(self, o):
        """코앞(앞면 x < stale_keep_x) 정면 박스는 기억 삭제에서 뺀다: 너무 가까우면 위가 잘려 YOLO 가 못 잡음
        (12-09 bag 202825 73.4~75.8 초: 0.5 m 앞 박스가 화면 절반을 가리는데 검출 0 → 기억 삭제 → 0.74 m/s 출발)."""
        if self.stale_keep_x <= 0:
            return False
        vx, vy = self.map._to_vehicle(o[0], o[1], self.map.yaw)
        # 범퍼에 붙은(앞면 < front + 0.1) 기억은 지움: bag 131343 64.4 초 '정면 0.05' 유령 박스로 23 초 정지
        return self.front + 0.1 < vx < self.stale_keep_x and abs(vy) < o[2] + self.corridor_half + 0.05

    def _step(self, s, left, right, v_lane, allowed, course_known, cam_obs, lat, lane_ok, steer,
              cone_active, left_tracked, right_tracked, lane_path, center, heading,
              camera_fresh, target_new, allow_lane_recovery, now, change_confirm_sec, fork_zone,
              fork_frame, fork_visible, lane_steer, merge_yaw):
        """cam_obs: 카메라 fixed_obstacle 바닥 자국 (M,3) [x, y_right, y_left].
        left/right: 경계가 점선인지 (bool). *_tracked: 그 경계를 이번 프레임에 추적했는지.
        lat: 횡오차 (차선 변경 완료 확인, 가장자리 보호). heading: 차선 경로 방향 (lat 와 같은 x_ref, rad). cone_active: 라바콘 미션 활성 → 양보.
        lane_path: /lane/path (N,2, 차량 좌표). 있으면 차로 띠를 경로를 따라 휘게 잡는다 (lane_frame).
        center: 가운데 차로 기본 (3차선 장애물 구간).
        반환: (speed or None, lane_change -1/0/+1)."""
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.last_s = s
        self.fork_waiting = False
        self.map.move(ds, steer)
        self.left.update(s, left_tracked, left)
        self.right.update(s, right_tracked, right)
        self.info = {'left': self.left.get(s), 'right': self.right.get(s)}
        self.lane_ref = lane_reference(lane_path) if self.lane_frame and lane_ok else None
        self.lane_bend = None
        if lane_path is not None and lane_ok:
            p = np.asarray(lane_path, np.float64).reshape(-1, 2)
            p = p[p[:, 0] <= 1.2]
            if len(p):
                self.lane_bend = float(np.abs(p[:, 1]).max())
        if not allowed or cone_active:
            self.lane_idx = self.idx_cand = None
            self.idx_observed = self.requested = False
            self.prior_fix_n = 0
            self.idx_from_lidar = False
            self.edge_fix = {1: -math.inf, -1: -math.inf}
            self.was_allowed = False
            self.state = self.IDLE
            self.change_review_until = -math.inf
            self.side_occupancy.clear()
            self.reason = 'cone' if cone_active else 'stage'
            return None, 0

        if not self.was_allowed:
            self.was_allowed = True
            if center and self.entry_lane_idx in (1, 2, 3) and self.lane_idx is None:
                self.lane_idx = self.entry_lane_idx
                self.info['entry_lane'] = self.entry_lane_idx
        if not camera_fresh or cam_obs is None:
            self.reason = 'camera_stale'
            return 0.0, 0

        self.map.add(cam_obs, now)
        if fork_zone and lane_ok and self.stale_clear_sec > 0:
            # 갈림길에서는 이전 구간 좌표보다 최근 카메라 관측을 우선한다.
            self.map.obs = [o for o in self.map.obs
                            if o[6] is not None and now - o[6] < self.stale_clear_sec]
        obs = self.map.bounds()
        self.info['obs'] = len(obs)
        armed = s < self.armed_until or not self.require_yolo or course_known
        blocked_gap = self.cam_gap(obs, 0, x0=self.front - 0.05, x1=self.front + self.check_dist,
                                   near_min=self.front - 0.05)
        front_gap = self.cam_gap(obs, 0, x0=self.front - 0.05, x1=self.front + self.stop_gap,
                                 near_min=self.front - 0.05, lane_relative=False)
        danger = any(gap is not None and gap < self.stop_gap for gap in (blocked_gap, front_gap))
        self.info.update(blocked=blocked_gap, camera_front=front_gap)

        if front_gap is not None or self.cam_gap(obs, 0, x0=-0.1, x1=self.front + 1.3) is not None or any(
                self.cam_gap(obs, side) is not None for side in (-1, 1)):
            self.last_seen_s = s

        prior_observation = (left_tracked and left, right_tracked and right) if target_new else None
        self._update_lane_idx(s, prior_observation)
        self._lidar_lane_fix(s)
        self.info['lane_idx'] = self.lane_idx
        if (center and self.state != self.CHANGING and self.merge_trigger_gap > 0
                and blocked_gap is not None and blocked_gap > self.merge_trigger_gap and not danger
                and lane_ok and v_lane > 0):
            lidar_gap = self.cam_gap(self.lidar_obs, 0, x0=self.front - 0.05,
                                     near_min=self.front - 0.05)
            if lidar_gap is None or lidar_gap > self.merge_trigger_gap:
                self.reason = 'distant_box_approach'
                self.info['creep'] = True
                return min(v_lane, self.avoid_speed), 0
        change = 0
        finished_change = False
        if self.state == self.IDLE:
            if (armed and blocked_gap is not None) or danger:
                self.state = self.ACTIVE
                self.last_seen_s = s
            else:
                change = self._center_change(s, obs, center)
                if not change and not center:
                    change = self._fork_change(s, obs)
                if not change:
                    if self.fork_waiting and self.fork_wait_speed > 0 and lane_ok and v_lane > 0:
                        self.reason = 'fork_wait'
                        return min(v_lane, self.fork_wait_speed), 0
                    return None, 0

        if getattr(self, 'fork_override', False) and self.state == self.CHANGING and not change:
            if self.change_side * self.fork_side > 0 or s >= self.fork_until:
                self.fork_override = False
            else:
                # 표지 쪽 차로에 박스가 있으면 바꾸지 않고 지금 회피를 계속, 표지 유효 거리 안에서 매번 다시 확인
                reject = self._reject(self.fork_side, s, obs)
                edge_idx = 2 - self.fork_side
                edge_tracked = left_tracked if self.fork_side > 0 else right_tracked
                if (fork_zone and reject == SOLID and lane_ok and edge_tracked
                        and self._observed_lane_idx(s) == edge_idx
                        and self.lane_ref is not None and lat is not None and abs(lat) < self.settle_lat
                        and heading is not None and abs(heading) < 0.15
                        and blocked_gap is None and front_gap is None):
                    self.fork_override = False
                    self.state = self.ACTIVE
                    self.lane_idx = edge_idx
                    self.last_seen_s = s
                    self.reason = 'fork_reacquire'
                    self.info['reset_lane'] = True
                    return 0.0, 0
                if (reject == 'occupied' and fork_zone and self.fork_side == -1 and lane_ok
                        and self._clear_visible_fork_boxes(now, fork_frame, fork_visible)):
                    obs = self.map.bounds()
                    reject = self._reject(self.fork_side, s, obs)
                if reject:
                    self.info['fork_wait'] = reject
                else:
                    self.fork_override = False
                    change = self._request(s, self.fork_side, 'fork_override')
        if (self.fork_finish_change and fork_zone and self.state == self.CHANGING and not change
                and not getattr(self, 'fork_override', False) and not str(self.change_kind).startswith('fork')
                and not danger and blocked_gap is None):
            # 갈림길 구간엔 남은 회피 변경을 완료 처리 → 차선 주행이 커브를 돈다
            # (12-14 bag 175846 79.7~116 초: 변경이 안 끝나 objavoid 가 갈림길 커브까지 잡고 있다 차선 놓쳐 12 초 정지)
            if self.change_target_idx is not None:
                self.lane_idx = self.change_target_idx
            self.state = self.IDLE
            self.last_change_s = s
            self.reason = 'fork_change_done'
            return None, 0
        if (self.change_target_gap > 0 and self.state == self.CHANGING and not change
                and not getattr(self, 'fork_override', False) and lane_ok and lat is not None
                and self.lane_ref is not None and s - self.last_change_s > 0.15
                and not danger and front_gap is None and self._lidar_body_clear(0.30)):
            # 피하던 박스가 아직 차 정면(차 폭 직진 통로)에 걸려 있으면 변경을 끊지 않는다
            # (12-14 bag 182422 51.2 초: 목표 차로 앞 0.87 로 끊었는데 왼쪽 앞 박스가 정면 0.22 → ACTIVE 에서 6 초 정지)
            gaps = [g for g in (blocked_gap, self.cam_gap(self.lidar_raw, 0, x0=self.front - 0.05,
                                                          near_min=self.front - 0.05) if len(self.lidar_raw) else None)
                    if g is not None]
            if gaps and min(gaps) < self.change_target_gap:
                # 넘어간 차로 앞도 막힘 → 정렬 기다리지 않고 바로 다시 판단 (12-14 bag 175846 51~59 초: 박스로 9 초 기어감)
                # 차로 번호는 변경 뒤 새로 본 경계 조합을 먼저 믿는다 (12-14 bag 195243 66.7 초: 출발 차로 번호가 틀려
                # 목표 1차로로 넣었는데 경계 L/R 모두 점선 = 2차로 → 비어 있는 왼쪽을 off_track 으로 빼고 정지)
                observed = self._observed_lane_idx(s)
                if observed is not None or self.change_target_idx is not None:
                    self.lane_idx = observed or self.change_target_idx
                self.state = self.ACTIVE
                self.last_seen_s = s
                self.info['change_target_blocked'] = round(min(gaps), 2)
        if (fork_zone and self.state == self.CHANGING and s < self.fork_until
                and self.change_side * self.fork_side < 0 and not self.fork_change_released):
            # 서 있으면 s 가 안 늘어 fork_until 에 영영 못 감 (12-14 bag 133919 62.6~88 초: 오른쪽 회피 중 A 확정 → 26 초 정지).
            # fork_block_sec 넘게 막히면 하던 회피를 마저 한다 (끝난 뒤 갈림길 쪽 변경은 다시 판단)
            t_now = time.monotonic() if now is None else now
            if self.fork_change_block_t is None:
                self.fork_change_block_t = t_now
            if self.fork_block_sec <= 0 or t_now - self.fork_change_block_t < self.fork_block_sec:
                self.reason = 'fork_block'
                return 0.0, 0
            self.fork_change_released = True
            self.info['fork_block_released'] = True
            self.reason = 'fork_block_released'
        if self.state == self.CHANGING:
            self._track_heading(s, lat if lane_ok else None, heading if lane_ok else None, steer)
            if lane_ok and target_new and self.lane_ref is not None and lat is not None and heading is not None:
                self.last_change_path_t = now
                if center and not change:
                    self._advance_merge_phase(lat, heading)
        merge_aligned = False
        if self.state == self.CHANGING and not change:
            if now is None:
                now = time.monotonic()
            if (lane_ok and self.lane_ref is not None and lat is not None
                    and abs(lat) < self.w * 0.4 and heading is not None and abs(heading) < 0.25
                    and abs(steer) < 0.18):
                self.last_straight_path_t = now
            aligned = (lane_ok and lat is not None and abs(lat) < self.settle_lat and
                       (heading is None or abs(heading) < 0.15))
            merge_aligned = (aligned and self.change_entry_clear and self._inside_target_lane(s, lat, heading))
            if not aligned:
                self.settled = 0
            elif target_new:
                self.settled += 1
            if self.settled >= self.settle_frames and (not center or self.change_entry_clear):
                self.state = self.ACTIVE
                if self.change_target_idx is not None:
                    self.lane_idx = self.change_target_idx
                elif self.lane_idx is not None:
                    self.lane_idx = int(np.clip(self.lane_idx - self.change_side, 1, 3))
                self.info['lane_idx'] = self.lane_idx
                self.last_change_s = s
                self.reason = 'change_done'
                finished_change = True
                if center and self.change_review_sec > 0:
                    self.change_review_until = now + self.change_review_sec
            elif center and (merge_yaw <= 0 or merge_aligned):
                change = self._replan_toward_center(s, obs, blocked_gap, lat)

        if center and self.state == self.ACTIVE and now < self.change_review_until:
            review_speed = self._review_speed(v_lane, lane_ok, lat, blocked_gap, danger, 'change_review')
            if review_speed > 0 or not lane_ok or v_lane <= 0 or lat is None or self.lane_ref is None:
                return review_speed, 0
            # If an obstacle prevents creeping, check adjacent lanes again immediately.
            self.change_review_until = -math.inf
            finished_change = False

        cooldown_done = s - self.last_change_s > self.change_cooldown
        if self.state != self.ACTIVE:
            self.no_path_t = None
        # 커브 출구에서 차가 차선에 크게 비스듬하면(차선 경로가 1.2 m 안에서 align_bend 이상 휨) 박스 차로 판정이 틀림
        # (12-09 bag 195702 45.4 초: 22° 틀어진 채 2차로 박스를 1차로로 보고 오른쪽 = 박스 쪽으로 변경 → 갇힘).
        # 아직 멀면 차로를 정하지 않고 현재 차로를 따라 천천히 가며 똑바로 선 뒤 판단
        aligning = (self.align_bend > 0 and self.state == self.ACTIVE and not finished_change and not danger
                    and blocked_gap is not None and self.lane_bend is not None and self.lane_bend > self.align_bend
                    and blocked_gap > max(self.creep_decide_gap, self.stop_gap, self.align_max_gap)
                    and self.blocked_approach_speed > 0)
        # 가운데 차로 구간 첫 판단: 차로 번호가 사전값뿐이면(경계로 확정 전) 방향을 정하지 않고 현재 차로로 기어가며 확인
        # (12-09 bag 201411 37.66 초: 커브 출구 27° 비스듬히 2차로, 갈림 노란선을 왼쪽 실선으로 읽고 차선 경로도 곧다고 나옴
        #  → 1차로로 믿고 오른쪽 = 박스 있는 3차로로 변경 → 갇힘)
        lidar_seen = len(self.lidar_obs) > 0   # LiDAR 로 확인된 박스가 보임 → 차로 번호 기다리지 않고 바로 판단
        idx_wait = (self.wait_lane_idx and center and not self.idx_observed and not self.requested and not lidar_seen
                    and self.state == self.ACTIVE and not finished_change and not danger and blocked_gap is not None
                    and blocked_gap > max(self.creep_decide_gap, self.stop_gap) and self.blocked_approach_speed > 0)
        if aligning or idx_wait:
            self.reason = 'align_creep' if aligning else 'idx_creep'
        elif self.state == self.ACTIVE and not finished_change and (cooldown_done or blocked_gap is not None):
            relax = self.stuck_sec > 0 and self.no_path_t is not None and now - self.no_path_t >= self.stuck_sec
            fork_now = self.fork_side if s < self.fork_until else 0
            side = self.choose(s, obs, blocked_gap, center, relax=relax,
                               fork_direction=fork_now if fork_zone else 0, now=now)
            self.info['stuck_relax'] = relax
            if side and self.fork_block_sec > 0 and fork_now and side * fork_now < 0:
                if self.fork_block_t is None:
                    self.fork_block_t = now
                if now - self.fork_block_t < self.fork_block_sec:
                    self.info['fork_block'] = side
                    side = 0
            else:
                self.fork_block_t = None
            if side is None and relax:
                side = self._best_effort_side(blocked_gap, fork_now if fork_zone else 0)
            if side is None:
                if self.no_path_t is None:
                    self.no_path_t = now
            else:
                self.no_path_t = None
            visible_exit = side and self.lane_ref is not None and lat is not None and (
                self.left if side > 0 else self.right).get(s) == DASHED
            if side and lane_ok and (not danger or visible_exit):
                # 박스 벽(두 칸)은 두 박스가 함께 보일 때만 나오는 판단이라 확인 대기 없이 바로 (늦으면 두 칸 못 빠짐)
                if change_confirm_sec > 0 and 'wall' not in self.info and not lidar_seen:
                    if side != self.clear_side:
                        self.clear_side, self.clear_side_since = side, now
                    if now - self.clear_side_since < change_confirm_sec:
                        self.info['confirming_change'] = True
                        return self._review_speed(v_lane, lane_ok, lat, blocked_gap, danger,
                                                  'change_confirm'), 0
                change = self._request(s, side, ('change left' if side > 0 else 'change right') +
                                       (' x2' if abs(side) == 2 else '') +
                                       (' best_effort' if 'best_effort' in self.info else ''))
                self.change_replanned = danger
            elif side and danger:
                self.reason = 'obstacle_close'
            elif side is None:
                self.reason = 'no_path'
            elif side == 0 and not danger:
                if self.reason == 'change_confirm':
                    self.reason = 'clear'
                change = self._center_change(s, obs, center)
                if not change and not center:
                    change = self._fork_change(s, obs)
            if 'fork_block' in self.info and not change:
                self.reason = 'fork_block'

        if self.state == self.ACTIVE and s - self.last_seen_s > self.exit_distance and \
                s - self.last_change_s > self.change_cooldown:
            self.state = self.IDLE
            self.reason = 'exit'
            return None, change

        # 속도: 경로 유효성 확인
        if fork_zone and self.fork_side:
            allow_lane_recovery = (allow_lane_recovery and self._lidar_front_clear()
                                   and now - self.last_change_path_t <= 0.35)
        if not lane_ok:
            if (self.state == self.CHANGING and allow_lane_recovery and not change
                    and now - self.last_change_path_t <= 0.35 and self._lidar_front_clear()):
                return self._recover_lane(s, now, obs, v_lane), change
            self.reason = 'lane_stale'
            return 0.0, change
        if v_lane <= 0.0 and self.state == self.CHANGING and allow_lane_recovery and not change and \
                (self.lane_ref is None or lat is None):
            # 12-10 bag 001327 51.5~63.7 초: 차선 변경 중 40° 틀어진 채 차선을 놓침 → lane 이 찾기 끝내고 0 → 12 초 정지
            return self._recover_lane(s, now, obs, v_lane), change
        if v_lane <= 0.0:
            self.info['lane_zero'] = True   # lane 이 차선을 놓쳐서 0 → 경로 확인 없이 강제로 올리지 않음
            return 0.0, change
        if self.state == self.CHANGING:
            if change and self.change_replanned:
                return 0.0, change    # 새 목표 차로의 경로가 도착한 뒤 전진
            target_close = blocked_gap is not None and blocked_gap < max(self.stop_gap, self.change_stop_gap)
            front_close = front_gap is not None and front_gap < self.change_front_stop_gap
            if target_close or front_close:
                pending_merge = center and merge_yaw > 0 and not merge_aligned
                if (pending_merge and not change and not front_close
                        and self.lane_ref is not None and lat is not None and heading is not None):
                    turn, _ = change_steer(self.change_side, lat, heading, lane_steer,
                                           self.max_left, self.max_right,
                                           max_yaw=merge_yaw if abs(self.change_side) == 1 else 0.60,
                                           align=True, entry_clear=self.change_entry_clear)
                    if self._short_path_clear(turn, self.sweep_boxes):
                        self.change_block_t = None
                        self.reason = 'finish_merge_creep'
                        self.info.update(creep=True, merge_steer=turn)
                        return min(v_lane, self.blocked_approach_speed, 0.12), change
                self.reason = 'obstacle_close'
                if self.change_block_sec > 0 and not change and (front_close or not pending_merge):
                    if self.change_block_t is None:
                        self.change_block_t = now
                    elif now - self.change_block_t >= self.change_block_sec:
                        self.change_block_t = None
                        self.state = self.ACTIVE
                        idx = self._observed_lane_idx(s)
                        if center and not self._inside_target_lane(s, lat, heading):
                            self.lane_idx = self.change_origin_idx
                        else:
                            self.lane_idx = idx or self.change_target_idx or self.lane_idx
                        self.info['lane_idx'] = self.lane_idx
                        self.reason = 'change_blocked'
                else:
                    self.change_block_t = None
                return 0.0, change
            self.change_block_t = None
            if allow_lane_recovery and not change and (self.lane_ref is None or lat is None):
                return self._recover_lane(s, now, obs, v_lane), change
            if self.reason in ('obstacle_close', 'camera_stale', 'lane_recovery',
                               'lane_recovery_wait', 'lane_recovery_limit'):
                self.reason = 'change_resumed'
            slow_gap = max(self.blocked_approach_gap, self.change_clearance) if center else self.blocked_approach_gap
            if (self.change_replanned or (center and self.change_review_sec > 0)
                    or (blocked_gap is not None and blocked_gap <= slow_gap)):
                self.info['creep'] = True
                cap = min(self.blocked_approach_speed, 0.18) if center else self.blocked_approach_speed
                return min(v_lane, self.avoid_speed, cap), change
            return min(v_lane, self.avoid_speed), change
        if danger:
            side_corner = (blocked_gap is not None and self.lidar_escape_side_gap > 0
                           and blocked_gap <= self.lidar_escape_side_gap)
            if blocked_gap is None or side_corner:
                if (blocked_gap is None and center and not change and self.lane_ref is not None and self._straight()
                        and front_gap >= max(0.10, self.change_front_stop_gap)
                        and self._short_path_clear(lane_steer, self.sweep_boxes)):
                    self.reason = 'pass_side_box_creep'
                    self.info['creep'] = True
                    return min(v_lane, self.blocked_approach_speed, 0.12), change
                escape = self._lidar_escape_steer(obs, lane_steer) if not change else None
                if escape is not None:
                    # 내 차로 경로는 비었는데 옆 박스 모서리가 차 정면에 걸림 → LiDAR 로 비는 쪽 조향을 찾아 기어서 빠짐
                    # (12-14 bag 182422 51.3~57 초: 왼쪽 앞 박스(LiDAR y +0.03~)에 정면 0.25 로 막혀 6 초 정지)
                    self.reason = 'lidar_escape_creep'
                    self.info.update(creep=True, merge_steer=escape)
                    return min(v_lane, self.lidar_escape_speed), change
                if blocked_gap is None:
                    self.reason = 'obstacle_close'
            return 0.0, change
        if blocked_gap is not None:
            if self.state == self.ACTIVE and not change:
                if self.reason in ('align_creep', 'idx_creep'):
                    self.info['creep'] = True
                    return min(v_lane, self.avoid_speed, self.blocked_approach_speed), change
                if (center and self.change_review_sec > 0 and self.lane_idx == 2
                        and blocked_gap > self.creep_decide_gap
                        and any(str(reason).startswith('lane_blocked')
                                for reason in self.info.get('rejected', {}).values())):
                    return self._review_speed(v_lane, lane_ok, lat, blocked_gap, danger, 'lane_gap_review'), change
                if (center and lat is not None and
                        self._can_advance_past_side_box(s, obs, blocked_gap)):
                    self.reason = 'advance_past_side_box'
                    self.info['creep'] = True
                    return min(v_lane, self.avoid_speed, self.blocked_approach_speed), change
                return 0.0, change
        if self.fork_waiting and self.fork_wait_speed > 0 and not change:
            self.reason = 'fork_wait'
            return min(v_lane, self.fork_wait_speed), change
        return min(v_lane, self.avoid_speed), change

    def _review_speed(self, v_lane, lane_ok, lat, blocked_gap, danger, reason):
        self.reason = reason
        if (danger or not lane_ok or lat is None or self.lane_ref is None
                or (blocked_gap is not None and blocked_gap <= max(self.blocked_approach_gap, self.stop_gap))):
            return 0.0
        self.info['creep'] = True
        return min(v_lane, self.avoid_speed, self.blocked_approach_speed)
