"""고정장애물 회피 (교수님 규칙 6번). ROS 무관.

카메라가 주 센서, LiDAR 는 보조 (12-03 진단 5절)
  - 카메라: YOLO `fixed_obstacle` 박스의 아래 가장자리(바닥 접점)를 바닥 좌표로 → 물체마다 위치·폭.
    cone / parking_obstacle 은 이 미션 대상이 아니다 (각자 미션이 씀).
  - 물체 지도(ObstacleMap): 바퀴 거리 + 조향으로 자기 위치를 적분해서 본 물체를 기억한다.
    카메라는 차 바로 옆을 못 보므로, 지나가는 장애물을 기억해야 옆 차선 판단이 된다.
  - LiDAR: (1) 카메라 물체 근처 점으로 앞면 거리 보정 (2) 차 바로 옆(카메라 사각) 차로 점유 확인
          (3) 분류 안 된 물체라도 바로 앞이 막히면 안전 정지. LiDAR 만으로 회피 경로를 정하지는 않는다.

가운데 차로 기본 (center): 3차선에서 가장자리 차로(한쪽 노란 실선)에 있으면 가운데로 한 칸 옮기고,
피한 뒤에도 앞이 비면 가운데로 돌아온다. 가운데는 양쪽이 점선이라 어느 쪽으로든 한 칸이면 피한다.
(12-07 bag 141204/142915: 3차선에 들어서면 오른쪽 선이 안 보여 노란선만 따라가 1차선에 붙음)

방향 규칙 (내 차로가 막혔을 때):
  - 점선 쪽으로만 (실선은 절대 X. 경계를 못 봤으면 차로 번호로 그쪽에 차로가 있는지 판단)
  - 양쪽 다 갈 수 있으면 박스가 없거나 더 먼 쪽, 비슷하면 갈림길 방향 → prefer
  - 한 칸이 다 막혔으면 (가장자리 차로에서) 두 칸 (two_lane)

회피 시 검사한 두 원호의 조향을 엔코더 거리로 실행하고, 도착 후 lane 조향으로 정렬한다.
변경 중에는 바로 앞(imminent_dist) 원호에 물체가 있을 때만 선다. 옮겨 갈 차로 더 앞에 박스가 새로 보이면
서지 않고 변경을 마친 뒤 다시 고른다 (예전: 그 자리에서 서서 시간 초과 → 재시도 반복).
/lane/change (+1 왼쪽 / -1 오른쪽)는 목표 차선 추적을 함께 옮긴다.
요청 후 CHANGING: 횡오차가 안정되면 완료. 주행 정체 또는 시간·거리 한도 초과 시 현재 차로부터 다시 계획.

갈림길(교수님 규칙 7번): A/B 표지를 읽으면 fork_distance 동안 그 방향 바깥 차선으로 차선 변경,
장애물 회피도 그 방향을 우선한다.
"""

import math
import time

import numpy as np

DASHED, SOLID, UNKNOWN = 'dashed', 'solid', 'unknown'


def scan_to_points(ranges, angle_min, angle_inc, range_min=0.05, range_max=3.0,
                   lidar_x=0.20, lidar_yaw=0.0, flip=False):
    """LaserScan → 차량 좌표 (뒷바퀴 원점) (N,2)."""
    r = np.asarray(ranges, np.float64)
    a = angle_min + angle_inc * np.arange(len(r))
    if flip:
        a = -a
    a = a + lidar_yaw
    ok = np.isfinite(r) & (r > range_min) & (r < range_max)
    r, a = r[ok], a[ok]
    return np.column_stack([lidar_x + r * np.cos(a), r * np.sin(a)])


def count_box(pts, x0, x1, y0, y1):
    if len(pts) == 0:
        return 0
    m = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
    return int(m.sum())


def boxes_to_footprints(dets, cls_idx, width, height, ground, min_conf=0.3, max_range=2.0,
                        box_width=0.30, edge=0.005):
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
    ok = np.isfinite(out).all(axis=1) & (out[:, 0] > 0) & (np.hypot(out[:, 0], mid[:, 1]) < max_range)
    return out[ok]


def refine_with_lidar(obs, pts, margin=0.06, depth=0.25):
    """카메라 물체 (M,3) 앞면 x 를 그 폭 안 LiDAR 점의 가장 가까운 x 로 보정 (점이 있으면)."""
    obs = np.array(obs, np.float64).reshape(-1, 3)
    if not len(obs) or not len(pts):
        return obs
    for o in obs:
        m = (pts[:, 1] > o[1] - margin) & (pts[:, 1] < o[2] + margin) & \
            (pts[:, 0] > o[0] - depth) & (pts[:, 0] < o[0] + depth)
        if m.any():
            o[0] = float(pts[m, 0].min())
    return obs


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
                 min_hits=2, box_depth=0.40):
        self.L = wheelbase
        self.assoc_dist = assoc_dist
        self.blend = blend
        self.behind = behind
        self.forget_dist = forget_dist
        self.min_hits = min_hits
        self.box_depth = box_depth
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = 0.0
        self.odo = 0.0
        self.obs = []   # [앞면 중심 wx, wy, 반폭, hits, last_odo, 처음 관측한 방향]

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

    def add(self, footprints):
        for x, y0, y1 in np.asarray(footprints, np.float64).reshape(-1, 3):
            wx, wy = self._to_world(x, 0.5 * (y0 + y1))
            half = min(0.5 * (y1 - y0), 0.18)   # 실측 박스 가로 30 cm → 반폭 0.15 (+여유)
            best, bd = None, self.assoc_dist
            for o in self.obs:
                d = math.hypot(o[0] - wx, o[1] - wy)
                if d < bd:
                    best, bd = o, d
            if best is None:
                self.obs.append([wx, wy, half, 1, self.odo, self.yaw])
            else:
                best[0] += self.blend * (wx - best[0])
                best[1] += self.blend * (wy - best[1])
                best[2] = max(best[2], half)
                best[3] += 1
                best[4] = self.odo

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


EMPTY_PTS = np.zeros((0, 2))


def _sign(x):
    return 1 if x > 0 else -1


def change_sweep(arc_length, side, radius, front, rear, half_width, progress=0.0, heading=0.0):
    """남은 두 원호를 현재 차량 좌표에서 적분하고 구간별 차체 점유 영역을 반환한다."""
    first = max(0.0, arc_length - progress)
    second = max(0.0, min(arc_length, 2 * arc_length - progress))
    a = np.linspace(0, side * first / radius, 33)
    b = np.linspace(a[-1], a[-1] - side * second / radius, 33)
    signed_radius = side * radius
    x1 = signed_radius * np.sin(a)
    y1 = signed_radius * (1 - np.cos(a))
    x = np.r_[x1, x1[-1] - signed_radius * (np.sin(b[1:]) - np.sin(a[-1]))]
    y = np.r_[y1, y1[-1] + signed_radius * (np.cos(b[1:]) - np.cos(a[-1]))]
    c, s = math.cos(heading), math.sin(heading)
    x, y = c * x - s * y, s * x + c * y
    yaw = heading + np.r_[a, b[1:]]
    c, s = np.cos(yaw), np.sin(yaw)
    corners = [(x + dx * c - dy * s, y + dx * s + dy * c)
               for dx in (-rear, front) for dy in (-half_width, half_width)]
    xs, ys = np.asarray(corners).transpose(1, 0, 2)
    # 각 모서리가 샘플 사이에서 그리는 원호와 현의 최대 간격.
    half_step = max(first, second) / (64 * radius)
    pad = (radius + math.hypot(max(front, rear), half_width)) * (1 - math.cos(half_step))

    def lower(values):
        lo = values.min(axis=0)
        return np.minimum(lo[:-1], lo[1:]) - pad

    def upper(values):
        hi = values.max(axis=0)
        return np.maximum(hi[:-1], hi[1:]) + pad

    return np.column_stack((lower(xs), upper(xs), lower(ys), upper(ys)))


def intersects_sweep(sweep, boxes):
    """각 물체가 차체의 이동 영역과 한 번이라도 겹치는지 반환."""
    xmin, xmax, ymin, ymax = sweep.T[:, :, None]
    return ((boxes[:, 0] <= xmax) & (boxes[:, 1] >= xmin) &
            (boxes[:, 2] <= ymax) & (boxes[:, 3] >= ymin)).any(axis=0)


def change_poses(arc_length, side, radius, progress=0.0, heading=0.0):
    """남은 두 원호 위 차 자세 (x, y, yaw) 65 개 (change_sweep 와 같은 샘플). 지금 위치 원점, 변경 시작 방향 축."""
    first = max(0.0, arc_length - progress)
    second = max(0.0, min(arc_length, 2 * arc_length - progress))
    a = np.linspace(0, side * first / radius, 33)
    b = np.linspace(a[-1], a[-1] - side * second / radius, 33)
    r = side * radius
    x1 = r * np.sin(a)
    y1 = r * (1 - np.cos(a))
    x = np.r_[x1, x1[-1] - r * (np.sin(b[1:]) - np.sin(a[-1]))]
    y = np.r_[y1, y1[-1] + r * (np.cos(b[1:]) - np.cos(a[-1]))]
    c, s = math.cos(heading), math.sin(heading)
    return c * x - s * y, s * x + c * y, heading + np.r_[a, b[1:]]


def body_hits(poses, front, rear, half, boxes, pts, min_points, pad=0.01):
    """자세마다 차체(기울어진 직사각형)가 박스 [xmin,xmax,ymin,ymax] 와 겹치거나 LiDAR 점을 min_points 개 이상
    덮는지 (분리축 검사). change_sweep 의 축 정렬 상자는 차가 45° 돌면 차체보다 훨씬 커서, 변경 중 다시 재면
    시작 때 비어 있던 옆 박스를 막혔다고 본다 (시뮬: 5 mm 겹침으로 정지 → 시간 초과 반복)."""
    x, y, yaw = (np.asarray(v, np.float64).ravel() for v in poses)       # (P,)
    c, s = np.cos(yaw), np.sin(yaw)
    front, rear, half = front + pad, rear + pad, half + pad
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if len(boxes) and len(x):
        bx, by = boxes[:, [0, 1, 1, 0]], boxes[:, [2, 2, 3, 3]]           # (B, 4) 꼭짓점
        dx = np.array([-rear, front, front, -rear])
        dy = np.array([-half, -half, half, half])
        cx = x[:, None] + c[:, None] * dx - s[:, None] * dy               # (P, 4)
        cy = y[:, None] + s[:, None] * dx + c[:, None] * dy
        sep = (cx.max(1)[:, None] < bx.min(1)) | (cx.min(1)[:, None] > bx.max(1)) | \
              (cy.max(1)[:, None] < by.min(1)) | (cy.min(1)[:, None] > by.max(1))   # (P, B)
        du, dv = bx[None] - x[:, None, None], by[None] - y[:, None, None]  # (P, B, 4)
        u = du * c[:, None, None] + dv * s[:, None, None]
        v = -du * s[:, None, None] + dv * c[:, None, None]
        sep |= (u.max(-1) < -rear) | (u.min(-1) > front) | (v.max(-1) < -half) | (v.min(-1) > half)
        if (~sep).any():
            return True
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(pts) >= min_points and len(x):
        du, dv = pts[None, :, 0] - x[:, None], pts[None, :, 1] - y[:, None]
        u, v = du * c[:, None] + dv * s[:, None], -du * s[:, None] + dv * c[:, None]
        inside = ((u > -rear) & (u < front) & (np.abs(v) < half)).any(axis=0)
        return int(inside.sum()) >= min_points
    return False


def sweep_travel(arc_length, progress=0.0):
    """change_sweep 구간마다 지금부터 그 구간 시작까지 남은 주행 거리."""
    first = max(0.0, arc_length - progress)
    second = max(0.0, min(arc_length, 2 * arc_length - progress))
    return np.r_[np.arange(32) * first / 32, first + np.arange(32) * second / 32]


def path_blocked(sweep, obs, pts, min_points):
    if intersects_sweep(sweep, obs).any():
        return True
    # 같은 점이 여러 구간에 포함돼도 한 번만 센다.
    return intersects_sweep(sweep, pts[:, [0, 0, 1, 1]]).sum() >= min_points


class Boundary:
    """차선 경계 하나의 상태 (점선 / 실선 / 불확실). 잠깐 가려지면 직전 상태를 hold 거리 동안 사용."""

    def __init__(self, hold=0.8):
        self.hold = hold
        self.state = UNKNOWN
        self.seen_s = -1e9

    def update(self, s, tracked, dashed):
        if tracked:
            self.state = DASHED if dashed else SOLID
            self.seen_s = s

    def get(self, s):
        return self.state if s - self.seen_s <= self.hold else UNKNOWN

    def reset(self):
        self.state = UNKNOWN
        self.seen_s = -1e9


class ObjAvoid:
    IDLE, ACTIVE, CHANGING = 'IDLE', 'ACTIVE', 'CHANGING'

    def __init__(self, lane_width=0.50, front=0.26, check_dist=1.3, side_extra=0.35,
                 corridor_half=0.17, min_points=4, change_cooldown=0.6, exit_distance=0.8,
                 avoid_speed=0.5, require_dashed=True, prefer=1, active_timeout_dist=2.5,
                 require_yolo=True, fork_distance=3.0, stop_gap=0.25, side_near=0.35,
                 boundary_hold=0.8, settle_lat=0.08, settle_frames=5,
                 wheelbase=0.26,
                 obstacle_map=None, lidar_fallback=True,
                 turn_radius=0.80, car_front=0.33, car_rear=0.08, two_lane=True, never_stop=True,
                 lane_frame=True, no_path_creep_gap=1.0, center_confirm=0.3, center_max_bend=0.12,
                 imminent_dist=0.35, center_clear=1.0, lane_clear=0.5, edge_margin=0.15, lat_x_ref=0.55,
                 two_lane_gap=1.0, fork_max_heading=0.5, change_max_heading=0.8):
        self.w = lane_width
        self.front = front
        self.check_dist = check_dist
        self.side_extra = side_extra
        self.corridor_half = corridor_half
        self.min_points = min_points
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
        self.arc_length = turn_radius * math.acos(1 - lane_width / (2 * turn_radius))
        # 두 차로 변경 (3차선 가장자리에서 옆 두 차로가 다 막혔을 때 반대편 끝 차로로): 원호 하나가 차로 폭만큼 옆으로
        self.two_lane = two_lane and lane_width < turn_radius * 2
        self.never_stop = never_stop
        self.lane_frame = lane_frame
        self.no_path_creep_gap = no_path_creep_gap
        self.lane_ref = None         # 차로 판단 기준선 (lane_reference). None = 차 앞 직선
        self.center_confirm = center_confirm
        self.center_max_bend = center_max_bend
        self.imminent_dist = imminent_dist
        self.center_clear = center_clear
        self.lane_clear = lane_clear
        # (12-08 남은 문제 수정)
        self.guard_max_dist = 0.7    # m. 반대 조향(가장자리 보호·착지)을 이만큼 해도 나란해지지 않으면 차선 조향으로 넘김.
                                     #   커브에선 차선 대비 각도가 0.05 rad 아래로 안 내려가 반대 조향·0.18 m/s 로 20 초 기어감 (bag 143424 51~72 초)
        self.center_block_dist = 2.0 # m. center_abort 뒤 이만큼 갈 때까지 가운데로 다시 안 감 (bag 143209 67~72 초 3 번 왕복)
        self.center_block_until = -1e9
        self.stale_clear_sec = 1.5   # 서 있을 때 카메라에 장애물이 이만큼 안 보이면 기억 지움
        self.stuck_reset_sec = 3.0   # no_path 로 이만큼 서 있으면 기억·경계를 지우고 다시 봄 (bag 130929 0.26 m 앞 6.7 초 정지)
        self.stuck_since = None
        self.cam_seen_t = None
        self.two_lane_gap = two_lane_gap          # 두 칸 변경은 앞 박스가 이 거리(m) 이상일 때만
        self.fork_max_heading = fork_max_heading  # 갈림길 이동: 차선 대비 이 각도(rad)까지만 꺾고 그다음은 직진 유지
        self.change_max_heading = change_max_heading  # 변경 중 이 각도(rad)를 넘으면 반대 조향 시작 (자세 추정 실패 대비)
        # 차선 변경 중 목표 차로 밖(노란 실선 밖 포함)으로 나가지 않게: 지금 반대로 최대 조향해도 뒷바퀴 축이
        # 목표 차로 중앙에서 (차로 폭/2 - edge_margin) 안에 멈출 수 있을 때까지만 원호를 계속 (_edge_guard)
        self.edge_margin = edge_margin
        self.lat_x_ref = lat_x_ref       # 차선 노드가 횡오차·헤딩을 재는 앞 거리 (lane.yaml x_ref)
        self.guard = False               # 이번 변경에서 반대 조향 중 (착지 또는 가장자리 보호) / 끝남
        self.guard_done = False
        self.guard_edge = False          # 반대 조향 이유가 가장자리 보호 (감속)
        self.path_block_seconds = 1.0  # 변경 원호 바로 앞 물체로 이만큼 서 있으면 변경 취소·재선택
        self.path_block_since = None
        self.change_psi0 = 0.0           # 변경 시작 때 차선 대비 차 방향 (rad, + 왼쪽)
        self.change_q0 = None            # 변경 시작 때 목표 차로 중앙 기준 차 위치 (변경 방향 +, m)     # 옮겨 갈 차로 장애물은 변경이 끝나는 곳(차 앞)보다 이만큼 더 앞이어야 함
        self.lane_bend = None        # 차선 경로가 1.2 m 안에서 옆으로 벗어난 최대 거리 (직선 확인용)
        self.lane_idx = None         # 3차선 번호 1 왼쪽 끝 / 2 가운데 / 3 오른쪽 끝. None = 모름
        self.idx_cand = None
        self.idx_cand_s = 0.0
        self.arcs = {1: self.arc_length}
        if self.two_lane:
            self.arcs[2] = turn_radius * math.acos(1 - lane_width / turn_radius)
        self.arc_steer = math.atan(wheelbase / turn_radius)
        self.body = (turn_radius, car_front, car_rear, corridor_half)
        self.sweeps = {side: change_sweep(self.arcs[abs(side)], _sign(side), *self.body)
                       for side in (-2, -1, 1, 2) if abs(side) in self.arcs}
        self.planned_steer = None
        self.retry = False
        self.lidar_hold = False
        self.lidar_fallback = lidar_fallback
        self.map = obstacle_map or ObstacleMap(wheelbase)
        self.left = Boundary(boundary_hold)
        self.right = Boundary(boundary_hold)
        self.state = self.IDLE
        self.armed_until = -1e9      # YOLO fixed_obstacle 로 무장된 거리 범위
        self.last_change_s = -1e9
        self.last_seen_s = -1e9
        self.change_side = 0
        self.change_kind = 'avoid'
        self.change_arc = self.arc_length
        self.change_extra = 0.0
        self.can_upgrade = False
        self.settled = 0
        self.changes = 0
        self.fork_distance = fork_distance
        self.fork_side = 0
        self.fork_until = -1e9
        self.last_s = None
        self.camera = True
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
        """[xmin, xmax, ymin, ymax] (차량 좌표) → y 를 차로 기준선에서 잰 값으로. 앞·뒤 기준선 중 넓게 잡음."""
        if self.lane_ref is None or not len(obs):
            return obs
        ya, yb = self._yref(obs[:, 0]), self._yref(obs[:, 1])
        out = obs.copy()
        out[:, 2] = obs[:, 2] - np.maximum(ya, yb)
        out[:, 3] = obs[:, 3] - np.minimum(ya, yb)
        return out

    def _lane_pts(self, pts):
        if self.lane_ref is None or not len(pts):
            return pts
        out = pts.copy()
        out[:, 1] -= self._yref(pts[:, 0])
        return out

    def cam_gap(self, obs, side, x0=None, x1=None, near_min=None):
        """side 차로(0 지금, ±1 옆)에서 가장 가까운 카메라 장애물까지 앞 범퍼 기준 거리 (없으면 None).
        차로는 차선 경로를 따라 휜 띠로 본다 (lane_ref). 차가 차선에 비스듬하면 직선 띠로는 내 차로 박스가
        옆 차로로 보인다 (12-07 bag 140237: 차선 대비 17° 틀어진 채 박스가 1 cm 차이로 막힘/안 막힘 깜빡임)."""
        if not len(obs):
            return None
        obs = self._lane_rects(self._bounds(obs))
        y0, y1 = self._corridor(side)
        x0 = self.front - 0.3 if x0 is None else x0
        x1 = self.front + self.check_dist + (self.side_extra if side else 0.0) if x1 is None else x1
        m = (obs[:, 3] >= y0) & (obs[:, 2] <= y1) & (obs[:, 1] >= x0) & (obs[:, 0] <= x1)
        if near_min is not None:
            m &= obs[:, 0] >= near_min      # 앞면이 이보다 뒤 = 이미 차 옆 → 앞 막힘 아님
        return float(obs[m, 0].min() - self.front) if m.any() else None

    def lidar_gap(self, pts, side=0, x1=None):
        y0, y1 = self._corridor(side)
        x1 = self.front + self.check_dist if x1 is None else x1
        if not len(pts):
            return None
        m = (pts[:, 1] > y0) & (pts[:, 1] < y1) & (pts[:, 0] > self.front) & (pts[:, 0] < x1)
        if int(m.sum()) < self.min_points:
            return None
        return float(np.sort(pts[m, 0])[self.min_points - 1] - self.front)

    def side_free(self, obs, pts, side, camera=True):
        """카메라 물체가 없고, 카메라 사각(차 바로 옆)의 LiDAR 점도 없으면 비어 있음.
        camera=False (카메라 없음): 예전처럼 옆 차로 전체를 LiDAR 로 확인."""
        if self.cam_gap(obs, side) is not None:
            return False
        y0, y1 = self._corridor(side)
        x1 = self.front + (self.side_near if camera else self.check_dist + self.side_extra)
        near = count_box(self._lane_pts(pts), -0.1, x1, y0 - 0.05, y1 + 0.05)
        return near < self.min_points

    def change_blocker(self, obs, pts, side):
        if not self.side_free(obs, pts, side, self.camera):
            return 'occupied'
        if path_blocked(self.sweeps[side], self._bounds(obs), pts, self.min_points):
            return 'change_path'
        return None

    def can_cross(self, side, s):
        """side 쪽으로 옮길 수 있는지. 실선이면 절대 X, 점선이면 O.
        경계를 못 봤으면(불확실) 차로 번호로 그쪽에 차로가 있는지 보고, 번호도 모르면 반대쪽이 실선일 때만 O."""
        near = (self.left if side > 0 else self.right).get(s)
        if near == SOLID:
            return False
        if near == DASHED and abs(side) == 1:
            return True     # 점선을 직접 봤으면 차로 번호보다 우선 (번호 오판으로 off_road 탈락: bag 143209)
        if self.lane_idx is not None:
            return 1 <= self.lane_idx - side <= 3   # 불확실이어도 그쪽에 차로가 있으면 O
        if abs(side) == 2:
            # 두 차로: 반대쪽이 실선(= 3차선 가장자리 차로)일 때만 그쪽에 두 차로가 있다고 봄
            far = (self.right if side > 0 else self.left).get(s)
            return far == SOLID and self.can_cross(_sign(side), s)
        if near == UNKNOWN and (self.right if side > 0 else self.left).get(s) == SOLID:
            near = DASHED   # 3차선: 반대쪽이 실선(가장자리 차로)이면 이쪽은 점선
        return near == DASHED or not self.require_dashed

    def _reject(self, side, s, obs, pts):
        """side 로 못 가는 이유 (갈 수 있으면 None)."""
        if abs(side) not in self.arcs:
            return 'no_arc'
        if not self.can_cross(side, s):
            if abs(side) == 2:
                return 'not_edge'
            return (self.left if side > 0 else self.right).get(s)
        return self.change_blocker(obs, pts, side)

    def _update_lane_idx(self, s):
        """경계 종류로 3차선 번호 추정. 같은 값이 center_confirm 거리 동안 이어져야 확정.
        차선 변경 직후(경계가 아직 옛 차로일 수 있음)에는 갱신 안 함 — 그동안은 변경 횟수로 센 번호를 씀."""
        if self.state == self.CHANGING or s - self.last_change_s < self.change_cooldown:
            return
        left, right = self.left.get(s), self.right.get(s)
        idx = None
        if left == SOLID and right != SOLID:
            idx = 1
        elif right == SOLID and left != SOLID:
            idx = 3
        elif left == DASHED and right == DASHED:
            idx = 2
        if idx is None:
            return
        if idx != self.idx_cand:
            self.idx_cand, self.idx_cand_s = idx, s
        if s - self.idx_cand_s >= self.center_confirm:
            self.lane_idx = idx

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

    def _change_reject(self, side, s, obs, pts):
        """side 차로로 옮길 수 없는 이유 (가능하면 None). 그 차로에 장애물이 있는지는 여기서 보지 않는다
        (어느 차로로 갈지는 choose 가 장애물 거리로 정함). 보는 것: 원호 유무, 도로 밖·실선, 카메라 사각
        (차 바로 옆) LiDAR, 변경 원호가 실제로 비었는지."""
        if abs(side) not in self.arcs:
            return 'no_arc'
        if self.lane_idx is not None and not 1 <= self.lane_idx - side <= 3:
            return 'off_road'
        if not self.can_cross(side, s):
            if abs(side) == 2:
                return 'not_edge'
            return (self.left if side > 0 else self.right).get(s)
        lane_pts = self._lane_pts(pts)
        for k in range(1, abs(side) + 1):          # 두 칸이면 사이 차로 옆도
            y0, y1 = self._corridor(_sign(side) * k)
            x1 = self.front + (self.side_near if self.camera else self.check_dist + self.side_extra)
            if count_box(lane_pts, -0.1, x1, y0 - 0.05, y1 + 0.05) >= self.min_points:
                return 'occupied'
        if path_blocked(self.sweeps[side], self._bounds(obs), pts, self.min_points):
            return 'change_path'
        return None

    def _own_lane_boxes(self, obs):
        """지금 차로 띠에 걸친 카메라 박스 (차량 좌표 [xmin, xmax, ymin, ymax])."""
        b = self._bounds(obs)
        if not len(b):
            return b
        r = self._lane_rects(b)
        y0, y1 = self._corridor(0)
        return b[(r[:, 3] >= y0) & (r[:, 2] <= y1) & (r[:, 1] >= self.front - 0.05)]

    def _beside(self, obs, pts, side):
        """side 차로 바로 옆(차 뒤 끝 ~ 앞 범퍼 + side_near)에 물체가 있다고 확인됐는지 (카메라 지도 또는 LiDAR)."""
        y0, y1 = self._corridor(side)
        x0, x1 = -self.body[2], self.front + self.side_near
        if len(obs):
            r = self._lane_rects(self._bounds(obs))
            if np.any((r[:, 3] >= y0) & (r[:, 2] <= y1) & (r[:, 1] >= x0) & (r[:, 0] <= x1)):
                return True
        lane_pts = self._lane_pts(pts)
        for k in range(1, abs(side) + 1):          # 두 칸이면 사이 차로 옆도
            c0, c1 = self._corridor(_sign(side) * k)
            if count_box(lane_pts, x0, x1, c0 - 0.05, c1 + 0.05) >= self.min_points:
                return True
        return False

    def choose(self, s, obs, pts, blocked_gap):
        """내 차로가 막혔으면 옮길 차로 (-2/-1/+1/+2), 안 막혔으면 0, 갈 곳 없으면 None.
        방향은 경계 종류로 정한다 (12-08 1-C): 노란 실선 쪽은 절대 X, 나머지는 간다.
        빼는 것은 '바로 옆에 물체가 있다고 확인된 쪽'(_beside) 하나뿐. 옆 차로 앞쪽 박스·원호 겹침·차로 번호로는
        빼지 않는다 (예전엔 off_road·change_path·occupied 가 결정을 뒤집어 박스 15 cm 앞에서 끝까지 섬: bag 143209).
        두 칸(x2)은 앞 박스가 two_lane_gap(1 m) 이상일 때만 (0.76 m 에서 x2 시도: bag 143209).
        여러 쪽이 되면: 경계를 점선으로 본 쪽 → 그 차로 박스가 먼 쪽(없으면 9 m) → 덜 옮기는 쪽 → 갈림길·prefer 쪽.
        차로 번호(lane_idx)는 경계를 못 봤을 때(불확실) 순위만 낮춘다."""
        fork = self.fork_side if s < self.fork_until else 0
        prefer = fork or self.prefer
        rejected = {}
        self.info['rejected'] = rejected
        lanes = self.lane_obstacles(obs)
        self.info['lane_obs'] = {self._lane_name(sd): g for sd, g in lanes.items() if self._lane_name(sd) is not None}
        if blocked_gap is None:
            return 0
        rejected[0] = f'blocked {blocked_gap:.2f}'
        own = self._own_lane_boxes(obs)
        ranked = []
        for order, side in enumerate((prefer, -prefer, 2 * prefer, -2 * prefer)):
            if abs(side) not in self.arcs:
                continue
            near = (self.left if side > 0 else self.right).get(s)
            if near == SOLID:
                rejected[side] = 'solid'
                continue
            if abs(side) == 1 and near != DASHED and not self.can_cross(side, s):
                rejected[side] = near            # 경계를 못 봤고 차로 번호·반대쪽 실선으로도 그쪽 차로를 확인 못 함
                continue
            if abs(side) == 2:
                if blocked_gap < self.two_lane_gap:
                    rejected[side] = f'x2_near {blocked_gap:.2f}'
                    continue
                if not self.can_cross(side, s):
                    rejected[side] = 'not_edge'
                    continue
            if self._beside(obs, pts, side):
                rejected[side] = 'beside'
                continue
            gaps = [g for g in (lanes[side], self.lidar_gap(pts, side, x1=self.front + 3.0)) if g is not None]
            gap = min(gaps) if gaps else 9.0
            # 변경 원호가 물체와 겹치면: 내 차로 박스만으로 겹치면 물리적으로 못 피함 → 뺌 (너무 가까움).
            # 옆 차로 물체 때문에 겹치면 빼지 않고 순위만 낮춤 (다른 쪽이 없으면 그래도 간다: bag 143209 change_path 정지)
            sweep_clear = not path_blocked(self.sweeps[side], self._bounds(obs), pts, self.min_points)
            if not sweep_clear:
                if path_blocked(self.sweeps[side], own, EMPTY_PTS, self.min_points):
                    rejected[side] = f'too_close {blocked_gap:.2f}'
                    continue
                self.info.setdefault('demoted', {})[side] = 'change_path'
            ranked.append((sweep_clear, near == DASHED, gap, order, side))
        if ranked:
            top = max(r[:2] for r in ranked)                  # 원호 빔 → 점선 확인 순으로 가장 나은 무리
            group = [r for r in ranked if r[:2] == top]
            far = max(r[2] for r in group)
            # 박스가 가장 먼(0.1 m 안) 쪽들 중 덜 옮기는 쪽, 같으면 갈림길·prefer 쪽
            return min((r for r in group if r[2] >= far - 0.1), key=lambda r: (abs(r[4]), r[3]))[4]
        return self._fallback(s, obs, pts, prefer) if self.never_stop else None

    def _target_lane_box(self, side, clear, pts, start=None):
        """옮겨 갈 차로(side)에, 변경이 끝나는 곳 + clear 안에 박스(지도)나 LiDAR 점(min_points 개)이 있는지.
        start: 변경 시작 자세 (x, y, yaw) — None 이면 지금 자세에서 변경한다고 보고 잼.
        카메라는 cam_max_range(1 m) 밖을 못 보므로 가운데 차로 앞쪽은 LiDAR(3 m)로 확인한다."""
        x0, y0, yaw0 = start if start is not None else (self.map.x, self.map.y, self.map.yaw)
        c, sn = math.cos(yaw0), math.sin(yaw0)
        reach = 2 * self.body[0] * math.sin(self.arc_length / self.body[0]) + self.body[1] + clear
        yc = side * self.w
        for o in self.map.obs:
            if o[3] < self.map.min_hits:
                continue
            dx, dy = o[0] - x0, o[1] - y0
            fx, fy = c * dx + sn * dy, -sn * dx + c * dy
            if 0 < fx < reach and abs(fy - yc) < self.corridor_half + o[2]:
                return True
        if len(pts) >= self.min_points:
            # 지금 차량 좌표 → 시작 자세 좌표
            cc, ss = math.cos(self.map.yaw - yaw0), math.sin(self.map.yaw - yaw0)
            ox, oy = self.map.x - x0, self.map.y - y0
            ox, oy = c * ox + sn * oy, -sn * ox + c * oy
            fx = ox + cc * pts[:, 0] - ss * pts[:, 1]
            fy = oy + ss * pts[:, 0] + cc * pts[:, 1]
            if start is None and self.lane_ref is not None:
                fy = fy - self._yref(pts[:, 0])
            m = (fx > self.front) & (fx < reach) & (np.abs(fy - yc) < self.corridor_half + 0.05)
            if int(m.sum()) >= self.min_points:
                return True
        return False

    def _straight(self):
        return self.lane_bend is not None and self.lane_bend < self.center_max_bend

    def _boxes_behind_us(self, obs):
        """가운데로 옮기는 중 앞에 보이는 카메라 박스가 모두 떠나온 쪽(원래 차로 쪽)에 있으면 True.
        그 박스는 원래 차로의 장애물이라 돌아가면 그 앞으로 들어간다 → 변경을 계속해야 한다.
        (12-08 bag 143424 42.3 초: 커브 끝에서 가운데로 옮기는 중 1차로 박스가 왼쪽 0.34~0.81 m 에 보였는데,
         시작 자세 기준으로는 2차로 띠에 걸려 center_abort → 1차로 박스 앞 0.9 m 로 돌아가 4 초 기어감·정지)"""
        if not len(obs):
            return False
        ahead = obs[obs[:, 1] > 0.0]
        if not len(ahead):
            return False
        yc = 0.5 * (ahead[:, 2] + ahead[:, 3])
        return bool(np.all(yc * _sign(self.change_side) < 0.0))

    def _center_change(self, s, obs, pts, now, center):
        """가장자리 차로(1·3)면 가운데로 한 칸. 직선이고, 옮길 길과 가운데 차로 앞이 비었을 때만."""
        if not center or self.lane_idx not in (1, 3) or self.state == self.CHANGING:
            return 0
        if s - self.last_change_s <= self.change_cooldown or not self._straight():
            return 0
        if s < self.center_block_until:
            return 0                     # 방금 가운데 차로 앞 박스 때문에 돌아왔음
        side = -1 if self.lane_idx == 1 else 1
        if self._reject(side, s, obs, pts) or self._target_lane_box(side, self.center_clear, pts):
            return 0
        self._request(s, side, now, kind='center')
        self.reason = 'center'
        return side

    def _fallback(self, s, obs, pts, prefer):
        """갈 곳이 없을 때 (멈추면 안 됨): 실선만 아니면 경계 불확실·옆 차로 앞쪽 물체는 감수하고,
        변경 원호가 실제로 비어 있는 쪽 중 옆 차로 물체가 가장 먼 쪽으로."""
        best, best_gap = None, -1.0
        for side in (prefer, -prefer, 2 * prefer, -2 * prefer):
            if abs(side) not in self.arcs:
                continue
            if abs(side) == 2 and not self.can_cross(side, s):
                continue
            if abs(side) == 1 and (self.left if side > 0 else self.right).get(s) == SOLID:
                continue
            if self.lane_idx is not None and not 1 <= self.lane_idx - side <= 3:
                continue    # 차로 번호로 보면 그쪽은 도로 밖 (가장자리 노란 실선을 잠깐 못 봐서 불확실로 나와도)
            if abs(side) == 1 and self.lane_idx is None and \
                    (self.left if side > 0 else self.right).get(s) == UNKNOWN and \
                    (self.right if side > 0 else self.left).get(s) == DASHED:
                continue    # 번호를 모르고 반대쪽만 점선 = 못 본 쪽이 가장자리 노란 실선(도로 밖)일 수 있음
            if path_blocked(self.sweeps[side], self._bounds(obs), pts, self.min_points):
                continue
            gap = self.cam_gap(obs, side, x1=self.front + 3.0)
            gap = 9.0 if gap is None else gap
            if gap > best_gap + 0.05:
                best, best_gap = side, gap
        if best is not None:
            self.info['fallback'] = best
        return best

    def _request(self, s, side, now, kind='avoid'):
        # 한 칸 변경 중 막히면 같은 방향 두 칸으로 늘릴 수 있는지 (경계는 아래에서 초기화되므로 지금 판단)
        self.can_upgrade = (self.two_lane and abs(side) == 1 and 2 in self.arcs and
                            self.can_cross(2 * side, s))
        self.state = self.CHANGING
        self.change_kind = kind      # 'avoid' 회피 / 'center' 가운데로 (막히면 취소하고 돌아와도 됨)
        if self.lane_idx is not None:
            self.lane_idx = int(np.clip(self.lane_idx - side, 1, 3))
        self.idx_cand = None
        self.change_side = side
        self.change_arc = self.arcs[abs(side)]
        # 두 차로는 원호가 길다 → 시간·거리 한도도 그만큼 늘림
        self.change_extra = 2 * (self.change_arc - self.arc_length)
        self.last_change_s = s
        self.change_yaw = self.map.yaw
        self.change_xy = (self.map.x, self.map.y)
        self.guard = self.guard_done = self.guard_edge = False
        self.guard_s = None
        meas = getattr(self, 'lane_meas', None)
        sign = _sign(side)
        if meas is not None:
            off = self._axle_offset(*meas)              # 지금 차로 중앙 기준 차 위치 (+ 왼쪽)
            self.change_psi0 = -meas[1]
            self.change_q0 = sign * off - abs(side) * self.w
        else:
            self.change_psi0 = 0.0
            self.change_q0 = -abs(side) * self.w
        self.retry = False
        self.path_block_since = None
        self.settled = 0
        self.changes += 1
        # 차로가 바뀌면 경계도 바뀐다 → 새로 볼 때까지 불확실
        self.left.reset()
        self.right.reset()
        return side

    def _axle_offset(self, lat, heading):
        """차선 노드 횡오차·헤딩 → 그 차로 중앙 기준 뒷바퀴 축 위치 (m, + 왼쪽). 횡오차는 차 앞 x_ref 에서
        잰 값이라 차가 틀어지면 크게 달라짐 → 경로 방향으로 축 위치로 바꿈."""
        return -(lat * math.cos(heading) - self.lat_x_ref * math.sin(heading))

    def _change_pose(self):
        """목표 차로 기준 (q, a): q = 중앙 기준 차 위치 (변경 방향 +, m), a = 차선 대비 차 방향 (변경 방향 +, rad).
        카메라(차선 노드)가 목표 차로를 잡고 있으면 그 값, 아니면 시작 자세 + 주행 거리·조향 적분."""
        sign = _sign(self.change_side)
        lane_yaw = self.change_yaw - self.change_psi0            # 지도 좌표에서 차선 방향
        dx, dy = self.map.x - self.change_xy[0], self.map.y - self.change_xy[1]
        q_odo = self.change_q0 + sign * (-math.sin(lane_yaw) * dx + math.cos(lane_yaw) * dy)
        a_odo = sign * (self.change_psi0 + self.map.yaw - self.change_yaw)
        meas = getattr(self, 'lane_meas', None)
        if meas is not None:
            q_cam = sign * self._axle_offset(*meas)
            a_cam = -sign * meas[1]
            # 차선 노드가 아직 목표를 옮기기 전(옛 차로 기준 값)이면 주행 적분과 크게 다름 → 적분 사용
            if abs(q_cam - q_odo) < 0.35:
                return q_cam, a_cam, 'camera'
        return q_odo, a_odo, 'odometry'

    def _cancel_change(self, s):
        """변경 취소 → ACTIVE 에서 바로 다시 고름. 차선 추적은 초기화하지 않는다 (12-08 2-A: 초기화하면 다시 잡을 때까지
        멈춰 섰음 — bag 133212 3.9 s·3.4 s, 141020 6 s). 대신 지금 자세로 몇 차로 건넜는지 보고 차선 노드 목표를
        지금 있는 차로로 되돌린다. 반환 (속도, 차선 노드에 보낼 상대 변경)."""
        self.state = self.ACTIVE
        self.reason = 'change_cancel'
        self.retry = True
        self.path_block_since = None
        sign, n = _sign(self.change_side), abs(self.change_side)
        q, _, _ = self._change_pose()                       # 목표 차로 중앙 기준 (변경 방향 +)
        crossed = int(np.clip(round((q + n * self.w) / self.w), 0, n))
        back = -sign * (n - crossed)
        if self.lane_idx is not None:
            self.lane_idx = int(np.clip(self.lane_idx - back, 1, 3))
        self.idx_cand = None
        self.left.reset()
        self.right.reset()
        self.info['cancel_change'] = back
        return 0.0, back

    def _change_steer(self):
        """차선 변경 중 조향 (12-08 2-A): 원호 거리 대신 목표 차로 기준 자세 (q, a) 로 정한다.
        반환: +1 = 변경 방향으로 최대 조향, -1 = 반대로, 0 = 직진(조향 0), None = 차선 노드 조향 (변경 마무리).
        - 회피·가운데: 변경 방향으로 꺾다가, 지금 반대로 최대 조향하면 목표 차로 중앙(q=0)에 나란히 설 수 있는 순간
          (q + R(1 - cos a) ≥ 0) 반대 조향. 나란해지면(a ≤ 0.05) 차선 노드 조향으로 정렬 → 횡오차가 settle 되면 끝.
          예전엔 원호 두 개를 주행 거리로 재서 끊어 차로 중앙에 오기 전에 조향이 바뀌었다 (bag 143424).
        - 갈림길(fork): S 자 없이 한 방향. fork_max_heading 까지 꺾고 그다음은 직진 유지, 목표 차로 근처(q ≥ -0.15)에
          오면 차선 노드 조향 (bag 143424 77~78 초: 횡오차 +0.5 인데 두 번째 원호가 반대로 꺾어 B 로 감).
        - 둘 다: 목표 차로 밖(노란 실선)으로 나갈 것 같으면(q + R(1 - cos a) ≥ 차로 폭/2 - edge_margin) 반대 조향 + 감속
          (12-08 bag 133212: 10° 틀어진 채 변경 시작 → 62° 까지 꺾여 노란 실선 밖으로)."""
        if self.guard_done:
            return None
        if self.guard and self.last_s is not None:
            if getattr(self, 'guard_s', None) is None:
                self.guard_s = self.last_s
            elif self.last_s - self.guard_s > self.guard_max_dist:
                self.guard_done = True       # 반대 조향을 충분히 했음 → 차선 조향으로 (커브에서 각도 기준이 안 맞음)
                self.info['guard_timeout'] = True
                return None
        q, a, src = self._change_pose()
        self.info['edge'] = (round(q, 2), round(a, 2), src)
        reach = q + (self.body[0] * (1 - math.cos(a)) if a > 0 else 0.0)
        if not self.guard and reach >= 0.5 * self.w - self.edge_margin:
            self.guard = self.guard_edge = True
            self.info['edge_guard'] = True
        if not self.guard:
            if self.change_kind == 'fork':
                if q >= -0.15:
                    self.guard_done = True
                    return None
                return 1 if a < self.fork_max_heading else 0
            if reach < 0.0 and a < self.change_max_heading:
                return 1
            self.guard = True             # 착지 시점: 반대 조향 시작
        if a <= 0.05:
            self.guard_done = True       # 나란해짐 → 차선 조향으로
            return None
        return -1

    def _fork_change(self, s, obs, pts, now):
        """갈림길 방향 바깥 차선으로. 반환: -1/0/+1."""
        side = self.fork_side if s < self.fork_until else 0
        if not side or s - self.last_change_s <= self.change_cooldown or self.state == self.CHANGING:
            return 0
        if self.can_cross(side, s) and not self.change_blocker(obs, pts, side):
            state = self.state
            self._request(s, side, now, kind='fork')
            if state == self.IDLE:
                self.state = self.IDLE   # 장애물 회피가 아닌 갈림길 이동은 활성화하지 않음
            self.reason = 'fork'
            return side
        return 0

    # ----- 메인 -----
    def step(self, s, pts, left, right, v_lane, allowed=True, course_known=False, cam_obs=None,
             lat=None, lane_ok=True, steer=0.0, cone_active=False, left_tracked=True,
             right_tracked=True, now=None, scan_fresh=True, lane_path=None, center=False, heading=None):
        """pts: LiDAR (N,2). cam_obs: 카메라 fixed_obstacle 바닥 자국 (M,3) [x, y_right, y_left]
        (None = 카메라 없음 → lidar_fallback 이면 예전처럼 LiDAR 로 판단).
        left/right: 경계가 점선인지 (bool). *_tracked: 그 경계를 이번 프레임에 추적했는지.
        lat: 횡오차 (차선 변경 완료 확인, 가장자리 보호). heading: 차선 경로 방향 (lat 와 같은 x_ref, rad). cone_active: 라바콘 미션 활성 → 양보.
        lane_path: /lane/path (N,2, 차량 좌표). 있으면 차로 띠를 경로를 따라 휘게 잡는다 (lane_frame).
        center: 가운데 차로 기본 (3차선 장애물 구간).
        반환: (speed or None, lane_change -1/0/+1)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts):
            # 차체 안쪽 LiDAR 점 = 자기 차 (LiDAR 바로 뒤 9 cm 등) → 버림. 변경 원호가 차체를 포함해서
            # 이 점 4 개만 있어도 매번 change_path_blocked 로 멈췄다 (12-07 bag 142915, 64.1 초)
            body = ((pts[:, 0] > -self.body[2] - 0.05) & (pts[:, 0] < self.front - 0.02) &
                    (np.abs(pts[:, 1]) < self.corridor_half + 0.03))
            pts = pts[~body]
        now = time.monotonic() if now is None else now
        self.planned_steer = None
        self.lane_meas = (lat, heading) if lat is not None and heading is not None and lane_ok else None
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.last_s = s
        self.map.move(ds, steer)
        self.left.update(s, left_tracked, left)
        self.right.update(s, right_tracked, right)
        self.info = {'left': self.left.get(s), 'right': self.right.get(s)}
        # 변경 중에는 차선 경로가 이미 옮겨 갈 차로를 가리켜 띠가 엉뚱한 차로로 간다 (두 칸이면 0.6 m 제한에 걸려 사이 차로)
        # → 변경 중에는 차 앞 직선 띠. 변경 원호 검사는 어차피 차량 좌표
        self.lane_ref = lane_reference(lane_path) if (self.lane_frame and lane_ok and
                                                      self.state != self.CHANGING) else None
        self.lane_bend = None
        if lane_path is not None and lane_ok:
            p = np.asarray(lane_path, np.float64).reshape(-1, 2)
            p = p[p[:, 0] <= 1.2]
            if len(p):
                self.lane_bend = float(np.abs(p[:, 1]).max())
        if not allowed or cone_active:
            self.lane_idx = self.idx_cand = None
            self.state = self.IDLE
            self.retry = False
            self.lidar_hold = False
            self.reason = 'cone' if cone_active else 'stage'
            return None, 0

        camera = self.camera = cam_obs is not None
        if camera:
            if len(cam_obs):
                self.cam_seen_t = now
            elif self.reason == 'no_path' and self.cam_seen_t is not None and \
                    now - self.cam_seen_t > self.stale_clear_sec:
                # 서서 기다리는데 카메라에 장애물이 안 보임 = 치워졌거나 기억이 틀어짐
                # (서 있으면 주행 거리가 안 늘어 거리로는 기억이 안 지워짐)
                self.map.reset()
                self.reason = 'stale_clear'
            self.map.add(refine_with_lidar(cam_obs, pts))
            obs = self.map.bounds()
        else:
            obs = np.zeros((0, 4))
        self.info['obs'] = len(obs)
        armed = s < self.armed_until or not self.require_yolo or course_known
        lidar_front = self.lidar_gap(pts)
        if camera:
            # 앞면이 범퍼보다 뒤인 박스는 이미 차 옆에 있는 것 (부딪혔다면 앞면이 범퍼 앞). 막힘으로 세면 서서
            # 영영 안 지나감 (12-08 bag 141020 108 초: 지나친 박스가 앞막힘 -0.00 ~ -0.06 → no_path 로 끝까지 정지)
            blocked_gap = self.cam_gap(obs, 0, x0=self.front - 0.05, x1=self.front + self.check_dist,
                                       near_min=self.front - 0.05)
        else:
            blocked_gap = lidar_front if self.lidar_fallback else None
        # 분류 안 된 물체라도 바로 앞이면 안전 정지 대상
        if scan_fresh:
            self.lidar_hold = lidar_front is not None and lidar_front < self.stop_gap
        danger = self.lidar_hold
        self.info.update(blocked=blocked_gap, lidar_front=lidar_front)

        if self.cam_gap(obs, 0, x0=-0.1, x1=self.front + 1.3) is not None or \
                any(self.cam_gap(obs, sd) is not None for sd in (-1, 1)) or \
                (lidar_front is not None and lidar_front < 1.0):
            self.last_seen_s = s

        self._update_lane_idx(s)
        self.info['lane_idx'] = self.lane_idx
        change = 0
        if self.state == self.IDLE:
            if (armed and blocked_gap is not None) or danger:
                self.state = self.ACTIVE
                self.last_seen_s = s
                self.reason = 'camera' if blocked_gap is not None and camera else \
                    ('lidar' if blocked_gap is not None else 'lidar_safety')
            else:
                change = self._center_change(s, obs, pts, now, center)
                if not change:
                    return None, self._fork_change(s, obs, pts, now)

        if self.state == self.CHANGING:
            if lat is not None and abs(lat) < self.settle_lat:
                self.settled += 1
            else:
                self.settled = 0
            if self.settled >= self.settle_frames and self.guard_done:
                self.state = self.ACTIVE
                self.reason = 'change_done'
            elif (self.guard_done or s - self.last_change_s >= 2 * self.change_arc) and blocked_gap is not None:
                # 원호는 다 돌았는데 차선 정렬 전에 지금 차로 앞에 박스 → 변경을 마친 것으로 보고 다시 판단(피하기·정지)
                self.state = self.ACTIVE
                self.reason = 'change_done_blocked'
            # 시간·거리·진행 멈춤으로 변경을 끊지 않는다: 차선을 다시 잡아 정렬될 때까지 변경을 계속한다.
            # (12-08 bag 141020: avoid_speed 0.3 에서 4 초 한도로 6 번 모두 끊겨 반대로 꺾으며 와리가리,
            #  끊긴 뒤 차선 재획득까지 속도 0 으로 6 초 정지)
        if self.retry and (not lane_ok or lat is None) and \
                (blocked_gap is None or blocked_gap >= self.no_path_creep_gap):
            # 앞 박스가 가까우면(no_path_creep_gap 안) 차선 재획득으로 가지 않고 아래 no_path 판단(정지·3 초 뒤 재선택)으로.
            # 12-08 bag 182950 78.9~82.2 초: no_path ↔ reacquire_lane 이 번갈아 나오며 0.3 m/s 로 박스까지 0.29 → −0.04 m 다가감
            self.reason = 'reacquire_lane'     # 서지 않고 천천히 가며 차선을 다시 잡음
            return (min(v_lane, self.avoid_speed) if lane_ok and v_lane > 0 else 0.0), 0
        if self.state == self.ACTIVE and (self.retry or s - self.last_change_s > self.change_cooldown):
            side = self.choose(s, obs, pts, blocked_gap)
            if self.retry and danger:
                self.reason = 'lidar_safety'
                return 0.0, 0
            if side:
                self.stuck_since = None
                change = self._request(s, side, now)
                self.reason = (f'change {"left" if side > 0 else "right"}{" x2" if abs(side) == 2 else ""}'
                               f'{" (fallback)" if self.info.get("fallback") else ""}')
            elif side is None:
                self.reason = 'no_path'
                # 한번 서면 입력이 그대로라 같은 판단만 반복 → 영영 정지. 일정 시간 서 있으면 장애물 기억과
                # 경계(점선/실선) 판단을 지우고 지금 보이는 것만으로 다시 고름 (진짜 박스면 바로 다시 보임)
                if self.stuck_since is None:
                    self.stuck_since = now
                elif now - self.stuck_since > self.stuck_reset_sec:
                    self.map.reset()
                    self.left.reset()
                    self.right.reset()
                    self.stuck_since = now
                    self.reason = 'no_path_reset'
            if not change and blocked_gap is None:
                change = self._center_change(s, obs, pts, now, center) or self._fork_change(s, obs, pts, now)

        if self.state == self.ACTIVE and s - self.last_seen_s > self.exit_distance and \
                s - self.last_change_s > self.change_cooldown:
            self.state = self.IDLE
            self.retry = False
            self.reason = 'exit'
            return None, change

        # 속도: 경로 유효성 확인
        if not lane_ok:
            self.reason = 'lane_stale'
            return 0.0, change
        if v_lane <= 0.0:
            self.info['lane_zero'] = True   # lane 이 차선을 놓쳐서 0 → 경로 확인 없이 강제로 올리지 않음
            return 0.0, change
        if self.state == self.CHANGING:
            progress = max(0.0, s - self.last_change_s)
            if self.change_kind == 'center' and progress < self.change_arc and \
                    not self._boxes_behind_us(obs) and \
                    self._target_lane_box(self.change_side, self.center_clear, pts,
                                          (*self.change_xy, self.change_yaw)):
                # 가운데로 가는 중 가운데 차로 앞에 박스가 새로 보임 (카메라 2 m 밖이라 시작 때는 안 보였음).
                # 끝까지 가면 박스 바로 뒤(0.5 m)에 도착해 다시 피할 거리가 없어 갇힌다 (시뮬 seed 8).
                # 피할 필요가 없던 이동이므로 원래 차로로 돌아간다
                side = self.change_side
                if self.lane_idx is not None:
                    self.lane_idx = int(np.clip(self.lane_idx + side, 1, 3))
                self.state = self.ACTIVE
                self.reason = 'center_abort'
                self.center_block_until = s + self.center_block_dist
                self.last_change_s = s
                self.last_seen_s = s
                self.left.reset()
                self.right.reset()
                return min(v_lane, self.avoid_speed), change - side
            if progress < 2 * self.change_arc:
                # 후보를 검사했던 축을 유지한다. 회전할 때마다 박스의 바운딩 박스가
                # 부풀어 이미 검사한 경로를 중간에서 막지 않도록 한다.
                heading = self.map.yaw - self.change_yaw
                sweep = change_sweep(self.change_arc, _sign(self.change_side), *self.body, progress, heading)
                c, sn = math.cos(heading), math.sin(heading)
                plan_pts = pts @ np.array([[c, sn], [-sn, c]])
                plan_obs = self.map.bounds(self.change_yaw) if camera else obs
                if path_blocked(sweep, plan_obs, plan_pts, self.min_points):
                    # 변경을 시작한 뒤 옮겨 갈 차로 앞에 물체가 새로 보임 (엇갈린 박스, 12-07 bag 141204).
                    # 아직 첫 원호 중이면 같은 원호를 더 길게 이어 두 칸 변경으로 → 경로가 비면 멈추지 않고 계속
                    sweep2 = None
                    if getattr(self, 'can_upgrade', False) and progress < self.change_arc:
                        sweep2 = change_sweep(self.arcs[2], _sign(self.change_side), *self.body, progress, heading)
                    if sweep2 is not None and not path_blocked(sweep2, plan_obs, plan_pts, self.min_points):
                        sign = _sign(self.change_side)
                        self.change_side = 2 * sign
                        self.change_arc = self.arcs[2]
                        self.change_extra = 2 * (self.change_arc - self.arc_length)
                        self.can_upgrade = False
                        self.changes += 1
                        self.reason = 'change_upgrade_x2'
                        if self.lane_idx is not None:
                            self.lane_idx = int(np.clip(self.lane_idx - sign, 1, 3))
                        change = sign          # 차선 노드에 한 칸 더 옮기라고 알림
                    else:
                        poses = change_poses(self.change_arc, _sign(self.change_side), self.body[0],
                                             progress, heading)
                        near = np.r_[sweep_travel(self.change_arc, progress), 2 * self.change_arc] < \
                            self.imminent_dist
                        if body_hits([p[near] for p in poses], self.body[1], self.body[2], self.body[3] - 0.02,
                                     plan_obs, plan_pts, self.min_points):
                            self.reason = 'change_path_blocked'   # 바로 앞 원호에 물체 → 정지
                            if self.path_block_since is None:
                                self.path_block_since = now
                            elif now - self.path_block_since >= self.path_block_seconds:
                                # 원호 바로 앞 물체가 안 비키면 영영 서 있게 됨 → 변경을 그만두고 지금 자리에서 다시 고름
                                # (시간·거리 한도는 뺐고 이 경우만 남김)
                                return self._cancel_change(s)
                            return 0.0, change
                        self.path_block_since = None
                        # 더 앞(옮겨 갈 차로 앞쪽) 박스: 서지 않고 변경을 마친 뒤 다시 고른다
                        self.reason = 'change_continue'
                        self.info['far_blocked'] = True

        if self.state == self.CHANGING:
            mode = self._change_steer()
            if mode is not None:
                self.planned_steer = mode * _sign(self.change_side) * self.arc_steer
                if self.guard_edge and mode < 0:
                    self.reason = 'edge_guard'
        # 차선 변경 중에는 차가 장애물에서 비켜 가는 중이라 정지 거리의 절반까지 허용 (멈춰 버리는 것 방지)
        limit = self.stop_gap * (0.5 if self.state == self.CHANGING else 1.0)
        if (danger and not scan_fresh) or (lidar_front is not None and lidar_front < limit):
            self.reason = 'lidar_safety'
            return 0.0, change
        if self.state == self.ACTIVE and blocked_gap is not None and not change:
            # 후보가 모두 막히면 정지. 단 앞 박스가 아직 no_path_creep_gap 보다 멀면 서행으로 다가간다:
            # 차로 띠를 차선 따라 잡으면 박스를 일찍(1.6 m) 보는데, 그때는 옆 차로 박스가 아직 차 옆에 있어
            # 두 칸 변경 원호가 막힌다. 거기서 서 버리면 그 박스가 영영 안 지나가서 계속 no_path (12-07 bag 140237).
            no_path_stop = self.reason in ('no_path', 'no_path_reset') and (self.no_path_creep_gap <= 0 or
                                                        blocked_gap < self.no_path_creep_gap)
            self.info['creep'] = self.reason == 'no_path' and not no_path_stop
            return (0.0 if self.retry or no_path_stop or blocked_gap < self.stop_gap
                    else min(v_lane, self.avoid_speed * 0.5)), change
        if self.state == self.CHANGING and self.guard_edge and not self.guard_done:
            return min(v_lane, self.avoid_speed * 0.6), change   # 가장자리 보호로 반대 조향 중 감속 (옆으로 덜 감)
        return min(v_lane, self.avoid_speed), change
