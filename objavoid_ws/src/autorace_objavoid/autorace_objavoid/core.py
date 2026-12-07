"""고정장애물 회피 (교수님 규칙 6번). ROS 무관.

카메라가 주 센서, LiDAR 는 보조 (12-03 진단 5절)
  - 카메라: YOLO `fixed_obstacle` 박스의 아래 가장자리(바닥 접점)를 바닥 좌표로 → 물체마다 위치·폭.
    cone / parking_obstacle 은 이 미션 대상이 아니다 (각자 미션이 씀).
  - 물체 지도(ObstacleMap): 바퀴 거리 + 조향으로 자기 위치를 적분해서 본 물체를 기억한다.
    카메라는 차 바로 옆을 못 보므로, 지나가는 장애물을 기억해야 옆 차선 판단이 된다.
  - LiDAR: (1) 카메라 물체 근처 점으로 앞면 거리 보정 (2) 차 바로 옆(카메라 사각) 차로 점유 확인
          (3) 분류 안 된 물체라도 바로 앞이 막히면 안전 정지. LiDAR 만으로 회피 경로를 정하지는 않는다.

경로 선택: 지금 차로 / 왼쪽 / 오른쪽 후보마다
  - 넘어야 하는 경계가 점선인지 (실선·인식 불확실은 못 넘음. 잠깐 가려진 것은 직전 상태를 boundary_hold 동안 사용)
  - 그 차로의 장애물 여유 거리
  를 보고 비용(변경 횟수 + 가까운 장애물 + 갈림길 방향)이 가장 작은 후보를 고른다.

회피 시 검사한 두 원호의 조향을 엔코더 거리로 실행하고, 도착 후 lane 조향으로 정렬한다.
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
                 boundary_hold=0.8, settle_lat=0.08, settle_frames=5, change_timeout=1.6,
                 change_cost=1.0, clear_cost=0.3, fork_bonus=0.5, wheelbase=0.26,
                 obstacle_map=None, lidar_fallback=True, change_seconds=4.0, stall_seconds=1.0,
                 turn_radius=0.80, car_front=0.33, car_rear=0.08, two_lane=True, never_stop=True,
                 lane_frame=True, no_path_creep_gap=1.0):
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
        self.change_timeout = change_timeout
        self.change_seconds = change_seconds
        self.stall_seconds = stall_seconds
        self.arc_length = turn_radius * math.acos(1 - lane_width / (2 * turn_radius))
        # 두 차로 변경 (3차선 가장자리에서 옆 두 차로가 다 막혔을 때 반대편 끝 차로로): 원호 하나가 차로 폭만큼 옆으로
        self.two_lane = two_lane and lane_width < turn_radius * 2
        self.never_stop = never_stop
        self.lane_frame = lane_frame
        self.no_path_creep_gap = no_path_creep_gap
        self.lane_ref = None         # 차로 판단 기준선 (lane_reference). None = 차 앞 직선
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
        self.change_cost = change_cost
        self.clear_cost = clear_cost
        self.fork_bonus = fork_bonus
        self.lidar_fallback = lidar_fallback
        self.map = obstacle_map or ObstacleMap(wheelbase)
        self.left = Boundary(boundary_hold)
        self.right = Boundary(boundary_hold)
        self.state = self.IDLE
        self.armed_until = -1e9      # YOLO fixed_obstacle 로 무장된 거리 범위
        self.last_change_s = -1e9
        self.last_seen_s = -1e9
        self.change_side = 0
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

    def cam_gap(self, obs, side, x0=None, x1=None):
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
        if abs(side) == 2:
            # 두 차로: 반대쪽이 실선(= 3차선 가장자리 차로)일 때만 그쪽에 두 차로가 있다고 봄
            far = (self.right if side > 0 else self.left).get(s)
            return far == SOLID and self.can_cross(_sign(side), s)
        state = (self.left if side > 0 else self.right).get(s)
        if state == UNKNOWN and (self.right if side > 0 else self.left).get(s) == SOLID:
            state = DASHED   # 3차선: 반대쪽이 실선(가장자리 차로)이면 이쪽은 점선
        return state == DASHED or not self.require_dashed

    # ----- 경로 선택 -----
    def choose(self, s, obs, pts, blocked_gap):
        """후보 차로 비용 비교 → -1/0/+1 또는 None (갈 곳 없음). 탈락 이유는 info['rejected']."""
        fork = self.fork_side if s < self.fork_until else 0
        prefer = fork or self.prefer
        best, best_cost, rejected = None, 1e9, {}
        cands = (0, prefer, -prefer) + ((2 * prefer, -2 * prefer) if self.two_lane else ())
        for side in cands:
            if side == 0:
                if blocked_gap is not None:
                    rejected[0] = f'blocked {blocked_gap:.2f}'
                    continue
                cost = 0.0
            else:
                if abs(side) == 2 and not (rejected.get(_sign(side)) in ('occupied', 'change_path')):
                    continue        # 두 차로는 바로 옆 차로가 막혔을 때만 (넘을 수 있는데 물체 때문에)
                if not self.can_cross(side, s):
                    rejected[side] = (self.left if side > 0 else self.right).get(s) if abs(side) == 1 \
                        else 'not_edge'
                    continue
                blocker = self.change_blocker(obs, pts, side)
                if blocker:
                    rejected[side] = blocker
                    continue
                gap = self.cam_gap(obs, side, x1=self.front + 3.0)
                cost = self.change_cost * abs(side)
                if gap is not None:
                    cost += self.clear_cost / max(0.1, gap)   # 옆 차로 더 앞에 장애물이 가까우면 불리
                if fork and _sign(side) == fork:
                    cost -= self.fork_bonus
            if cost < best_cost:
                best, best_cost = side, cost
        self.info['rejected'] = rejected
        if best is None and self.never_stop:
            best = self._fallback(s, obs, pts, prefer)
        return best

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
            if path_blocked(self.sweeps[side], self._bounds(obs), pts, self.min_points):
                continue
            gap = self.cam_gap(obs, side, x1=self.front + 3.0)
            gap = 9.0 if gap is None else gap
            if gap > best_gap + 0.05:
                best, best_gap = side, gap
        if best is not None:
            self.info['fallback'] = best
        return best

    def _request(self, s, side, now):
        # 한 칸 변경 중 막히면 같은 방향 두 칸으로 늘릴 수 있는지 (경계는 아래에서 초기화되므로 지금 판단)
        self.can_upgrade = (self.two_lane and abs(side) == 1 and 2 in self.arcs and
                            self.can_cross(2 * side, s))
        self.state = self.CHANGING
        self.change_side = side
        self.change_arc = self.arcs[abs(side)]
        # 두 차로는 원호가 길다 → 시간·거리 한도도 그만큼 늘림
        self.change_extra = 2 * (self.change_arc - self.arc_length)
        self.last_change_s = s
        self.change_yaw = self.map.yaw
        self.change_started = self.progress_time = now
        self.progress_s = s
        self.retry = False
        self.settled = 0
        self.changes += 1
        # 차로가 바뀌면 경계도 바뀐다 → 새로 볼 때까지 불확실
        self.left.reset()
        self.right.reset()
        return side

    def _fork_change(self, s, obs, pts, now):
        """갈림길 방향 바깥 차선으로. 반환: -1/0/+1."""
        side = self.fork_side if s < self.fork_until else 0
        if not side or s - self.last_change_s <= self.change_cooldown or self.state == self.CHANGING:
            return 0
        if self.can_cross(side, s) and not self.change_blocker(obs, pts, side):
            state = self.state
            self._request(s, side, now)
            if state == self.IDLE:
                self.state = self.IDLE   # 장애물 회피가 아닌 갈림길 이동은 활성화하지 않음
            self.reason = 'fork'
            return side
        return 0

    # ----- 메인 -----
    def step(self, s, pts, left, right, v_lane, allowed=True, course_known=False, cam_obs=None,
             lat=None, lane_ok=True, steer=0.0, cone_active=False, left_tracked=True,
             right_tracked=True, now=None, scan_fresh=True, lane_path=None):
        """pts: LiDAR (N,2). cam_obs: 카메라 fixed_obstacle 바닥 자국 (M,3) [x, y_right, y_left]
        (None = 카메라 없음 → lidar_fallback 이면 예전처럼 LiDAR 로 판단).
        left/right: 경계가 점선인지 (bool). *_tracked: 그 경계를 이번 프레임에 추적했는지.
        lat: 횡오차 (차선 변경 완료 확인). cone_active: 라바콘 미션 활성 → 양보.
        lane_path: /lane/path (N,2, 차량 좌표). 있으면 차로 띠를 경로를 따라 휘게 잡는다 (lane_frame).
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
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.last_s = s
        self.map.move(ds, steer)
        self.left.update(s, left_tracked, left)
        self.right.update(s, right_tracked, right)
        self.info = {'left': self.left.get(s), 'right': self.right.get(s)}
        self.lane_ref = lane_reference(lane_path) if (self.lane_frame and lane_ok) else None
        if not allowed or cone_active:
            self.state = self.IDLE
            self.retry = False
            self.lidar_hold = False
            self.reason = 'cone' if cone_active else 'stage'
            return None, 0

        camera = self.camera = cam_obs is not None
        if camera:
            self.map.add(refine_with_lidar(cam_obs, pts))
            obs = self.map.bounds()
        else:
            obs = np.zeros((0, 4))
        self.info['obs'] = len(obs)
        armed = s < self.armed_until or not self.require_yolo or course_known
        lidar_front = self.lidar_gap(pts)
        if camera:
            blocked_gap = self.cam_gap(obs, 0, x0=self.front - 0.05, x1=self.front + self.check_dist)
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

        if self.state == self.IDLE:
            if (armed and blocked_gap is not None) or danger:
                self.state = self.ACTIVE
                self.last_seen_s = s
                self.reason = 'camera' if blocked_gap is not None and camera else \
                    ('lidar' if blocked_gap is not None else 'lidar_safety')
            else:
                return None, self._fork_change(s, obs, pts, now)

        change = 0
        if self.state == self.CHANGING:
            if s - self.progress_s >= 0.02:
                self.progress_s, self.progress_time = s, now
            if lat is not None and abs(lat) < self.settle_lat:
                self.settled += 1
            else:
                self.settled = 0
            if self.settled >= self.settle_frames and s - self.last_change_s >= 2 * self.change_arc:
                self.state = self.ACTIVE
                self.reason = 'change_done'
            elif (now - self.progress_time >= self.stall_seconds or
                  now - self.change_started >= self.change_seconds * (1 + self.change_extra / max(
                      1e-6, 2 * self.arc_length)) or
                  s - self.last_change_s > self.change_timeout + self.change_extra):
                self.state = self.ACTIVE
                self.reason = 'change_timeout'
                self.retry = True
                self.left.reset()
                self.right.reset()
                self.info['cancel_change'] = True
                return 0.0, 0
        if self.retry and (not lane_ok or lat is None):
            self.reason = 'reacquire_lane'
            return 0.0, 0
        if self.state == self.ACTIVE and (self.retry or s - self.last_change_s > self.change_cooldown):
            side = self.choose(s, obs, pts, blocked_gap)
            if self.retry and danger:
                self.reason = 'lidar_safety'
                return 0.0, 0
            if side:
                change = self._request(s, side, now)
                self.reason = (f'change {"left" if side > 0 else "right"}{" x2" if abs(side) == 2 else ""}'
                               f'{" (fallback)" if self.info.get("fallback") else ""}')
            elif side is None:
                self.reason = 'no_path'
            if not change and blocked_gap is None:
                change = self._fork_change(s, obs, pts, now)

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
                        change = sign          # 차선 노드에 한 칸 더 옮기라고 알림
                    else:
                        self.reason = 'change_path_blocked'
                        return 0.0, change
                direction = _sign(self.change_side) * (1 if progress < self.change_arc else -1)
                self.planned_steer = direction * self.arc_steer
        # 차선 변경 중에는 차가 장애물에서 비켜 가는 중이라 정지 거리의 절반까지 허용 (멈춰 버리는 것 방지)
        limit = self.stop_gap * (0.5 if self.state == self.CHANGING else 1.0)
        if (danger and not scan_fresh) or (lidar_front is not None and lidar_front < limit):
            self.reason = 'lidar_safety'
            return 0.0, change
        if self.state == self.ACTIVE and blocked_gap is not None and not change:
            # 후보가 모두 막히면 정지. 단 앞 박스가 아직 no_path_creep_gap 보다 멀면 서행으로 다가간다:
            # 차로 띠를 차선 따라 잡으면 박스를 일찍(1.6 m) 보는데, 그때는 옆 차로 박스가 아직 차 옆에 있어
            # 두 칸 변경 원호가 막힌다. 거기서 서 버리면 그 박스가 영영 안 지나가서 계속 no_path (12-07 bag 140237).
            no_path_stop = self.reason == 'no_path' and (self.no_path_creep_gap <= 0 or
                                                        blocked_gap < self.no_path_creep_gap)
            self.info['creep'] = self.reason == 'no_path' and not no_path_stop
            return (0.0 if self.retry or no_path_stop or blocked_gap < self.stop_gap
                    else min(v_lane, self.avoid_speed * 0.5)), change
        return min(v_lane, self.avoid_speed), change
