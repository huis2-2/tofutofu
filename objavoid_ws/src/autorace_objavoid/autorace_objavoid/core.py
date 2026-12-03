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

차선 변경은 lane_node 에 /lane/change (+1 왼쪽 / -1 오른쪽) → 조향은 lane Pure Pursuit 가 담당.
요청 후 CHANGING: 횡오차가 settle_lat 안으로 settle_frames 동안 들어오면 완료, change_timeout 거리 안에 안 되면 실패로 보고 다시 계획.

갈림길(교수님 규칙 7번): A/B 표지를 읽으면 fork_distance 동안 그 방향 바깥 차선으로 차선 변경,
장애물 회피도 그 방향을 우선한다.
"""

import math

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


def boxes_to_footprints(dets, cls_idx, width, height, ground, min_conf=0.3, max_range=2.0):
    """/yolo/detections [cls, conf, x1, y1, x2, y2]*N (정규화) → 바닥 자국 (M,3) [x, y_right, y_left].

    박스 아래 가장자리의 왼쪽·가운데·오른쪽 픽셀을 바닥으로 투영. x = 가운데 점(앞면), y 는 양 끝.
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


class ObstacleMap:
    """카메라 장애물을 세계 좌표로 기억 (출발 = 처음 본 시점). 자기 위치는 거리 + 조향 적분."""

    def __init__(self, wheelbase=0.26, assoc_dist=0.2, blend=0.4, behind=0.6, forget_dist=2.5,
                 min_hits=2):
        self.L = wheelbase
        self.assoc_dist = assoc_dist
        self.blend = blend
        self.behind = behind
        self.forget_dist = forget_dist
        self.min_hits = min_hits
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = 0.0
        self.odo = 0.0
        self.obs = []   # [wx, wy_center, half_width, hits, last_odo]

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

    def _to_vehicle(self, wx, wy):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = wx - self.x, wy - self.y
        return c * dx + s * dy, -s * dx + c * dy

    def add(self, footprints):
        for x, y0, y1 in np.asarray(footprints, np.float64).reshape(-1, 3):
            wx, wy = self._to_world(x, 0.5 * (y0 + y1))
            half = 0.5 * (y1 - y0)
            best, bd = None, self.assoc_dist
            for o in self.obs:
                d = math.hypot(o[0] - wx, o[1] - wy)
                if d < bd:
                    best, bd = o, d
            if best is None:
                self.obs.append([wx, wy, half, 1, self.odo])
            else:
                best[0] += self.blend * (wx - best[0])
                best[1] += self.blend * (wy - best[1])
                best[2] = max(best[2], half)
                best[3] += 1
                best[4] = self.odo

    def vehicle(self):
        """지난 물체 정리 후 차량 좌표 (N,3) [x, y_right, y_left] (min_hits 이상 본 것만)."""
        keep, out = [], []
        for o in self.obs:
            vx, vy = self._to_vehicle(o[0], o[1])
            if vx < -self.behind or self.odo - o[4] > self.forget_dist:
                continue
            keep.append(o)
            if o[3] >= self.min_hits:
                out.append((vx, vy - o[2], vy + o[2]))
        self.obs = keep
        return np.array(out) if out else np.zeros((0, 3))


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

    def __init__(self, lane_width=0.50, front=0.26, check_dist=0.9, side_extra=0.35,
                 corridor_half=0.17, min_points=4, change_cooldown=0.6, exit_distance=0.8,
                 avoid_speed=0.5, require_dashed=True, prefer=1, active_timeout_dist=2.5,
                 require_yolo=True, fork_distance=3.0, stop_gap=0.25, side_near=0.35,
                 boundary_hold=0.8, settle_lat=0.08, settle_frames=5, change_timeout=1.2,
                 change_cost=1.0, clear_cost=0.3, fork_bonus=0.5, wheelbase=0.26,
                 obstacle_map=None, lidar_fallback=True):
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

    def cam_gap(self, obs, side, x0=None, x1=None):
        """side 차로(0 지금, ±1 옆)에서 가장 가까운 카메라 장애물까지 앞 범퍼 기준 거리 (없으면 None)."""
        if not len(obs):
            return None
        y0, y1 = self._corridor(side)
        x0 = self.front - 0.3 if x0 is None else x0
        x1 = self.front + self.check_dist + (self.side_extra if side else 0.0) if x1 is None else x1
        m = (obs[:, 2] > y0) & (obs[:, 1] < y1) & (obs[:, 0] > x0) & (obs[:, 0] < x1)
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
        near = count_box(pts, -0.1, x1, y0 - 0.05, y1 + 0.05)
        return near < self.min_points

    def can_cross(self, side, s):
        state = (self.left if side > 0 else self.right).get(s)
        return state == DASHED or not self.require_dashed

    # ----- 경로 선택 -----
    def choose(self, s, obs, pts, blocked_gap):
        """후보 차로 비용 비교 → -1/0/+1 또는 None (갈 곳 없음). 탈락 이유는 info['rejected']."""
        fork = self.fork_side if s < self.fork_until else 0
        prefer = fork or self.prefer
        best, best_cost, rejected = None, 1e9, {}
        for side in (0, prefer, -prefer):
            if side == 0:
                if blocked_gap is not None:
                    rejected[0] = f'blocked {blocked_gap:.2f}'
                    continue
                cost = 0.0
            else:
                if not self.can_cross(side, s):
                    rejected[side] = (self.left if side > 0 else self.right).get(s)
                    continue
                if not self.side_free(obs, pts, side, self.camera):
                    rejected[side] = 'occupied'
                    continue
                gap = self.cam_gap(obs, side, x1=self.front + 3.0)
                cost = self.change_cost
                if gap is not None:
                    cost += self.clear_cost / max(0.1, gap)   # 옆 차로 더 앞에 장애물이 가까우면 불리
                if fork and side == fork:
                    cost -= self.fork_bonus
            if cost < best_cost:
                best, best_cost = side, cost
        self.info['rejected'] = rejected
        return best

    def _request(self, s, side):
        self.state = self.CHANGING
        self.change_side = side
        self.last_change_s = s
        self.settled = 0
        self.changes += 1
        # 차로가 바뀌면 경계도 바뀐다 → 새로 볼 때까지 불확실
        self.left.reset()
        self.right.reset()
        return side

    def _fork_change(self, s, obs, pts):
        """갈림길 방향 바깥 차선으로. 반환: -1/0/+1."""
        side = self.fork_side if s < self.fork_until else 0
        if not side or s - self.last_change_s <= self.change_cooldown or self.state == self.CHANGING:
            return 0
        if self.can_cross(side, s) and self.side_free(obs, pts, side, self.camera):
            state = self.state
            self._request(s, side)
            if state == self.IDLE:
                self.state = self.IDLE   # 장애물 회피가 아닌 갈림길 이동은 활성화하지 않음
            self.reason = 'fork'
            return side
        return 0

    # ----- 메인 -----
    def step(self, s, pts, left, right, v_lane, allowed=True, course_known=False, cam_obs=None,
             lat=None, lane_ok=True, steer=0.0, cone_active=False, left_tracked=True,
             right_tracked=True):
        """pts: LiDAR (N,2). cam_obs: 카메라 fixed_obstacle 바닥 자국 (M,3) [x, y_right, y_left]
        (None = 카메라 없음 → lidar_fallback 이면 예전처럼 LiDAR 로 판단).
        left/right: 경계가 점선인지 (bool). *_tracked: 그 경계를 이번 프레임에 추적했는지.
        lat: 횡오차 (차선 변경 완료 확인). cone_active: 라바콘 미션 활성 → 양보.
        반환: (speed or None, lane_change -1/0/+1)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.last_s = s
        self.map.move(ds, steer)
        self.left.update(s, left_tracked, left)
        self.right.update(s, right_tracked, right)
        self.info = {'left': self.left.get(s), 'right': self.right.get(s)}
        if not allowed or cone_active:
            self.state = self.IDLE
            self.reason = 'cone' if cone_active else 'stage'
            return None, 0

        camera = self.camera = cam_obs is not None
        if camera:
            self.map.add(refine_with_lidar(cam_obs, pts))
            obs = refine_with_lidar(self.map.vehicle(), pts)
        else:
            obs = np.zeros((0, 3))
        self.info['obs'] = len(obs)
        armed = s < self.armed_until or not self.require_yolo or course_known
        lidar_front = self.lidar_gap(pts)
        if camera:
            blocked_gap = self.cam_gap(obs, 0, x0=self.front - 0.05, x1=self.front + self.check_dist)
        else:
            blocked_gap = lidar_front if self.lidar_fallback else None
        # 분류 안 된 물체라도 바로 앞이면 안전 정지 대상
        danger = lidar_front is not None and lidar_front < self.stop_gap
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
                return None, self._fork_change(s, obs, pts)

        change = 0
        if self.state == self.CHANGING:
            if lat is not None and abs(lat) < self.settle_lat:
                self.settled += 1
            else:
                self.settled = 0
            if self.settled >= self.settle_frames and s - self.last_change_s > 0.2:
                self.state = self.ACTIVE
                self.reason = 'change_done'
            elif s - self.last_change_s > self.change_timeout:
                self.state = self.ACTIVE
                self.reason = 'change_timeout'   # 변경 실패로 보고 다시 계획
        if self.state == self.ACTIVE and s - self.last_change_s > self.change_cooldown:
            side = self.choose(s, obs, pts, blocked_gap)
            if side:
                change = self._request(s, side)
                self.reason = f'change {"left" if side > 0 else "right"}'
            elif side is None:
                self.reason = 'no_path'
            if not change and blocked_gap is None:
                change = self._fork_change(s, obs, pts)

        if self.state == self.ACTIVE and s - self.last_seen_s > self.exit_distance and \
                s - self.last_change_s > self.change_cooldown:
            self.state = self.IDLE
            self.reason = 'exit'
            return None, change

        # 속도: 경로 유효성 확인
        if not lane_ok:
            self.reason = 'lane_stale'
            return 0.0, change
        if v_lane <= 0.0:
            self.info['lane_zero'] = True   # lane 이 차선을 놓쳐서 0 → 경로 확인 없이 강제로 올리지 않음
            return 0.0, change
        # 차선 변경 중에는 차가 장애물에서 비켜 가는 중이라 정지 거리의 절반까지 허용 (멈춰 버리는 것 방지)
        limit = self.stop_gap * (0.5 if self.state == self.CHANGING else 1.0)
        if lidar_front is not None and lidar_front < limit:
            self.reason = 'lidar_safety'
            return 0.0, change
        if self.state == self.ACTIVE and blocked_gap is not None and not change:
            # 막혔는데 갈 곳이 없음: 가까우면 정지 (충돌 방지), 멀면 천천히 다가가며 다시 계획
            return (0.0 if blocked_gap < self.stop_gap else min(v_lane, self.avoid_speed * 0.5)), change
        return min(v_lane, self.avoid_speed), change
