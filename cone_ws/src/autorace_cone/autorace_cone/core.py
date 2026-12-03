"""라바콘 구간 (교수님 규칙 8번): 차선 무시, S자로 놓인 두 줄 콘 사이로 주행. ROS 무관.

센서 퓨전 (카메라가 주, LiDAR 는 보조)
  - 카메라: YOLO cone 박스의 아래쪽 가운데(바닥 접점) → 바닥 좌표 (lane_ws GroundModel).
    콘 지도에 **새 콘을 만드는 것은 카메라 콘만** 한다 (라벨로 콘이라고 확인된 것).
  - LiDAR: 콘 크기 군집. 카메라 콘 근처(match_dist)에 있으면 위치를 LiDAR 로 보정.
    카메라와 안 맞는 LiDAR 군집은 이미 지도에 있는 콘의 위치 갱신에만 쓴다
    (카메라가 못 보는 앞바퀴 옆 콘을 계속 추적. 기둥·박스 같은 다른 물체로 새 콘을 만들지 않음).
  - 콘 지도(ConeMap): 바퀴 거리 + 조향으로 자기 위치를 적분해서 콘을 기억한다.
    카메라는 가까운 곳(앞바퀴 바로 옆)을 못 보므로, 지나가는 콘을 기억해야 S자 안쪽을 안 친다.

경로
  1) 지도 콘을 왼쪽 줄 / 오른쪽 줄로 잇는다: 가장 가까운 왼쪽(y>0)·오른쪽(y<0) 콘에서 시작해
     link_max 안에 있고 진행 방향과 너무 꺾이지 않은 가장 가까운 콘을 차례로 붙인다 (두 줄 번갈아).
  2) 중앙선: 왼쪽 콘마다 가장 가까운 오른쪽 콘과의 중점 (+ 반대로). 한 줄만 보이면 그 줄에서 안쪽으로 half_gap.
  3) 중앙선에 Pure Pursuit.
활성: (코스 8번 구간 또는 YOLO cone 확인) + 카메라 콘 min_cam_cones 개 이상 + 앞에 콘 min_cones 개.
      앞쪽 콘이 exit_distance 동안 없으면 종료. 경로를 못 만들면 blind_speed 로 감속 (무조건 같은 속도 직진 X).
"""

import math

import numpy as np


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


def clusters(pts, cluster_gap=0.08, max_size=0.18, min_points=2):
    """pts 는 각도 순서 → 인접 거리로 분할. 반환: 콘 중심 (M,2)."""
    if len(pts) == 0:
        return np.zeros((0, 2))
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    pts = pts[np.argsort(ang)]
    d = np.hypot(*np.diff(pts, axis=0).T)
    breaks = np.nonzero(d > cluster_gap)[0] + 1
    centers = []
    for grp in np.split(pts, breaks):
        if len(grp) < min_points:
            continue
        size = np.hypot(*(grp.max(axis=0) - grp.min(axis=0)))
        if size > max_size:
            continue
        centers.append(grp.mean(axis=0))
    return np.array(centers) if centers else np.zeros((0, 2))


def boxes_to_pixels(dets, cls_idx, width, height, min_conf=0.0):
    """/yolo/detections [cls, conf, x1, y1, x2, y2]*N (정규화) → 콘 바닥 접점 픽셀 (M,2)."""
    a = np.asarray(dets, np.float64).reshape(-1, 6)
    a = a[(np.round(a[:, 0]) == cls_idx) & (a[:, 1] >= min_conf)]
    return np.column_stack([(a[:, 2] + a[:, 4]) * 0.5 * width, a[:, 5] * height])


def fuse(cam, lidar, match_dist=0.15, use_lidar_only=True):
    """카메라 콘 (M,2) + LiDAR 군집 (K,2) → 콘 (N,2). 가까우면 LiDAR 위치 사용."""
    cam = np.asarray(cam, np.float64).reshape(-1, 2)
    lidar = np.asarray(lidar, np.float64).reshape(-1, 2)
    out, used = [], np.zeros(len(lidar), bool)
    for c in cam:
        if len(lidar):
            d = np.hypot(*(lidar - c).T)
            j = int(np.argmin(d))
            if d[j] < match_dist:
                out.append(lidar[j])
                used[j] = True
                continue
        out.append(c)
    if use_lidar_only:
        out.extend(lidar[~used])
    return np.array(out) if out else np.zeros((0, 2))


def split_fuse(cam, lidar, match_dist=0.15):
    """카메라 위주 퓨전. 반환: (카메라 콘 (LiDAR 로 위치 보정), 카메라와 안 맞은 LiDAR 군집)."""
    cam = np.asarray(cam, np.float64).reshape(-1, 2)
    lidar = np.asarray(lidar, np.float64).reshape(-1, 2)
    fused = fuse(cam, lidar, match_dist, use_lidar_only=False)
    if not len(lidar):
        return fused, lidar
    if not len(cam):
        return fused, lidar
    d = np.hypot(lidar[:, None, 0] - cam[None, :, 0], lidar[:, None, 1] - cam[None, :, 1])
    return fused, lidar[d.min(axis=1) >= match_dist]


class ConeMap:
    """콘 위치를 세계 좌표(출발 = 활성화 시점)로 기억. 자기 위치는 거리 + 조향 적분."""

    def __init__(self, wheelbase=0.26, assoc_dist=0.12, blend=0.3, behind=0.4, forget_dist=3.0,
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
        self.cones = []   # [wx, wy, hits, last_odo]

    def move(self, ds, steer):
        if ds <= 0:
            return
        dyaw = ds * math.tan(steer) / self.L
        mid = self.yaw + 0.5 * dyaw
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.yaw += dyaw
        self.odo += ds

    def to_world(self, p):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * p[0] - s * p[1], self.y + s * p[0] + c * p[1]

    def to_vehicle(self, w):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = w[0] - self.x, w[1] - self.y
        return c * dx + s * dy, -s * dx + c * dy

    def add(self, pts, create=True):
        """create=False: 기존 콘 위치 갱신만 (LiDAR 단독 군집)."""
        for p in np.asarray(pts, np.float64).reshape(-1, 2):
            wx, wy = self.to_world(p)
            best, bd = None, self.assoc_dist
            for cone in self.cones:
                d = math.hypot(cone[0] - wx, cone[1] - wy)
                if d < bd:
                    best, bd = cone, d
            if best is None:
                if create:
                    self.cones.append([wx, wy, 1, self.odo])
            else:
                best[0] += self.blend * (wx - best[0])
                best[1] += self.blend * (wy - best[1])
                best[2] += 1
                best[3] = self.odo

    def vehicle_cones(self):
        """지난 콘 정리 후 차량 좌표 콘 (N,2) (min_hits 이상 본 것만)."""
        keep, out = [], []
        for cone in self.cones:
            vx, vy = self.to_vehicle(cone)
            if vx < -self.behind or self.odo - cone[3] > self.forget_dist:
                continue
            keep.append(cone)
            if cone[2] >= self.min_hits:
                out.append((vx, vy))
        self.cones = keep
        return np.array(out) if out else np.zeros((0, 2))


def build_chains(cones, link_max=0.7, max_turn_deg=75.0, start_behind=0.3):
    """콘 (N,2) → (왼쪽 줄, 오른쪽 줄) 각각 (k,2) 순서대로."""
    cones = np.asarray(cones, np.float64).reshape(-1, 2)
    n = len(cones)
    free = np.ones(n, bool)
    cand = cones[:, 0] > -start_behind
    chains = []
    for sgn in (1, -1):
        idx = np.nonzero(free & cand & (sgn * cones[:, 1] > 0))[0]
        if len(idx):
            i = idx[np.argmin(np.hypot(cones[idx, 0], cones[idx, 1]))]
            free[i] = False
            chains.append([i])
        else:
            chains.append([])
    cos_max = math.cos(math.radians(max_turn_deg))

    def best_next(chain):
        if not chain:
            return None, 1e9
        tip = cones[chain[-1]]
        dvec = tip - cones[chain[-2]] if len(chain) >= 2 else np.array([1.0, 0.0])
        dvec = dvec / max(1e-6, np.linalg.norm(dvec))
        best, bd = None, link_max
        for j in np.nonzero(free)[0]:
            v = cones[j] - tip
            d = float(np.hypot(*v))
            if 0.03 < d < bd and float(v @ dvec) / d > cos_max:
                best, bd = j, d
        return best, bd

    while True:
        (jl, dl), (jr, dr) = best_next(chains[0]), best_next(chains[1])
        if jl is None and jr is None:
            break
        if jl is not None and jl == jr:
            if dl <= dr:
                jr = None
            else:
                jl = None
        for k, j in ((0, jl), (1, jr)):
            if j is not None:
                chains[k].append(j)
                free[j] = False
    return cones[chains[0]], cones[chains[1]]


def _chain_normals(chain):
    """줄의 각 점에서 진행 방향 단위벡터."""
    if len(chain) < 2:
        return np.tile([1.0, 0.0], (len(chain), 1))
    d = np.gradient(chain, axis=0)
    return d / np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))


def center_path(left, right, half_gap=0.25):
    """왼쪽/오른쪽 콘 줄 → 중앙 경로 (N,2), 원점에서 먼 순서. 없으면 None."""
    pts = []
    if len(left) and len(right):
        for a in left:
            pts.append(0.5 * (a + right[np.argmin(np.hypot(*(right - a).T))]))
        for b in right:
            pts.append(0.5 * (b + left[np.argmin(np.hypot(*(left - b).T))]))
    elif len(left) or len(right):
        chain, sgn = (left, -1.0) if len(left) else (right, 1.0)
        t = _chain_normals(chain)
        nrm = np.column_stack([-t[:, 1], t[:, 0]])    # 진행 방향의 왼쪽
        pts = list(chain + sgn * half_gap * nrm)
    else:
        return None
    pts = np.array(pts)
    pts = pts[np.argsort(np.hypot(pts[:, 0], pts[:, 1]))]
    # 중복 제거 (같은 쌍의 중점)
    keep = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - keep[-1])) > 0.05:
            keep.append(p)
    return np.array(keep)


def pursue(path, lookahead, wheelbase, max_steer):
    """경로 위에서 원점으로부터 lookahead 이상 떨어진 첫 점 (없으면 마지막 점)으로 조향."""
    ahead = path[path[:, 0] > 0.05]
    if len(ahead) == 0:
        return None, None
    da = np.hypot(ahead[:, 0], ahead[:, 1])
    i = np.nonzero(da >= lookahead)[0]
    tgt = ahead[i[0]] if len(i) else ahead[-1]
    ld = max(1e-3, float(np.hypot(*tgt)))
    alpha = math.atan2(tgt[1], tgt[0])
    delta = math.atan2(2.0 * wheelbase * math.sin(alpha), ld)
    return max(-max_steer, min(max_steer, delta)), tgt


class ConeCourse:

    def __init__(self, wheelbase=0.26, roi_x=(-0.3, 2.0), roi_y=1.2, lookahead=0.5,
                 half_gap=0.25, min_cones=2, exit_distance=0.6, speed=0.5, max_steer=0.349,
                 steer_filter=0.5, arm_distance=3.0, require_yolo=True, link_max=0.7,
                 max_turn_deg=75.0, cone_map=None, min_cam_cones=1, blind_speed=0.25):
        self.L = wheelbase
        self.roi_x = roi_x
        self.roi_y = roi_y
        self.lookahead = lookahead
        self.half_gap = half_gap
        self.min_cones = min_cones
        self.exit_distance = exit_distance
        self.speed = speed
        self.max_steer = max_steer
        self.steer_filter = steer_filter
        self.arm_distance = arm_distance
        self.require_yolo = require_yolo
        self.link_max = link_max
        self.max_turn_deg = max_turn_deg
        self.min_cam_cones = min_cam_cones
        self.blind_speed = blind_speed
        self.map = cone_map or ConeMap(wheelbase)
        self.reason = ''          # 시작 안 한 이유 / 종료 이유 (진단)
        self.active = False
        self.armed_until = -1e9
        self.last_seen_s = -1e9
        self.last_s = None
        self.steer = 0.0
        self.target = None
        self.path = None
        self.left = self.right = np.zeros((0, 2))

    def on_yolo(self, s):
        self.armed_until = s + self.arm_distance

    def _roi(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts):
            m = (pts[:, 0] > self.roi_x[0]) & (pts[:, 0] < self.roi_x[1]) & \
                (np.abs(pts[:, 1]) < self.roi_y)
            pts = pts[m]
        return pts

    def step(self, s, cones, steer_cmd=None, allowed=True, course_known=False, cam_count=None,
             lidar_only=None):
        """cones: 이번 관측 콘 (M,2) 차량 좌표 (카메라 콘, LiDAR 로 위치 보정된 것).
        cam_count: 이번 프레임 카메라 콘 수 (None = 검사 안 함, 단독 시험용).
        lidar_only: 카메라와 안 맞은 LiDAR 군집 (K,2) → 지도에 있는 콘 갱신에만.
        steer_cmd: 실제 조향 (자기 위치 적분). 반환 (speed, steer) 또는 None."""
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.last_s = s
        self.map.move(ds, self.steer if steer_cmd is None else steer_cmd)
        cones = self._roi(cones)
        extra = self._roi(lidar_only if lidar_only is not None else np.zeros((0, 2)))
        if not allowed:
            if self.active:
                self.reason = 'stage'
            self.active = False
            return None
        if not self.active:
            armed = s < self.armed_until or not self.require_yolo or course_known
            ahead = int((cones[:, 0] > 0).sum())
            cam_ok = cam_count is None or cam_count >= self.min_cam_cones
            if armed and cam_ok and ahead >= self.min_cones:
                self.active = True
                self.map.reset()
                self.last_seen_s = s
                self.steer = 0.0
                self.reason = 'start'
            else:
                self.reason = ('no_arm' if not armed else 'no_camera_cone' if not cam_ok
                               else f'cones {ahead}<{self.min_cones}')
                return None
        self.map.add(cones)
        if len(extra):
            self.map.add(extra, create=False)
        known = self.map.vehicle_cones()
        if len(known) == 0 and len(cones):
            known = cones
        if len(known) and bool((known[:, 0] > -0.05).any()):
            self.last_seen_s = s
        elif s - self.last_seen_s > self.exit_distance:
            self.active = False
            self.reason = 'exit'
            return None

        self.left, self.right = build_chains(known, self.link_max, self.max_turn_deg)
        self.path = center_path(self.left, self.right, self.half_gap)
        delta = None
        if self.path is not None:
            delta, tgt = pursue(self.path, self.lookahead, self.L, self.max_steer)
            if delta is not None:
                self.target = tgt
        speed = self.speed
        if delta is None:
            delta = 0.0   # 앞에 콘이 없음 (마지막 콘 통과) → 꺾은 채로 나가지 말고 직진으로 풀기
            speed = min(speed, self.blind_speed)   # 경로가 없으면 감속
        self.steer += self.steer_filter * (delta - self.steer)
        return speed, self.steer
