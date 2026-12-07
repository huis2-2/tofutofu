"""라바콘 구간: YOLO 방향 확인 + LiDAR 위치 기반 중앙 경로 주행.

줄 나누기: 가까운 콘부터 같은 줄 콘을 잇되, 직전 중앙 경로(기준선)의 반대편으로는 잇지 않는다 (build_chains ref).

시작: 갈림길을 지난 뒤(fork_ok)에만. 앞 start_dist 안, 좌우 start_max_y 안에 콘이 min_cones 개(기본 1).
주행: 콘 줄 중앙선 Pure Pursuit. 조향은 steer_gain 배 + max_steer 로 작게 (S 가 완만함).
     콘이 하나만 보여도 그 콘에서 half_gap 만큼 안쪽으로 간다.
     경로를 못 만들면 멈추지 않고 blind_speed 로 직진 쪽으로 풀면서 간다
     (멈추면 엔코더 거리가 안 늘어서 exit_distance 종료가 영원히 안 됨).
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
    """인접 거리로 군집 분할. 반환: 콘 중심 (M,2)."""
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
    """YOLO 검출 결과에서 콘 바닥 접점 픽셀 추출."""
    a = np.asarray(dets, np.float64).reshape(-1, 6)
    a = a[(np.round(a[:, 0]) == cls_idx) & (a[:, 1] >= min_conf)]
    return np.column_stack([(a[:, 2] + a[:, 4]) * 0.5 * width, a[:, 5] * height])


def fuse(cam, lidar, match_dist=0.15, use_lidar_only=True):
    """기존 센서 결합 함수."""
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


def split_fuse(cam, lidar, match_dist=0.15, cam_only=True):
    """카메라(YOLO cone) 콘을 새 콘으로. 방향이 맞는 LiDAR 군집이 있으면 그 위치로 보정.

    카메라 콘은 YOLO 가 콘이라고 본 것이라 종류는 믿을 만하다. 다만 위치는 박스 바닥점을 바닥에
    투영한 값이라 멀수록·차가 흔들릴수록 틀어짐 → LiDAR 가 같은 방향에 잡히면 LiDAR 위치를 쓴다.
    cam_only: LiDAR 에 안 잡힌 카메라 콘도 카메라 위치로 쓴다 (LiDAR 가 콘 높이를 못 잡을 때).
    반환: (새 콘, 카메라와 안 맞은 LiDAR 군집 → 지도에 있는 콘 갱신에만)
    """
    cam = np.asarray(cam, np.float64).reshape(-1, 2)
    lidar = np.asarray(lidar, np.float64).reshape(-1, 2)

    # 뒷바퀴 중심 기준 카메라 설치 위치에서 본 방향으로 짝짓기 (카메라는 거리보다 방향이 정확)
    origin = np.array([0.33, 0.0])
    c = cam - origin
    l = lidar - origin

    ca = np.arctan2(c[:, 1], c[:, 0])
    la = np.arctan2(l[:, 1], l[:, 0])
    err = np.abs((ca[:, None] - la[None, :] + np.pi) % (2*np.pi) - np.pi)
    valid = (c[:, 0] > 0)[:, None] & (l[:, 0] > 0)[None, :]

    # 방향 차이 15도 이내, 서로 하나씩만 맞을 때 같은 콘
    eligible = valid & (err <= math.radians(15.0))
    used = np.zeros(len(lidar), dtype=bool)
    out = []

    for i in range(len(cam)):
        js = np.flatnonzero(eligible[i])
        if len(js) == 1 and eligible[:, js[0]].sum() == 1:
            used[js[0]] = True
            out.append(lidar[js[0]])
        elif cam_only:
            out.append(cam[i])

    return (np.array(out) if out else np.zeros((0, 2))), lidar[~used]


class ConeMap:
    """콘 위치를 세계 좌표로 기억. 자기 위치는 거리 + 조향 적분."""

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
        self.cones = []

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
        """create=False: 기존 콘 위치 갱신만."""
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
        """지난 콘 정리 후 차량 좌표 콘 반환."""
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


def build_chains(cones, link_max=0.7, max_turn_deg=75.0, start_behind=0.3, ref=None, max_offset=0.6,
                 side_tol=0.05):
    """콘을 왼쪽 줄과 오른쪽 줄로 연결.

    ref: 직전 중앙 경로 (차량 좌표). 있으면
      - 줄의 첫 콘을 y 부호 대신 '기준선의 어느 쪽인가'로 고른다 (커브에서 왼쪽 줄 콘이 y<0 에 있어도 왼쪽)
      - 기준선 반대쪽(side_tol 넘게)에 있는 콘으로는 잇지 않는다 → 줄이 반대편 콘으로 건너가지 못함
      - 기준선에서 max_offset 보다 먼 콘(다른 줄·사람)은 뺀다
    12-07 bag 140237 라바콘: 두 줄 간격이 link_max 보다 좁아 줄이 반대편으로 건너가 중앙 경로가 프레임마다 좌우로 튐
    (조향 ±17° 를 0.2~0.4 초마다 왕복)."""
    cones = np.asarray(cones, np.float64).reshape(-1, 2)
    n = len(cones)
    free = np.ones(n, bool)
    cand = cones[:, 0] > -start_behind
    lat, ref_ok = reference_offsets(cones, ref)
    if lat is None:
        side = cones[:, 1]
        bad = np.zeros(n, bool)
    else:
        side = np.where(ref_ok, lat, cones[:, 1])
        bad = ref_ok & (np.abs(lat) > max_offset)
        free &= ~bad
    chains = []
    for sgn in (1, -1):
        idx = np.nonzero(free & cand & (sgn * side > 0))[0]
        if len(idx):
            i = idx[np.argmin(np.hypot(cones[idx, 0], cones[idx, 1]))]
            free[i] = False
            chains.append([i])
        else:
            chains.append([])
    cos_max = math.cos(math.radians(max_turn_deg))

    def best_next(chain, sgn):
        if not chain:
            return None, 1e9
        tip = cones[chain[-1]]
        dvec = tip - cones[chain[-2]] if len(chain) >= 2 else np.array([1.0, 0.0])
        dvec = dvec / max(1e-6, np.linalg.norm(dvec))
        best, bd = None, link_max
        for j in np.nonzero(free)[0]:
            v = cones[j] - tip
            d = float(np.hypot(*v))
            if lat is not None and ref_ok[j] and sgn * lat[j] < -side_tol:
                continue          # 기준선 반대편 콘
            if 0.03 < d < bd and float(v @ dvec) / d > cos_max:
                best, bd = j, d
        return best, bd

    while True:
        (jl, dl), (jr, dr) = best_next(chains[0], 1), best_next(chains[1], -1)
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


def _reference_line(ref, ahead=1.5):
    """기준선 (차량 좌표). 차 뒤(-0.5,0) → 차(0,0) → 직전 경로(차 앞 부분) → 끝 방향으로 ahead 연장.
    ref 가 없으면 차 앞 직선."""
    pts = [[-0.5, 0.0], [0.0, 0.0]]
    if ref is not None and len(ref):
        r = np.asarray(ref, np.float64).reshape(-1, 2)
        r = r[r[:, 0] > 0.05]
        for q in r:
            if q[0] > pts[-1][0] + 0.02:      # x 가 늘어나는 점만 (접힌 부분 버림)
                pts.append(list(q))
    p = np.array(pts)
    d = p[-1] - p[-2]
    p = np.vstack([p, p[-1] + ahead * d / max(1e-6, np.linalg.norm(d))])
    return p


def reference_offsets(cones, ref):
    """각 콘이 기준선(직전 중앙 경로)의 왼쪽(+)/오른쪽(−)으로 얼마나 떨어졌는지, 그리고 그 값을 믿을 수 있는지
    (기준선이 실제로 있는 범위 안인지; 연장한 부분·차 뒤는 못 믿음). ref 가 없으면 (None, None)."""
    cones = np.asarray(cones, np.float64).reshape(-1, 2)
    if ref is None or not len(cones):
        return None, None
    r = np.asarray(ref, np.float64).reshape(-1, 2)
    r = r[r[:, 0] > 0.05]
    if not len(r):
        return None, None
    line = _reference_line(r)
    a, b = line[:-1], line[1:]
    seg = b - a
    seg_len = np.maximum(1e-9, np.linalg.norm(seg, axis=1))
    rel = cones[:, None, :] - a[None, :, :]
    t = np.clip((rel * seg[None]).sum(-1) / seg_len ** 2, 0.0, 1.0)
    foot = a[None] + t[..., None] * seg[None]
    j = np.argmin(np.linalg.norm(cones[:, None, :] - foot, axis=-1), axis=1)
    i = np.arange(len(cones))
    lat = (seg[j, 0] * rel[i, j, 1] - seg[j, 1] * rel[i, j, 0]) / seg_len[j]
    ok = (cones[:, 0] > 0.0) & (cones[:, 0] <= r[:, 0].max() + 0.1)
    return lat, ok


def _chain_normals(chain):
    """콘 배열의 진행 방향 단위벡터."""
    if len(chain) < 2:
        return np.tile([1.0, 0.0], (len(chain), 1))
    d = np.gradient(chain, axis=0)
    return d / np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))


def center_path(left, right, half_gap=0.25):
    """왼쪽/오른쪽 콘 줄에서 중앙 경로 생성."""
    pts = []
    if len(left) and len(right):
        for a in left:
            pts.append(0.5 * (a + right[np.argmin(np.hypot(*(right - a).T))]))
        for b in right:
            pts.append(0.5 * (b + left[np.argmin(np.hypot(*(left - b).T))]))
    elif len(left) or len(right):
        chain, sgn = (left, -1.0) if len(left) else (right, 1.0)
        t = _chain_normals(chain)
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        pts = list(chain + sgn * half_gap * nrm)
    else:
        return None
    pts = np.array(pts)
    pts = pts[np.argsort(np.hypot(pts[:, 0], pts[:, 1]))]
    keep = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - keep[-1])) > 0.05:
            keep.append(p)
    return np.array(keep)


def pursue(path, lookahead, wheelbase, max_steer):
    """Pure Pursuit 조향각 계산."""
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
                 half_gap=0.25, min_cones=1, exit_distance=0.6, speed=0.5, max_steer=0.349,
                 steer_filter=0.5, arm_distance=3.0, require_yolo=True, link_max=0.7,
                 max_turn_deg=75.0, cone_map=None, min_cam_cones=1, blind_speed=0.25,
                 steer_gain=1.0, start_dist=0.8, start_max_y=0.6, steer_rate_max=0.0,
                 odom_steer_tau=0.0, split_offset=0.6, ref_hold=1.0, body_x=(-0.1, 0.35), body_half=0.10):
        self.L = wheelbase
        self.roi_x = roi_x
        self.roi_y = roi_y
        self.lookahead = lookahead
        self.half_gap = half_gap
        self.min_cones = min_cones
        self.start_dist = start_dist
        self.start_max_y = start_max_y
        self.steer_gain = steer_gain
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
        self.steer_rate_max = steer_rate_max   # rad/s. 0 = 제한 없음
        self.odom_steer_tau = odom_steer_tau   # s. 지도 자기 위치에 쓸 조향을 서보처럼 늦춤 (0 = 명령 그대로)
        self.split_offset = split_offset       # 기준선에서 이보다 먼 콘(다른 줄·사람)은 줄에서 뺌
        self.ref_hold = ref_hold               # 경로를 못 만들 때 직전 기준선을 이 거리 동안 유지
        self.body_x = body_x                   # 이 차체 영역 안 콘은 유령 (지도 오차) → 경로에서 뺌
        self.body_half = body_half
        self.map = cone_map or ConeMap(wheelbase)
        self.ref_world = None                  # 직전 중앙 경로 (세계 좌표, 콘 지도와 같은 좌표계)
        self.ref_s = -1e9
        self.odom_steer = 0.0
        self.last_t = None
        self.reason = ''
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
             lidar_only=None, fork_ok=True, now=None):
        """YOLO 확인 콘 신규 등록, LiDAR 단독 군집은 기존 콘 갱신.
        cam_count: 이번 프레임 카메라 콘 수 (None = 검사 안 함, 단독 시험용).
        fork_ok: 갈림길을 지났는지. False 면 시작하지 않는다 (이미 주행 중이면 영향 없음).
        now: 시각 (s). 조향 변화율 제한·서보 지연 모델에 씀. None = 한 번에 1/30 초로 봄."""
        dt = 1.0 / 30.0 if now is None or self.last_t is None else max(1e-3, min(0.2, now - self.last_t))
        self.last_t = now
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.last_s = s
        cmd = self.steer if steer_cmd is None else steer_cmd
        # 명령 조향이 좌우로 빨리 바뀌면 실제 바퀴는 다 못 따라간다 → 지도 자기 위치가 실제보다 많이 돌아
        # 콘이 엉뚱한 곳으로 옮겨지고 유령 콘이 쌓인다 (12-07 bag: 실제 콘 10 개 안팎인데 지도 33~48 개)
        if self.odom_steer_tau > 0:
            self.odom_steer += (1.0 - math.exp(-dt / self.odom_steer_tau)) * (cmd - self.odom_steer)
        else:
            self.odom_steer = cmd
        self.map.move(ds, self.odom_steer)
        cones = self._roi(cones)
        extra = self._roi(lidar_only if lidar_only is not None else np.zeros((0, 2)))

        if not allowed:
            if self.active:
                self.reason = 'stage'
            self.active = False
            return None

        if not self.active:
            if not fork_ok:
                self.reason = 'before_fork'
                return None
            armed = s < self.armed_until or not self.require_yolo or course_known
            cam_ok = cam_count is None or cam_count >= self.min_cam_cones
            # 앞쪽, 통로 근처(좌우 start_max_y 안)의 콘만 센다 → 옆 갈래·멀리 있는 콘으로 시작 X
            front = (cones[:, 0] > 0) & (np.abs(cones[:, 1]) < self.start_max_y)
            ahead = int(front.sum())
            near = bool((front & (cones[:, 0] <= self.start_dist)).any())

            if armed and cam_ok and ahead >= self.min_cones and (course_known or near):
                self.active = True
                self.map.reset()
                self.last_seen_s = s
                self.steer = 0.0
                self.ref_world = None
                self.reason = 'start'
            else:
                self.reason = ('no_arm' if not armed else 'no_camera_cone' if not cam_ok
                               else f'cones {ahead}<{self.min_cones}' if ahead < self.min_cones
                               else 'waiting_near_cone')
                return None

        # YOLO 확인된 LiDAR 콘만 신규 등록
        self.map.add(cones)

        # 미확인 군집은 기존 콘 위치 갱신에만 사용
        if len(extra):
            self.map.add(extra, create=False)

        known = self.map.vehicle_cones()
        if len(known) == 0 and len(cones):
            known = cones
        if len(known):
            # 차체 위에 있는 콘은 있을 수 없다 (있었으면 이미 부딪힘) → 지도 오차로 생긴 유령
            on_body = ((known[:, 0] > self.body_x[0]) & (known[:, 0] < self.body_x[1]) &
                       (np.abs(known[:, 1]) < self.body_half))
            known = known[~on_body]

        if len(known) and bool((known[:, 0] > -0.05).any()):
            self.last_seen_s = s
        elif s - self.last_seen_s > self.exit_distance:
            self.active = False
            self.reason = 'exit'
            return None

        ref = None
        if self.ref_world is not None and s - self.ref_s <= self.ref_hold:
            ref = np.array([self.map.to_vehicle(p) for p in self.ref_world])
        self.left, self.right = build_chains(known, self.link_max, self.max_turn_deg, ref=ref,
                                             max_offset=self.split_offset)
        self.path = center_path(self.left, self.right, self.half_gap)
        if self.path is not None:
            self.ref_world = [self.map.to_world(p) for p in self.path]
            self.ref_s = s
        delta = None

        if self.path is not None:
            delta, tgt = pursue(self.path, self.lookahead, self.L, math.inf)
            if delta is not None:
                self.target = tgt

        speed = self.speed
        if delta is None:
            # 앞에 갈 점이 없음 (콘이 차 옆·뒤로 지나감, 잠깐 놓침) → 서지 말고 직진 쪽으로 풀며 서행.
            # speed 0 이면 거리가 안 늘어 exit 판정을 못 해서 그 자리에 계속 서 있게 된다.
            delta = 0.0
            speed = min(speed, self.blind_speed)
        else:
            # S 가 완만해서 PP 그대로면 과하게 꺾음 → gain 으로 줄이고 max_steer 로 자름
            delta = max(-self.max_steer, min(self.max_steer, delta * self.steer_gain))

        step = self.steer_filter * (delta - self.steer)
        if self.steer_rate_max > 0:
            lim = self.steer_rate_max * dt
            step = max(-lim, min(lim, step))
        self.steer += step
        return speed, self.steer