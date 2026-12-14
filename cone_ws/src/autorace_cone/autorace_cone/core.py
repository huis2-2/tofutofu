"""라바콘 구간: YOLO 방향 확인 + LiDAR 위치 기반 중앙 경로 주행.

시작: 갈림길을 지난 뒤(fork_ok)에만. 앞 start_dist 안, 좌우 start_max_y 안에 콘이 min_cones 개(기본 1).
주행: 콘 줄 중앙선 Pure Pursuit. 조향은 steer_gain 배 + max_steer 로 작게 (S 가 완만함).
     콘이 하나만 보여도 그 콘에서 half_gap 만큼 안쪽으로 간다.
     경로를 못 만들면 멈추지 않고 blind_speed 로 직진 쪽으로 풀면서 간다
     (멈추면 엔코더 거리가 안 늘어서 exit_distance 종료가 영원히 안 됨).
줄 고정 (lock_sides, 기본 꺼짐): 콘 지도에 콘마다 왼쪽/오른쪽 표를 모아 side_lock_votes 번 같은 줄이면 고정.
     줄 첫 콘을 고를 때 고정된 콘을 먼저 쓰고, 반대 줄로 고정된 콘은 못 가져간다
     → S자에서 왼쪽 줄 콘이 차 오른쪽에 와도 줄이 덜 뒤바뀜. 엔코더 오차가 크면 오히려 나빠짐 (시뮬).
조향 출력: 목표점은 경로 위 정확히 lookahead 거리 지점(보간), 한 틱 조향 변화는 max_steer_step 이하.
     둘 다 콘 노드 안에서만 쓰는 것 (차선·장애물 조향과 무관).
"""

import math

import numpy as np


def drop_body(pts, body):
    """차 몸통 안(뒷바퀴 원점 x_min~x_max, |y| <= half_w)의 점·콘을 뺀다. body None 또는 half_w <= 0 이면 그대로.
    12-09 bag 175505: LiDAR 가 차체 일부를 (0.13~0.17, 0) 군집으로 봄 → 카메라 콘과 합쳐져 콘 지도에 들어가
    왼쪽 줄 첫 콘이 되어 경로가 오른쪽으로 당겨짐 → 마지막 콘 충돌."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if body is None or body[2] <= 0 or not len(pts):
        return pts
    x_min, x_max, half_w = body
    inside = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (np.abs(pts[:, 1]) <= half_w)
    return pts[~inside]


def debug_dict(core, s, speed, cam, lidar):
    """콘 판단 진단 (12-09: bag 175505 마지막 콘에서 조향이 갑자기 반대로 → 이유를 로스백에서 보려고).
    좌표는 차량 기준 (x 앞, y 왼쪽, m), 소수 3자리."""
    def pts(a):
        a = np.asarray(a, np.float64).reshape(-1, 2)
        return np.round(a, 3).tolist()
    return {
        's': round(float(s), 3), 'reason': core.reason, 'speed': None if speed is None else round(float(speed), 3),
        'steer': round(float(core.steer), 4),
        'target': None if core.target is None else pts(core.target)[0],
        'left': pts(core.left), 'right': pts(core.right),
        'path': pts(core.path) if core.path is not None else [],
        'map': pts(core.map.vehicle_cones()), 'cam': pts(cam), 'lidar': pts(lidar),
    }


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
                 min_hits=2, side_lock_votes=3):
        self.L = wheelbase
        self.side_lock_votes = side_lock_votes
        self.assoc_dist = assoc_dist
        self.blend = blend
        self.behind = behind
        self.forget_dist = forget_dist
        self.min_hits = min_hits
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = 0.0
        self.odo = 0.0
        self.cones = []      # [x, y, 본 횟수, 마지막으로 본 거리, 줄 표 (+ 왼쪽 / - 오른쪽)]
        self.refs = []       # vehicle_cones() 결과 순서대로 지도 콘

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

    def add(self, pts, create=True, cam=True):
        """create=False: 기존 콘 위치 갱신만. cam: 카메라(YOLO)로 확인된 관측인지 (False = LiDAR 만)."""
        for p in np.asarray(pts, np.float64).reshape(-1, 2):
            wx, wy = self.to_world(p)
            best, bd = None, self.assoc_dist
            for cone in self.cones:
                d = math.hypot(cone[0] - wx, cone[1] - wy)
                if d < bd:
                    best, bd = cone, d
            if best is None:
                if create:
                    self.cones.append([wx, wy, 1, self.odo, 0, cam])
            else:
                best[0] += self.blend * (wx - best[0])
                best[1] += self.blend * (wy - best[1])
                best[2] += 1
                best[3] = self.odo
                if cam:
                    best[5] = True

    def vehicle_cones(self):
        """지난 콘 정리 후 차량 좌표 콘 반환. 같은 순서의 지도 콘은 self.refs."""
        keep, out, refs = [], [], []
        for cone in self.cones:
            vx, vy = self.to_vehicle(cone)
            if vx < -self.behind or self.odo - cone[3] > self.forget_dist:
                continue
            keep.append(cone)
            if cone[2] >= self.min_hits:
                out.append((vx, vy))
                refs.append(cone)
        self.cones = keep
        self.refs = refs
        return np.array(out) if out else np.zeros((0, 2))

    def cam_flags(self):
        """self.refs 순서: 카메라로 한 번이라도 확인된 콘인지."""
        return np.array([bool(c[5]) for c in self.refs], bool)

    def sides(self):
        """self.refs 순서의 고정된 줄: +1 왼쪽, -1 오른쪽, 0 아직 모름."""
        n = self.side_lock_votes
        if n <= 0:
            return np.zeros(len(self.refs), int)
        return np.array([1 if c[4] >= n else -1 if c[4] <= -n else 0 for c in self.refs], int)

    def vote_sides(self, sides):
        """이번 프레임 줄 배정(self.refs 순서, +1/-1/0)을 표로 더한다. 고정된 콘은 그대로."""
        n = self.side_lock_votes
        for cone, sd in zip(self.refs, sides):
            if sd and abs(cone[4]) < n:
                if cone[4] * sd < 0:
                    cone[4] = 0          # 반대로 잡혔으면 처음부터 다시
                cone[4] += int(sd)


def build_chains(cones, link_max=0.7, max_turn_deg=75.0, start_behind=0.3, sides=None,
                 return_idx=False, merge_split=True, single_merge_dy=0.25, min_row_sep=0.0, row_tol=0.12):
    """콘을 왼쪽 줄과 오른쪽 줄로 연결.

    sides: 콘마다 이미 고정된 줄 (+1 왼쪽, -1 오른쪽, 0 모름). 줄 잇기는 예전처럼 거리·꺾임으로 하되
           (1) 줄 첫 콘은 그 줄로 고정된 콘 중 가장 가까운 것, (2) 반대 줄로 고정된 콘은 못 가져감.
           고정 콘을 무조건 다 넣으면 엔코더·조향 적분 오차로 밀린 옛 콘까지 들어가 줄이 지그재그가 됨 (시뮬).
           None 이면 매번 새로 나눔 (예전 방식).
    return_idx: True 면 (왼쪽 인덱스, 오른쪽 인덱스) 도 같이 반환.
    """
    cones = np.asarray(cones, np.float64).reshape(-1, 2)
    n = len(cones)
    free = np.ones(n, bool)
    cand = cones[:, 0] > -start_behind
    sides = np.zeros(n, int) if sides is None else np.asarray(sides, int).reshape(-1)
    dist = np.hypot(cones[:, 0], cones[:, 1])
    chains = []
    for sgn in (1, -1):
        idx = np.nonzero(free & cand & (sides == sgn))[0]
        if not len(idx):
            idx = np.nonzero(free & cand & (sides == 0) & (sgn * cones[:, 1] > 0))[0]
        if len(idx):
            i = idx[np.argmin(dist[idx])]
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
            if sides[j] == -sgn:
                continue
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
    # 한 줄이 휘어 차 반대쪽으로 넘어오면 그 뒷부분이 반대 줄의 첫 콘으로 잡혀 한 줄이 둘로 쪼개진다
    # (12-08 bag 182950 126~134 초: 왼쪽 줄이 오른쪽으로 휘어 (0.53,+0.17)→(0.78,+0.09)→(1.10,−0.11)→(1.66,−0.30)
    #  인데 뒤 두 개가 '오른쪽 줄' → 중앙 경로가 콘 줄 위 → 콘으로 돌진). 반대 줄 첫 콘이 이 줄 진행 방향으로
    # 이어지면(link_max·max_turn 안, 더 앞) 같은 줄로 합친다. 진짜 반대 줄은 옆(약 90°)에 있어 안 합쳐짐
    if merge_split:
        for a_, b_ in ((0, 1), (1, 0)):
            ca, cb = chains[a_], chains[b_]
            if not ca or not cb:
                continue
            tip = cones[ca[-1]]
            v = cones[cb[0]] - tip
            dd = float(np.hypot(*v))
            if len(ca) >= 2:
                dvec = tip - cones[ca[-2]]
                dvec = dvec / max(1e-6, np.linalg.norm(dvec))
                ok = 0.03 < dd < link_max and float(v @ dvec) / dd > cos_max
            else:
                # 콘 1 개짜리 줄: 반대 줄 첫 콘이 바로 앞으로(좌우 차이 single_merge_dy 미만, 45° 안) 이어지면 같은 줄.
                # 12-10 bag 003359 88.9~91.5 초: 대각선 한 줄 (0.48,+0.01)→(0.78,−0.11)→(1.06,−0.23) 의 첫 콘만 왼쪽,
                # 나머지 오른쪽 → 가운데 경로 = 줄 위 → 콘 충돌. 엇갈린 진짜 통로는 좌우 약 0.5 m 라 안 합쳐짐
                ok = 0.03 < dd < link_max and v[0] > 0 and abs(v[1]) < single_merge_dy and v[0] / dd > math.cos(math.radians(45))
            if ok and cones[cb[0], 0] > tip[0]:
                chains[a_] = ca + cb
                chains[b_] = []
    if min_row_sep > 0:
        chains = _fix_rows(cones, chains, min_row_sep, row_tol, link_max)
    if return_idx:
        return cones[chains[0]], cones[chains[1]], chains[0], chains[1]
    return cones[chains[0]], cones[chains[1]]


def _row_offset(pts, p, ext):
    """콘 줄(가까운 → 먼 순) 꺾은선에서 점 p 의 옆 거리 (+ 왼쪽) 와 끼워 넣을 위치.
    양 끝 선분은 ext 만큼 연장해서 본다. 어느 선분 옆에도 없으면 (None, None)."""
    best, ins = None, None
    last = len(pts) - 2
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = b - a
        ln = float(np.hypot(*d))
        if ln < 1e-6:
            continue
        u = d / ln
        v = p - a
        along = float(v @ u)
        lo = -ext if i == 0 else -0.05
        hi = ln + (ext if i == last else 0.05)
        if not lo <= along <= hi:
            continue
        off = float(u[0] * v[1] - u[1] * v[0])
        if best is None or abs(off) < abs(best):
            best = off
            ins = 0 if (i == 0 and along < 0) else (i + 2 if (i == last and along > ln) else i + 1)
    return best, ins


def _fix_rows(cones, chains, min_row_sep, row_tol, ext):
    """반대 줄 콘이 기준 줄(차에서 가까운 쪽부터 시작한 줄) 위에 있으면 기준 줄로 옮기고,
    기준 줄에서 통로 쪽으로 min_row_sep 보다 가깝거나 반대편에 있으면 버린다.
    12-10 bag 132325 103.2 초: 오른쪽으로 휘는 왼쪽 줄 (0.06,+0.18)→(0.29,+0.14)→(0.45,+0.08)→(0.62,−0.01)→…
    의 (0.62,−0.01) 이 y<0 이라 오른쪽 줄 첫 콘이 됨 → 나머지도 오른쪽 줄 → 중앙선이 왼쪽 줄 위 → 조향 0 으로 콘 돌진.
    왼쪽 줄은 3 개 이상이라 merge_split (줄 끝에서 이어지는지만 봄) 으로는 안 합쳐짐."""
    L, R = list(chains[0]), list(chains[1])
    if not L or not R:
        return [L, R]
    dist = lambda c: float(np.hypot(*cones[c[0]]))
    cands = sorted(((dist(L), 0), (dist(R), 1)))
    ref_k = next((k for _, k in cands if len((L, R)[k]) >= 2), None)
    if ref_k is None:
        return [L, R]
    ref, other = (L, R) if ref_k == 0 else (R, L)
    sgn = -1.0 if ref_k == 0 else 1.0    # 기준이 왼쪽 줄이면 반대 줄은 오른쪽 (− 옆)
    keep = []
    for j in other:
        off, ins = _row_offset(cones[ref], cones[j], ext)
        if off is None:
            keep.append(j)
        elif abs(off) < row_tol:
            ref.insert(ins, j)
        elif sgn * off < min_row_sep:
            continue
        else:
            keep.append(j)
    return [ref, keep] if ref_k == 0 else [keep, ref]


def _chain_normals(chain):
    """콘 배열의 진행 방향 단위벡터."""
    if len(chain) < 2:
        return np.tile([1.0, 0.0], (len(chain), 1))
    d = np.gradient(chain, axis=0)
    return d / np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))


def _offset_row(chain, sgn, half_gap):
    t = _chain_normals(chain)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    return chain + sgn * half_gap * nrm


def center_path(left, right, half_gap=0.25, pair_max=0.0):
    """왼쪽/오른쪽 콘 줄에서 중앙 경로 생성.
    pair_max > 0: 반대 줄 가장 가까운 콘이 이보다 멀면 짝짓지 않고 자기 줄에서 half_gap 만큼 안쪽 점을 쓴다.
    (12-10 bag 132325 104.2 초: 왼쪽 줄 콘 4 개가 1.2 m 앞 오른쪽 콘 하나와 짝지어져 중앙점이 왼쪽 줄 위로)"""
    pts = []
    if len(left) and len(right):
        lo, ro = _offset_row(left, -1.0, half_gap), _offset_row(right, 1.0, half_gap)
        for k, a in enumerate(left):
            d = np.hypot(*(right - a).T)
            i = int(np.argmin(d))
            pts.append(lo[k] if pair_max > 0 and d[i] > pair_max else 0.5 * (a + right[i]))
        for k, b in enumerate(right):
            d = np.hypot(*(left - b).T)
            i = int(np.argmin(d))
            pts.append(ro[k] if pair_max > 0 and d[i] > pair_max else 0.5 * (b + left[i]))
    elif len(left) or len(right):
        chain, sgn = (left, -1.0) if len(left) else (right, 1.0)
        pts = list(_offset_row(chain, sgn, half_gap))
    else:
        return None
    pts = np.array(pts)
    pts = pts[np.argsort(np.hypot(pts[:, 0], pts[:, 1]))]
    keep = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - keep[-1])) > 0.05:
            keep.append(p)
    return np.array(keep)


def _point_at_range(a, b, r):
    """선분 a→b 위에서 원점과 거리 r 인 점 (|a| <= r <= |b| 가정). 못 찾으면 b."""
    d = b - a
    qa, qb, qc = float(d @ d), 2.0 * float(a @ d), float(a @ a) - r * r
    disc = qb * qb - 4 * qa * qc
    if qa < 1e-12 or disc < 0:
        return b
    t = (-qb + math.sqrt(disc)) / (2 * qa)
    return a + min(1.0, max(0.0, t)) * d


def pursue(path, lookahead, wheelbase, max_steer):
    """Pure Pursuit 조향각 계산."""
    ahead = path[path[:, 0] > 0.05]
    if len(ahead) == 0:
        return None, None
    da = np.hypot(ahead[:, 0], ahead[:, 1])
    i = np.nonzero(da >= lookahead)[0]
    if len(i):
        # 경로 점이 띄엄띄엄이라 "lookahead 넘는 첫 점"을 쓰면 점이 생기고 사라질 때마다 목표가 튐
        # → 그 앞 점과의 선분 위에서 차와 정확히 lookahead 거리인 점으로 보간
        b = ahead[i[0]]
        a = ahead[i[0] - 1] if i[0] > 0 else np.zeros(2)
        tgt = _point_at_range(a, b, lookahead)
    else:
        tgt = ahead[-1]
    ld = max(1e-3, float(np.hypot(*tgt)))
    alpha = math.atan2(tgt[1], tgt[0])
    delta = math.atan2(2.0 * wheelbase * math.sin(alpha), ld)
    return max(-max_steer, min(max_steer, delta)), tgt


class ConeCourse:

    def __init__(self, wheelbase=0.26, roi_x=(-0.3, 2.0), roi_y=1.2, lookahead=0.5,
                 half_gap=0.25, min_cones=1, exit_distance=0.6, seen_x=-0.05, speed=0.5, max_steer=0.349,
                 steer_filter=0.5, arm_distance=3.0, require_yolo=True, link_max=0.7,
                 max_turn_deg=75.0, cone_map=None, min_cam_cones=1, blind_speed=0.25,
                 steer_gain=1.0, start_dist=0.8, start_max_y=0.6, max_steer_step=0.0,
                 lock_sides=False, entry_left_dist=0.0, entry_left_max_y=0.0, body=None, min_target_x=0.0,
                 min_row_sep=0.0, row_tol=0.12, pair_max=0.0, lidar_create=False,
                 lidar_create_max_x=1.2, seen_max_y=0.0, lidar_create_max_y=0.0, blind_exit_distance=0.0,
                 collision_horizon=0.0, cone_clearance=0.06, require_entry_target=False,
                 collision_stop_horizon=0.0, collision_crawl_speed=0.10, max_steer_left=None,
                 entry_speed=0.0, entry_speed_distance=0.0, entry_straight=0.0):
        self.L = wheelbase
        self.body = body   # (x_min, x_max, half_w) 차 몸통. 그 안의 콘은 무시 (drop_body)
        self.collision_horizon = collision_horizon
        self.collision_stop_horizon = collision_stop_horizon
        self.collision_crawl_speed = collision_crawl_speed
        self.cone_clearance = cone_clearance
        self.require_entry_target = require_entry_target
        self.entry_target_acquired = False
        self.entry_blocked = False
        # 시작 뒤 이 거리(m) 안에서 한 줄만 보이면 그 줄을 '왼쪽 줄'로 본다 (0 = 끔).
        # 코스: 통로 첫 줄은 왼쪽 줄이 먼저 보이고 오른쪽 줄은 가려지거나 멀다. 그 줄이 차 오른쪽에 있으면
        # 예전엔 오른쪽 줄로 보고 그 왼쪽(통로 바깥)으로 갔다 (12-08 bag 184830 90 초)
        self.entry_left_dist = entry_left_dist
        # entry_left 는 그 줄의 가장 가까운 콘이 차 오른쪽 이 안(|y| m)일 때만. 더 오른쪽이면 진짜 오른쪽 줄. 0 = 제한 없음
        # (12-14 bag 141201 86.8 초: 오른쪽 줄 첫 콘 (1.31, -0.50) 을 왼쪽 줄로 보고 바로 오른쪽 최대 조향 → 콘 앞에서 너무 일찍 꺾음.
        #  맞았던 경우: 132325 -0.09, 135651 -0.38, 135218 -0.39)
        self.entry_left_max_y = entry_left_max_y
        # 경로 목표점이 이보다 가까우면(차 바로 앞) 경로 없음으로 본다. 12-09 bag 235735 89.1~90.2 초: 마지막 콘 옆에서
        # 목표가 (0.07, +0.03) 까지 줄어 조향이 −0.43 → +0.34 로 튐 (우회전해야 할 곳에서 왼쪽)
        self.min_target_x = min_target_x
        # 줄 정리 (_fix_rows): 반대 줄 콘이 기준 줄에서 min_row_sep 안 (통로 쪽) 이면 같은 줄/잡음. 0 = 끔
        self.min_row_sep = min_row_sep
        self.row_tol = row_tol
        self.pair_max = pair_max     # center_path 짝 최대 거리. 0 = 제한 없음
        # 주행 중(시작 뒤)엔 카메라와 안 맞은 LiDAR 군집도 새 콘으로 (지도 min_hits 는 그대로).
        # 12-10 bag 132325 101~104 초: 오른쪽 줄은 카메라 화각 밖이라 LiDAR 로만 보였는데 지도에 안 들어가
        # 왼쪽 줄 하나로만 경로 → 휘는 왼쪽 줄에 붙어 충돌. 시작 판단은 여전히 카메라 콘만
        self.lidar_create = lidar_create
        # LiDAR 새 콘은 이 거리(뒷바퀴 기준 x) 안에서만. 종료 판단(앞에 콘 보임)에는 카메라 확인 콘만 쓴다.
        # 12-10 bag 134340 104~110 초: 콘 끝난 뒤 앞쪽 물체를 LiDAR 콘으로 계속 등록 → 종료 안 하고 직진, 우커브 놓침
        self.lidar_create_max_x = lidar_create_max_x
        # LiDAR 만으로 새 콘을 만드는 좌우 범위 (|y| m). 0 = 제한 없음.
        # (12-14 bag 135218 138.1 초: 콘 줄 끝에서 왼쪽 0.67~1.0 m 의 벽 쪽 물체를 콘으로 등록 → 왼쪽 줄이 왼쪽으로 꺾여
        #  경로가 왼쪽 → 우회전해야 할 곳에서 좌회전)
        self.lidar_create_max_y = lidar_create_max_y
        # 종료 판단에 세는 콘의 좌우 범위 (0 = 제한 없음). 12-10 bag 134340 105~108.5 초: 통로 밖 왼쪽 0.6 m 콘 하나 때문에
        # 3.5 초 더 콘 모드로 직진 → 우커브 놓침
        self.seen_max_y = seen_max_y
        # 갈 목표점이 없는 상태(콘이 다 차 옆·뒤)가 이 거리(m) 이어지면 종료 → 차선 주행. 시작 뒤 0.5 m 지나서만. 0 = 끔
        # 12-10 bag 135651 87.1~90.0 초: 마지막 콘 옆에서 옆 콘으로 만든 경로로 +0.45 왼쪽 최대 → 트랙 밖으로, 종료는 3 초 뒤
        self.blind_exit_distance = blind_exit_distance
        self.blind_s = None
        self.start_s = -1e9
        self.max_steer_step = max_steer_step   # 한 틱 조향 변화 상한 (rad). 0 = 제한 없음
        self.lock_sides = lock_sides
        self.roi_x = roi_x
        self.roi_y = roi_y
        self.lookahead = lookahead
        self.half_gap = half_gap
        self.min_cones = min_cones
        self.start_dist = start_dist
        self.start_max_y = start_max_y
        self.steer_gain = steer_gain
        self.exit_distance = exit_distance
        self.seen_x = seen_x
        self.speed = speed
        self.entry_speed = entry_speed
        self.entry_speed_distance = entry_speed_distance
        # 콘 시작 뒤 이 거리(m)는 조향을 작게(직진 위주) → 조금 더 들어가서 회전 (12-14 bag 181303). 0 = 끔
        self.entry_straight = entry_straight
        self.max_steer = max_steer
        self.max_steer_left = max_steer if max_steer_left is None else max_steer_left
        self.steer_filter = steer_filter
        self.arm_distance = arm_distance
        self.require_yolo = require_yolo
        self.link_max = link_max
        self.max_turn_deg = max_turn_deg
        self.min_cam_cones = min_cam_cones
        self.blind_speed = blind_speed
        self.map = cone_map or ConeMap(wheelbase)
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

    @staticmethod
    def _row_near_y(cones, idx):
        """줄(idx)에서 가장 가까운(x 최소) 콘의 y."""
        row = np.asarray(cones)[list(idx)]
        return float(row[np.argmin(row[:, 0]), 1])

    def _sweeps_cone(self, steer, cones, horizon=None):
        horizon = self.collision_horizon if horizon is None else horizon
        if horizon <= 0 or self.body is None or not len(cones):
            return False
        rear, front, half_width = self.body
        margin = self.cone_clearance
        x, y = cones.T
        near = (x >= rear - margin) & (x <= front + horizon + margin)
        x, y = x[near], y[near]
        if not len(x):
            return False
        distance = np.linspace(0.0, horizon, 16)[:, None]
        curvature = math.tan(steer) / self.L
        yaw = distance * curvature
        if abs(curvature) < 1e-6:
            dx, dy = distance, 0.0
        else:
            dx, dy = np.sin(yaw) / curvature, (1.0 - np.cos(yaw)) / curvature
        c, s = np.cos(yaw), np.sin(yaw)
        local_x = c * (x - dx) + s * (y - dy)
        local_y = -s * (x - dx) + c * (y - dy)
        return bool(np.any((local_x >= rear - margin) & (local_x <= front + margin)
                           & (np.abs(local_y) <= half_width + margin)))

    def step(self, s, cones, steer_cmd=None, allowed=True, course_known=False, cam_count=None,
             lidar_only=None, fork_ok=True, allow_entry_left=True):
        """YOLO 확인 콘 신규 등록, LiDAR 단독 군집은 기존 콘 갱신.
        cam_count: 이번 프레임 카메라 콘 수 (None = 검사 안 함, 단독 시험용).
        fork_ok: 갈림길을 지났는지. False 면 시작하지 않는다 (이미 주행 중이면 영향 없음)."""
        ds = 0.0 if self.last_s is None else s - self.last_s
        self.entry_blocked = False
        self.last_s = s
        self.map.move(ds, self.steer if steer_cmd is None else steer_cmd)
        cones = drop_body(self._roi(cones), self.body)
        extra = drop_body(self._roi(lidar_only if lidar_only is not None else np.zeros((0, 2))), self.body)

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
                self.entry_target_acquired = False
                self.map.reset()
                self.last_seen_s = s
                # 시작할 때 조향을 0 으로 두면, 갈림길 코너에서 꺾던 차(−0.35)가 한 번에 직진으로 바뀌고
                # 한 틱 0.03 rad 씩만 돌아와 대각선으로 놓인 첫 콘 줄로 들어감 (12-08 bag 180552 71.2 초 → 73 초 콘 밀고 감)
                # → 지금 조향에서 이어서 시작
                self.steer = 0.0 if steer_cmd is None else max(-self.max_steer, min(self.max_steer_left, float(steer_cmd)))
                self.start_s = s
                self.blind_s = None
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
            near = extra[:, 0] <= self.lidar_create_max_x
            if self.lidar_create_max_y > 0:
                near &= np.abs(extra[:, 1]) <= self.lidar_create_max_y
            if self.lidar_create:
                self.map.add(extra[near], create=True, cam=False)
                self.map.add(extra[~near], create=False, cam=False)
            else:
                self.map.add(extra, create=False, cam=False)

        # 지도 콘에는 몸통 필터를 쓰지 않는다 (입력 콘·LiDAR 점은 이미 걸렀음 → 차체 오검출은 지도에 안 들어감).
        # 12-09 bag 235735 86.6~88 초: 차 오른쪽 앞 모서리에 붙은 진짜 콘 (0.33, −0.12) 이 몸통 안이라 빠져
        # 어느 줄에도 없음 → 먼 콘 (0.92, −0.23) 이 왼쪽 줄로 붙어 경로가 오른쪽 → 그 콘을 그대로 밀고 감
        known = self.map.vehicle_cones()
        sides = self.map.sides() if self.lock_sides else None
        from_map = len(known) > 0
        if not from_map and len(cones):
            known, sides = cones, None
        nearby_cones = np.vstack((known, cones, extra))
        seen_pts = known[self.map.cam_flags()] if from_map else known

        # (12-09) 차 옆에서 지나가는 콘(x ≈ 0)까지 "보인다"로 세면 마지막 쌍 옆에서 직진(blind)으로 0.8 m 더 가다
        # 종료 → 콘 뒤 우커브를 놓침 (bag 200550 92.8~97.5 초). 앞쪽(seen_x 보다 앞) 콘만 센다
        ahead = seen_pts[:, 0] > self.seen_x if len(seen_pts) else np.zeros(0, bool)
        if self.seen_max_y > 0 and len(seen_pts):
            ahead &= np.abs(seen_pts[:, 1]) <= self.seen_max_y
        if bool(ahead.any()):
            self.last_seen_s = s
        elif s - self.last_seen_s > self.exit_distance:
            self.active = False
            self.reason = 'exit'
            return None

        self.left, self.right, li, ri = build_chains(known, self.link_max, self.max_turn_deg,
                                                     sides=sides, return_idx=True,
                                                     min_row_sep=self.min_row_sep, row_tol=self.row_tol)
        self.reason = 'follow'
        if (allow_entry_left and s - self.start_s < self.entry_left_dist and not len(li) and len(ri)
                and (self.entry_left_max_y <= 0 or self._row_near_y(known, ri) > -self.entry_left_max_y)):
            # 시작 직후 오른쪽 줄만 잡힘 = 사실은 통로 왼쪽 줄 → 그 줄을 왼쪽으로 고정하고,
            # 그 오른쪽에 있는 나머지 콘으로 오른쪽 줄을 다시 찾는다
            fix = np.zeros(len(known), int) if sides is None else np.array(sides, int)
            fix[ri] = 1
            self.left, self.right, li, ri = build_chains(known, self.link_max, self.max_turn_deg,
                                                         sides=fix, return_idx=True,
                                                         min_row_sep=self.min_row_sep, row_tol=self.row_tol)
            self.reason = 'entry_left'
        # 표는 두 줄이 다 2개 이상 보일 때만. 한 줄만 보이면 반대 줄 콘을 끌어와 잘못 고정하기 쉬움
        if from_map and self.lock_sides and len(li) >= 2 and len(ri) >= 2:
            vote = np.zeros(len(known), int)
            vote[li] = 1
            vote[ri] = -1
            self.map.vote_sides(vote)
        self.path = center_path(self.left, self.right, self.half_gap, self.pair_max)
        self.target = None
        delta = None

        if self.path is not None:
            delta, tgt = pursue(self.path, self.lookahead, self.L, math.inf)
            if delta is not None:
                self.target = tgt
                if float(tgt[0]) < self.min_target_x:
                    delta = None

        speed = self.speed
        if self.entry_speed > 0 and s - self.start_s < self.entry_speed_distance:
            speed = min(speed, self.entry_speed)
        valid_target = delta is not None
        if not valid_target:
            if self.require_entry_target and not self.entry_target_acquired:
                self.reason = 'waiting_entry_target'
                self.entry_blocked = self._sweeps_cone(steer_cmd if steer_cmd is not None else 0.0, nearby_cones)
                return None
            # 앞에 갈 점이 없음 (콘이 차 옆·뒤로 지나감, 잠깐 놓침) → 서지 말고 직진 쪽으로 풀며 서행.
            # speed 0 이면 거리가 안 늘어 exit 판정을 못 해서 그 자리에 계속 서 있게 된다.
            if self.blind_s is None:
                self.blind_s = s
            # 0.6 m 보다 앞에 카메라 확인 콘이 남아 있으면(콘 구간 중간에 목표점을 잠깐 잃음) 종료 안 함 (시뮬 잡음 0.06 m 에서 2 m 일찍 종료)
            far_left = len(seen_pts) and bool((seen_pts[:, 0] > 0.6).any())
            if (self.blind_exit_distance > 0 and s - self.blind_s >= self.blind_exit_distance
                    and s - self.start_s > 0.5 and not far_left):
                if self._sweeps_cone(self.steer, nearby_cones) or self._sweeps_cone(0.0, nearby_cones):
                    self.reason = 'cone_stop'
                    return 0.0, self.steer
                self.active = False
                self.reason = 'blind_exit'
                self.blind_s = None
                return None
            delta = 0.0
            speed = min(speed, self.blind_speed)
        else:
            if self.require_entry_target and not self.entry_target_acquired and steer_cmd is not None:
                # Do not keep turning out of the cone corridor at handoff.
                self.steer = (float(np.clip(steer_cmd, -self.max_steer, self.max_steer_left))
                              if steer_cmd * delta >= 0.0 else 0.0)
            self.entry_target_acquired = True
            self.blind_s = None
            # S 가 완만해서 PP 그대로면 과하게 꺾음 → gain 으로 줄이고 max_steer 로 자름
            delta = max(-self.max_steer, min(self.max_steer_left, delta * self.steer_gain))
            if self.entry_straight > 0 and s - self.start_s < self.entry_straight:
                delta *= 0.3

        step = self.steer_filter * (delta - self.steer)
        if self.max_steer_step > 0:
            step = max(-self.max_steer_step, min(self.max_steer_step, step))
        next_steer = self.steer + step
        stop_horizon = self.collision_horizon
        if self._sweeps_cone(next_steer, nearby_cones):
            # 계획한 쪽을 줄여도 막히면 반대 방향의 짧은 전진도 검사한다.
            # 경로를 잃은 상태에서는 반대쪽으로 새로 꺾지 않는다.
            candidates = (next_steer * 0.5, 0.0)
            if valid_target:
                away = self.max_steer_left if delta < 0 else -self.max_steer
                candidates += (away * 0.25, away * 0.5, away * 0.75, away)
            safe_steer = next((angle for angle in candidates
                               if not self._sweeps_cone(angle, nearby_cones)), None)
            if safe_steer is None:
                if valid_target and 0 < self.collision_stop_horizon < stop_horizon:
                    self.reason = 'cone_crawl'
                    speed = min(speed, self.collision_crawl_speed)
                    stop_horizon = self.collision_stop_horizon
                else:
                    self.reason = 'cone_stop'
                    return 0.0, self.steer
            else:
                self.reason = 'cone_clearance'
                correction = self.steer_filter * (safe_steer - self.steer)
                if self.max_steer_step > 0:
                    correction = float(np.clip(correction, -self.max_steer_step, self.max_steer_step))
                next_steer = self.steer + correction
                if safe_steer * delta < 0 and 0 < self.collision_stop_horizon < stop_horizon:
                    speed = min(speed, self.collision_crawl_speed)
                    stop_horizon = self.collision_stop_horizon
        if self._sweeps_cone(next_steer, nearby_cones, stop_horizon) or (
                steer_cmd is not None and self._sweeps_cone(steer_cmd, nearby_cones, stop_horizon)):
            self.reason = 'cone_stop'
            speed = 0.0
        self.steer = next_steer
        return speed, self.steer
