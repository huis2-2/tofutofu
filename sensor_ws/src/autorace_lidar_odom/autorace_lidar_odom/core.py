"""LiDAR 스캔 매칭(ICP)으로 차량 속도 추정.

엔코더가 주행 중에는 실제의 절반쯤, 감속 중에는 0.4~1.0 m/s 빠르게 읽혀서 (12-09 bag 131343·133146·135114
비교) 그 검증·대체용. 연속한 두 스캔을 맞춰 이동량을 구한다: 새 스캔 점 p 에 대해 R p + t ≈ 이전 스캔.
(R, t) = 이전 차량 좌표계에서 본 새 차량 자세 → 전진 속도 = t_x / dt, 회전 속도 = yaw(R) / dt.

긴 복도처럼 진행 방향으로 특징이 없으면 전진 이동이 정해지지 않는다 → 점 법선의 진행 방향 성분
(fwd_info) 이 작으면 valid=False.
"""
import math

import numpy as np
from scipy.spatial import cKDTree


def scan_to_points(ranges, angle_min, angle_inc, range_min=0.15, range_max=8.0,
                   lidar_x=0.26, lidar_yaw=math.pi, flip=False):
    """LaserScan → 차량 좌표 (x 앞, y 왼쪽) (N,2). cone_ws 와 같은 장착 파라미터."""
    r = np.asarray(ranges, np.float64)
    a = angle_min + angle_inc * np.arange(len(r))
    if flip:
        a = -a
    a = a + lidar_yaw
    ok = np.isfinite(r) & (r > range_min) & (r < range_max)
    r, a = r[ok], a[ok]
    return np.column_stack([lidar_x + r * np.cos(a), r * np.sin(a)])


def normals(pts, k=6):
    """각 점 주변 k 개로 구한 법선 (N,2). 점이 k 개보다 적으면 0."""
    if len(pts) <= k:
        return np.zeros_like(pts)
    _, idx = cKDTree(pts).query(pts, k=k)
    nb = pts[idx] - pts[idx].mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', nb, nb)
    _, vec = np.linalg.eigh(cov)
    return vec[:, :, 0]   # 가장 작은 고유값 방향 = 법선


def _rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def icp(ref, cur, init=(0.0, 0.0, 0.0), iters=25, max_dist=0.25, trim=0.8, tree=None):
    """R(th) cur + t ≈ ref 인 (tx, ty, th), 대응 인덱스, 잔차를 반환. 점이 부족하면 None."""
    tree = tree if tree is not None else cKDTree(ref)
    tx, ty, th = init
    d = idx = keep = None
    for _ in range(iters):
        p = cur @ _rot(th).T + (tx, ty)
        d, idx = tree.query(p, distance_upper_bound=max_dist)
        ok = np.isfinite(d)
        if ok.sum() < 20:
            return None
        cut = np.quantile(d[ok], trim)
        keep = ok & (d <= cut)
        if keep.sum() < 20:
            return None
        a, b = p[keep], ref[idx[keep]]
        ac, bc = a.mean(0), b.mean(0)
        h = (a - ac).T @ (b - bc)
        dth = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        r = _rot(dth)
        dt = bc - r @ ac
        # 누적: 새 변환 = (r, dt) ∘ (R(th), t)
        t_new = r @ np.array([tx, ty]) + dt
        tx, ty, th = float(t_new[0]), float(t_new[1]), th + dth
        if abs(dth) < 1e-5 and np.hypot(*dt) < 1e-5:
            break
    return (tx, ty, th), idx, keep, d


class LidarOdom:
    def __init__(self, min_points=80, max_dist=0.25, trim=0.8, iters=25,
                 max_rmse=0.03, min_inlier=0.5, min_fwd_info=0.08, max_speed=3.0, max_dt=0.3):
        self.min_points = min_points
        self.max_dist = max_dist
        self.trim = trim
        self.iters = iters
        self.max_rmse = max_rmse
        self.min_inlier = min_inlier
        self.min_fwd_info = min_fwd_info
        self.max_speed = max_speed
        self.max_dt = max_dt
        self.prev = None          # (t, pts, tree, normals)
        self.vel = (0.0, 0.0, 0.0)   # 직전 (vx, vy, w): 다음 ICP 초기값

    def reset(self):
        self.prev = None
        self.vel = (0.0, 0.0, 0.0)

    def step(self, t, pts):
        """t: 스캔 시각(s), pts: 차량 좌표 점. 반환 dict 또는 첫 스캔·점 부족이면 None.

        speed: 전진 m/s (후진 -), yaw_rate: rad/s (왼쪽 +), valid: 믿을 만한지,
        inlier, rmse, fwd_info: 판정 근거.
        """
        if len(pts) < self.min_points:
            self.prev = None
            return None
        tree = cKDTree(pts)
        prev, self.prev = self.prev, (t, pts, tree)
        if prev is None:
            return None
        dt = t - prev[0]
        if not (0.0 < dt <= self.max_dt):
            self.vel = (0.0, 0.0, 0.0)
            return None
        vx, vy, w = self.vel
        res = icp(prev[1], pts, (vx * dt, vy * dt, w * dt), self.iters, self.max_dist, self.trim, prev[2])
        if res is None:
            return {'speed': float('nan'), 'yaw_rate': float('nan'), 'valid': False,
                    'inlier': 0.0, 'rmse': float('nan'), 'fwd_info': 0.0, 'dt': dt}
        (tx, ty, th), idx, keep, d = res
        inlier = float(keep.sum()) / len(pts)
        rmse = float(np.sqrt(np.mean(d[keep] ** 2)))
        n = normals(prev[1])[idx[keep]]
        fwd_info = float(np.mean(n[:, 0] ** 2))   # 0 = 진행 방향을 잡아줄 면이 없음, 1 = 모두 정면 벽
        speed, yaw_rate = tx / dt, th / dt
        valid = (rmse <= self.max_rmse and inlier >= self.min_inlier
                 and fwd_info >= self.min_fwd_info and abs(speed) <= self.max_speed)
        self.vel = (speed, ty / dt, yaw_rate) if valid else (0.0, 0.0, 0.0)
        return {'speed': speed, 'yaw_rate': yaw_rate, 'valid': valid,
                'inlier': inlier, 'rmse': rmse, 'fwd_info': fwd_info, 'dt': dt}
