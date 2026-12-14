"""LiDAR + 카메라 퓨전 장애물 추적 (도로 좌표).

  - 위치·크기: LiDAR 군집이 정한다 (카메라 거리는 멀수록 틀림).
  - 종류: 카메라 YOLO `fixed_obstacle` 바닥 자국이 군집 근처에 있으면 '카메라 확인'. 벽·콘·표지판을 걸러 낸다.
  - 확정 조건: 2 번 이상 관측 + (카메라 확인 또는 코앞 near_trust 안 또는 LiDAR 만으로 lidar_only_hits 번 이상).
  - 박스는 도로 축 정렬 (AABB). 실측 20 cm(s) × 30 cm(d)보다 작게 보이면 키운다 (앞면만 보이는 경우).
  - 제거: 지나감 / 미확정 오래 못 봄 / 시야 안인데 LiDAR 가 오래 못 봄 (유령).
"""

import math

import numpy as np


class Track:
    __slots__ = ('s0', 's1', 'd0', 'd1', 'raw', 'hist', 'hits', 'cam_hits', 'ok', 'last_seen', 'born', 'passed', 'id')

    def __init__(self, box, raw, now, tid):
        self.s0, self.s1, self.d0, self.d1 = box
        self.raw = raw          # 최근 관측 범위의 합집합 (s0, s1, d0, d1)
        self.hist = [raw]
        self.hits, self.cam_hits, self.ok = 1, 0, False
        self.last_seen = self.born = now
        self.passed = False
        self.id = tid

    def center(self):
        return 0.5 * (self.s0 + self.s1), 0.5 * (self.d0 + self.d1)

    def box(self):
        return self.s0, self.s1, self.d0, self.d1


def cluster_points(pts_v, pts_r, gap=0.12, min_points=3):
    """차량 좌표 점을 각도 순으로 이웃 간격 gap 으로 끊어 군집 → 같은 점의 도로 좌표 묶음 리스트."""
    if len(pts_v) < min_points:
        return []
    order = np.argsort(np.arctan2(pts_v[:, 1], pts_v[:, 0]))
    v, r = pts_v[order], pts_r[order]
    cut = np.nonzero(np.hypot(*np.diff(v, axis=0).T) > gap)[0] + 1
    return [g for g in np.split(r, cut) if len(g) >= min_points]


class ObstacleTracker:
    def __init__(self, box_len=0.20, box_wid=0.30, road_half=0.93, edge_margin=0.06, horizon=3.0,
                 behind=0.5, gap=0.12, min_points=3, max_size=0.60, assoc=0.25, blend=0.4,
                 min_hits=2, cam_match=0.30, near_trust=0.70, lidar_only_hits=6,
                 ghost_sec=1.0, unconfirmed_sec=0.6, ghost_range=(0.3, 1.5), ghost_bearing=0.5,
                 car_front=0.26, car_rear=0.08, require_camera=True, window=5, near_freeze=0.22):
        self.box_len, self.box_wid = box_len, box_wid
        self.road_half, self.edge_margin = road_half, edge_margin
        self.horizon, self.behind = horizon, behind
        self.gap, self.min_points, self.max_size = gap, min_points, max_size
        self.assoc, self.blend = assoc, blend
        self.min_hits, self.cam_match = min_hits, cam_match
        self.near_trust, self.lidar_only_hits = near_trust, lidar_only_hits
        self.ghost_sec, self.unconfirmed_sec = ghost_sec, unconfirmed_sec
        self.ghost_range, self.ghost_bearing = ghost_range, ghost_bearing
        self.car_front, self.car_rear = car_front, car_rear
        self.require_camera = require_camera
        self.window = window
        self.near_freeze = near_freeze
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.passed_count = 0
        self.version = 0     # 확정 장애물 집합이 바뀔 때마다 +1 (재계획 신호)

    # ----- 관측 → 박스 -----
    def _raw_from_cluster(self, g):
        s0, s1 = float(g[:, 0].min()), float(g[:, 0].max())
        d0, d1 = float(g[:, 1].min()), float(g[:, 1].max())
        if s1 - s0 > self.max_size or d1 - d0 > self.max_size:
            return None                       # 벽·트랙 가장자리처럼 긴 것
        return s0, s1, d0, d1

    def _expand(self, raw):
        """관측 범위 → 박스. 작게 보인 쪽만 실측 크기로 키운다 (앞면만 보이면 뒤로, 한쪽만 보이면 가운데 기준 양쪽)."""
        s0, s1, d0, d1 = raw
        if s1 - s0 < self.box_len:
            s1 = s0 + self.box_len
        if d1 - d0 < self.box_wid:
            c = 0.5 * (d0 + d1)
            d0, d1 = c - 0.5 * self.box_wid, c + 0.5 * self.box_wid
        return s0, s1, d0, d1

    def update(self, now, pts_v, pose_xyz, road, cam_foot=None, scan_fresh=True):
        """pts_v: 이번 스캔 (N,2) 차량 좌표. cam_foot: 카메라 바닥 자국 (M,3) [x, y_right, y_left] (차량 좌표) 또는 None.
        반환: 이번 스캔으로 새로 지나간(통과) 장애물 수."""
        car_s, car_d, _ = road.car_state(pose_xyz)
        newly_passed = 0
        if scan_fresh:
            pts_v = np.asarray(pts_v, np.float64).reshape(-1, 2)
            pts_r = road.vehicle_to_road(pts_v, pose_xyz)
            if len(pts_r):
                m = ((pts_r[:, 0] > car_s - self.behind) & (pts_r[:, 0] < car_s + self.horizon)
                     & (np.abs(pts_r[:, 1]) < road.half_width + self.edge_margin))
                pts_v, pts_r = pts_v[m], pts_r[m]
            cam_r = self._camera_centers(cam_foot, pose_xyz, road)
            matched = set()
            for g in cluster_points(pts_v, pts_r, self.gap, self.min_points):
                raw = self._raw_from_cluster(g)
                if raw is None:
                    continue
                box = self._expand(raw)
                t = self._associate(box)
                if t is None:
                    t = Track(box, raw, now, self.next_id)
                    self.next_id += 1
                    self.tracks.append(t)
                elif t.s0 - car_s - self.car_front < self.near_freeze:
                    t.hits += 1                # 코앞은 LiDAR 가 앞면을 못 봄(몸통 필터·최소 거리): 모양은 그대로 둠
                else:
                    # 최근 window 개 관측의 합집합: 부분만 보인 스캔이 있어도 크기를 채우고, 자세 오차가 쌓인
                    # 먼 거리 관측은 잊는다 (속도 계수가 10 % 틀려도 박스가 늘어나지 않게)
                    t.hist = (t.hist + [raw])[-self.window:]
                    u = (min(h[0] for h in t.hist), max(h[1] for h in t.hist),
                         min(h[2] for h in t.hist), max(h[3] for h in t.hist))
                    if u[1] - u[0] > self.max_size or u[3] - u[2] > self.max_size:
                        u = raw                # 서로 다른 물체가 섞였으면 새 관측으로 되돌림
                        t.hist = [raw]
                    t.raw = u
                    t.s0, t.s1, t.d0, t.d1 = self._expand(u)
                    t.hits += 1
                t.last_seen = now
                matched.add(t.id)
                c = t.center()
                if any(math.hypot(c[0] - a, c[1] - b_) < self.cam_match for a, b_ in cam_r):
                    t.cam_hits += 1
            self._confirm(car_s)
            self._ghosts(now, car_s, car_d, matched, pts_r)
        newly_passed = self._passed(car_s)
        self._drop(now, car_s)
        return newly_passed

    def _camera_centers(self, cam_foot, pose_xyz, road):
        if cam_foot is None or not len(cam_foot):
            return []
        cf = np.asarray(cam_foot, np.float64).reshape(-1, 3)
        # 앞면 중심 → 박스 중심(깊이의 절반 뒤)
        ctr = np.column_stack([cf[:, 0] + 0.5 * self.box_len, 0.5 * (cf[:, 1] + cf[:, 2])])
        r = road.vehicle_to_road(ctr, pose_xyz)
        return [tuple(p) for p in r]

    def _associate(self, box):
        cs, cd = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
        best, bd = None, self.assoc
        for t in self.tracks:
            c = t.center()
            d = math.hypot(c[0] - cs, c[1] - cd)
            if d < bd:
                best, bd = t, d
        return best

    def _confirm(self, car_s):
        changed = False
        for t in self.tracks:
            if t.ok or t.hits < self.min_hits:
                continue
            near = t.s0 - car_s - self.car_front < self.near_trust
            if (t.cam_hits >= 1 or near or not self.require_camera or t.hits >= self.lidar_only_hits):
                t.ok = True
                changed = True
        if changed:
            self.version += 1

    def _ghosts(self, now, car_s, car_d, matched, pts_r):
        """LiDAR 가 확실히 볼 자리인데 오래 못 본 박스는 지운다."""
        keep = []
        for t in self.tracks:
            gap = t.s0 - car_s - self.car_front
            bearing = abs(math.atan2(0.5 * (t.d0 + t.d1) - car_d, max(1e-3, t.s0 - car_s)))
            in_view = self.ghost_range[0] < gap < self.ghost_range[1] and bearing < self.ghost_bearing
            limit = self.ghost_sec if t.ok else self.unconfirmed_sec
            if t.id not in matched and now - t.last_seen > limit and (in_view or not t.ok):
                if t.ok:
                    self.version += 1
                continue
            keep.append(t)
        self.tracks = keep

    def _passed(self, car_s):
        n = 0
        for t in self.tracks:
            if t.ok and not t.passed and car_s - self.car_rear > t.s1 + 0.08:
                t.passed = True
                self.passed_count += 1
                n += 1
        return n

    def _drop(self, now, car_s):
        before = len(self.tracks)
        self.tracks = [t for t in self.tracks if not (car_s - self.car_rear > t.s1 + self.behind)]
        if len(self.tracks) != before:
            self.version += 1

    def boxes(self, include_passed=False):
        """확정 장애물 박스 (s0, s1, d0, d1) 리스트."""
        return [t.box() for t in self.tracks if t.ok and (include_passed or not t.passed)]
