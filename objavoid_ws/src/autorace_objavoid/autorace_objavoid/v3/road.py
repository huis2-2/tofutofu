"""도로 좌표 (s 전방, d 왼쪽). 활성화 순간에 고정하고, 이후 odom 자세로 변환한다.

활성화 때 차선 노드의 횡오차·방향·차로 번호로 도로 중심선과 방향을 맞춘다 (차가 비스듬히 켜져도 도로가 안 돌아가게).
  차로 번호 1 왼쪽 끝 / 2 가운데 / 3 오른쪽 끝, 차로 중심 d = (2 - 번호) × lane_width.
  lat: 차선 목표의 횡오차 (+ = 목표가 차 왼쪽), heading: 차선 방향 − 차 방향 (+ = 차로가 차 기준 왼쪽, 차는 오른쪽으로 틀어짐).
"""

import math

import numpy as np

from .pose import wrap


class Road:
    def __init__(self, pose_xyz, lane_idx=2, lat=0.0, heading=0.0, lane_width=0.62, half_width=0.93):
        x, y, yaw = pose_xyz
        self.lane_width = lane_width
        self.half_width = half_width
        self.yaw = wrap(yaw + (heading or 0.0))          # 도로 방향 (odom 기준)
        self.ux, self.uy = math.cos(self.yaw), math.sin(self.yaw)
        d0 = (2 - (lane_idx or 2)) * lane_width - (lat or 0.0)   # 활성화 순간 차의 d
        self.ox = x + self.uy * d0                        # 도로 원점 = 차 위치에서 d0 만큼 오른쪽 (s=0)
        self.oy = y - self.ux * d0

    def lane_center(self, idx):
        return (2 - idx) * self.lane_width

    def world_to_road(self, x, y):
        dx, dy = np.asarray(x) - self.ox, np.asarray(y) - self.oy
        return dx * self.ux + dy * self.uy, -dx * self.uy + dy * self.ux

    def car_state(self, pose_xyz):
        x, y, yaw = pose_xyz
        s, d = self.world_to_road(x, y)
        return float(s), float(d), wrap(yaw - self.yaw)

    def vehicle_to_road(self, pts, pose_xyz):
        """차량 좌표 점 (N,2) → 도로 좌표 (N,2) [s, d]."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if not len(pts):
            return pts
        x, y, yaw = pose_xyz
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * pts[:, 0] - s * pts[:, 1]
        wy = y + s * pts[:, 0] + c * pts[:, 1]
        rs, rd = self.world_to_road(wx, wy)
        return np.column_stack([rs, rd])
