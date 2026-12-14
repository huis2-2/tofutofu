"""v3 오프라인 시뮬레이터: 도로 좌표 = 세계 좌표. 자전거 모델 + LiDAR 레이캐스트 + 카메라 바닥 자국.
장애물 박스는 (s0, s1, d0, d1). 테스트와 수동 실행(python3 test/sim_v3.py)에 쓴다."""

import math

import numpy as np

from autorace_objavoid.v3.mission import DONE, RUN, AvoidV3
from autorace_objavoid.v3.planner import PlanParams, body_gaps


def ray_box(ox, oy, dx, dy, b):
    s0, s1, d0, d1 = b
    tmin, tmax = 0.0, 1e9
    for o, dd, lo, hi in ((ox, dx, s0, s1), (oy, dy, d0, d1)):
        if abs(dd) < 1e-12:
            if o < lo or o > hi:
                return None
        else:
            t1, t2 = (lo - o) / dd, (hi - o) / dd
            if t1 > t2:
                t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin if tmin > 0 else None


class Sim:
    def __init__(self, boxes, walls=True, start=(0.0, 0.62, 0.0), lane_idx=1, speed_scale=1.0, yaw_scale=1.0,
                 steer_gain=1.0, seed=0, params=None, wheelbase=0.26, lidar_noise=0.005, lidar_yaw_noise=0.0):
        self.rng = np.random.default_rng(seed)
        self.boxes = list(boxes)
        self.walls = [(-5.0, 30.0, 1.2, 1.3), (-5.0, 30.0, -1.3, -1.2)] if walls else []
        self.x, self.y, self.yaw = start
        self.v = 0.0
        self.delta = 0.0
        self.L = wheelbase
        self.speed_scale, self.yaw_scale, self.steer_gain = speed_scale, yaw_scale, steer_gain
        self.noise, self.yaw_noise = lidar_noise, lidar_yaw_noise
        self.lane_idx = lane_idx
        self.av = AvoidV3(**(params or {}))
        self.t = 0.0
        self.min_gap = np.inf
        self.stopped = 0.0
        self.log = []
        self.pp = self.av.planner.p

    def scan(self):
        ox = self.x + math.cos(self.yaw) * 0.26
        oy = self.y + math.sin(self.yaw) * 0.26
        pts = []
        for ang in np.deg2rad(np.arange(-180, 180, 1.0)):
            a = self.yaw + ang
            dx, dy = math.cos(a), math.sin(a)
            best = None
            for b in self.boxes + self.walls:
                r = ray_box(ox, oy, dx, dy, b)
                if r is not None and (best is None or r < best):
                    best = r
            if best is not None and best < 3.0:
                r = best + self.rng.normal(0, self.noise)
                # 차량 좌표 (뒷축 원점)
                wx, wy = ox + r * dx - self.x, oy + r * dy - self.y
                c, s = math.cos(-self.yaw), math.sin(-self.yaw)
                pts.append((c * wx - s * wy, s * wx + c * wy))
        return np.array(pts).reshape(-1, 2)

    def camera(self):
        out = []
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        for b in self.boxes:
            wx, wy = b[0] - self.x, 0.5 * (b[2] + b[3]) - self.y
            vx, vy = c * wx - s * wy, s * wx + c * wy
            if 0.2 < vx < 1.8 and abs(math.atan2(vy, vx)) < 0.6:
                out.append((vx, vy - 0.15, vy + 0.15))
        return np.array(out).reshape(-1, 3)

    def run(self, t_max=40.0, lane_steer=0.0, armed=True, v_lane=0.3):
        av = self.av
        dt, last_scan = 1.0 / 30.0, -1.0
        pts, scan_t = np.zeros((0, 2)), 0.0
        cmd_v, cmd_steer = v_lane, lane_steer
        while self.t < t_max:
            self.t += dt
            if self.t - last_scan >= 0.1:
                pts, scan_t, last_scan = self.scan(), self.t, self.t
            av.pose.on_cmd(self.t, cmd_v, cmd_steer)
            av.pose.update(self.t)
            lane = {'lane_idx': self.lane_idx, 'lat': 0.0, 'heading': 0.0}
            res = av.step(self.t, pts, scan_t, self.camera(), armed, lane, cmd_steer)
            if res.speed is None:
                cmd_v, cmd_steer = (v_lane if res.state != DONE else v_lane), (lane_steer if res.state != DONE else 0.0)
                if res.state == DONE:
                    pass
            else:
                cmd_v, cmd_steer = res.speed, res.steer
            # 차량 동역학: 속도 1 차 지연, 조향 변화율 제한 (실제 속도/조향은 보정 계수만큼 다름)
            self.v += (cmd_v * self.speed_scale - self.v) * min(1.0, dt / 0.3)
            want = cmd_steer * self.steer_gain
            self.delta += float(np.clip(want - self.delta, -1.5 * dt, 1.5 * dt))
            wz = self.v * math.tan(self.delta) / self.L
            self.x += self.v * dt * math.cos(self.yaw + 0.5 * wz * dt)
            self.y += self.v * dt * math.sin(self.yaw + 0.5 * wz * dt)
            self.yaw += wz * dt
            av.pose.on_lidar(self.t, self.v, wz * self.yaw_scale + self.rng.normal(0, self.yaw_noise), True)
            if self.v < 0.02 and res.state == RUN:
                self.stopped += dt
            g = body_gaps(np.array([self.x]), np.array([self.y]), np.array([self.yaw]), self.boxes, self.pp)
            if g.size:
                self.min_gap = min(self.min_gap, float(g.min()))
            self.log.append((self.t, self.x, self.y, self.yaw, self.v, res.state, res.reason))
            if res.state == DONE and self.x > max([b[1] for b in self.boxes] + [0]) + 1.2:
                break
        return self


STAGGER = [(1.6, 1.8, -0.15, 0.15), (2.5, 2.7, 0.47, 0.77), (3.4, 3.6, -0.77, -0.47),
           (4.3, 4.5, -0.15, 0.15), (5.2, 5.4, 0.47, 0.77)]

if __name__ == '__main__':
    sim = Sim(STAGGER).run()
    print('end', round(sim.t, 1), 'min_gap', round(sim.min_gap, 3), 'stopped', round(sim.stopped, 2),
          'state', sim.log[-1][5], 'x', round(sim.x, 2), 'y', round(sim.y, 2))
