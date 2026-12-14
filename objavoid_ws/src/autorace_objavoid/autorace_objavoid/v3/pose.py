"""차 자세 (x, y, yaw) 적분. /odom·/imu 가 없어서 우리 센서로 만든다.

속도: speed_source = 'cmd' (명령 속도 × cmd_scale, 1 차 지연) / 'lidar' (/lidar/speed × lidar_scale, 끊기면 cmd) / 'encoder'.
방향: LiDAR odom 의 yaw_rate (유효할 때), 아니면 속도·조향각으로 계산한 yaw_rate.
12-14 bag 184302 에서 LiDAR 속도는 엔코더·명령의 0.4 배라 아직 못 믿음 → 기본은 cmd. 보정 계수로 맞춘다.
"""

import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Pose:
    def __init__(self, wheelbase=0.26, speed_source='cmd', cmd_scale=0.9, cmd_tau=0.3, lidar_scale=1.0,
                 enc_scale=1.0, yaw_from_lidar=True, yaw_scale=1.0, steer_gain=1.0, cmd_timeout=0.3,
                 lidar_timeout=0.5):
        self.L = wheelbase
        self.speed_source = speed_source
        self.cmd_scale, self.cmd_tau = cmd_scale, cmd_tau
        self.lidar_scale, self.enc_scale = lidar_scale, enc_scale
        self.yaw_from_lidar, self.yaw_scale, self.steer_gain = yaw_from_lidar, yaw_scale, steer_gain
        self.cmd_timeout, self.lidar_timeout = cmd_timeout, lidar_timeout
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = 0.0
        self.v = 0.0                    # 추정 전진 속도 (m/s)
        self.wz = 0.0                   # 추정 yaw rate (rad/s)
        self.t = None
        self.cmd = (0.0, 0.0, -1e9)     # speed, steer, 도착 시각
        self.lidar = (0.0, 0.0, False, -1e9)   # speed, yaw_rate, valid, 도착 시각
        self.enc = (0.0, -1e9)
        self.dist = 0.0

    def on_cmd(self, now, speed, steer):
        self.cmd = (max(0.0, float(speed)), float(steer), now)

    def on_lidar(self, now, speed, yaw_rate, valid):
        self.lidar = (float(speed), float(yaw_rate), bool(valid), now)

    def on_encoder(self, now, speed):
        self.enc = (float(speed), now)

    def update(self, now):
        """now 까지 적분. 반환 (x, y, yaw)."""
        if self.t is None:
            self.t = now
            return self.x, self.y, self.yaw
        dt = min(0.2, max(0.0, now - self.t))
        self.t = now
        cs, steer, ct = self.cmd
        cmd_fresh = now - ct < self.cmd_timeout
        target = cs * self.cmd_scale if cmd_fresh else 0.0
        ls, lw, lvalid, lt = self.lidar
        lidar_fresh = lvalid and now - lt < self.lidar_timeout
        es, et = self.enc
        if self.speed_source == 'lidar' and lidar_fresh:
            self.v = max(0.0, ls * self.lidar_scale)
        elif self.speed_source == 'encoder' and now - et < 0.3:
            self.v = max(0.0, es * self.enc_scale)
        else:
            self.v += (target - self.v) * min(1.0, dt / max(1e-3, self.cmd_tau))
        if self.yaw_from_lidar and lidar_fresh:
            self.wz = lw * self.yaw_scale
        else:
            self.wz = self.v * math.tan(steer * self.steer_gain) / self.L
        mid = self.yaw + 0.5 * self.wz * dt
        self.x += self.v * dt * math.cos(mid)
        self.y += self.v * dt * math.sin(mid)
        self.yaw = wrap(self.yaw + self.wz * dt)
        self.dist += self.v * dt
        return self.x, self.y, self.yaw
