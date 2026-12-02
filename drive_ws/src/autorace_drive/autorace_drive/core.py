"""조향각 → 서보 µs, 엔코더 속도 PID → ESC µs. ROS / 하드웨어 무관."""

from dataclasses import dataclass


@dataclass
class SteerParams:
    center_us: float = 1660.0
    left_us: float = 2000.0      # 최대 왼쪽 펄스
    right_us: float = 1400.0     # 최대 오른쪽 펄스
    max_left_rad: float = 0.349  # left_us 일 때 앞바퀴 각도 (실측 20도)
    max_right_rad: float = 0.401  # 실측 23도
    trim_us: float = 0.0


def steer_to_us(angle, p: SteerParams):
    """angle rad (+ 왼쪽) → µs (선형, 좌우 따로)."""
    if angle >= 0:
        r = min(1.0, angle / p.max_left_rad)
        us = p.center_us + r * (p.left_us - p.center_us)
    else:
        r = min(1.0, -angle / p.max_right_rad)
        us = p.center_us - r * (p.center_us - p.right_us)
    return us + p.trim_us


def steer_ratio(us, p: SteerParams):
    """drive_record.py 와 같은 -1(오른쪽) ~ +1(왼쪽) 비율."""
    if us >= p.center_us:
        return (us - p.center_us) / (p.left_us - p.center_us)
    return -(p.center_us - us) / (p.center_us - p.right_us)


@dataclass
class SpeedParams:
    neutral_us: float = 1680.0   # 실측 정지
    deadband_us: float = 85.0    # 실측: 1765 부터 바퀴가 돎
    kff: float = 120.0           # µs per m/s (피드포워드, 실측)
    kp: float = 80.0
    ki: float = 120.0
    kd: float = 0.0
    i_limit: float = 120.0       # 적분 항 최대 µs
    max_forward_us: float = 1950.0
    brake_us: float = 1580.0     # 정지 명령 + 아직 움직이면 브레이크 (ESC 역방향 = 브레이크)
    brake_speed: float = 0.10    # 이 속도 이상일 때만 브레이크
    accel: float = 1.5           # 목표 속도 증가율 제한 m/s^2
    throttle_slew: float = 300.0  # 출력 µs 증가율 제한 µs/s (감소는 즉시). 급발진 방지. 0 = 끔
    i_band: float = 0.25         # 목표보다 이만큼 이상 느릴 때(가속 중)는 적분 안 함 → 목표 초과 방지
    stop_speed: float = 0.02     # 목표가 이보다 작으면 정지
    open_loop: bool = False      # 엔코더 없을 때 피드포워드만


class SpeedPID:

    def __init__(self, p: SpeedParams):
        self.p = p
        self.i = 0.0
        self.prev_err = 0.0
        self.target = 0.0
        self.out_us = p.neutral_us

    def reset(self):
        self.i = 0.0
        self.prev_err = 0.0

    def step(self, target, measured, dt, encoder_ok=True):
        p = self.p
        if target > self.target:
            target = min(target, self.target + p.accel * dt)
        self.target = target
        if target < p.stop_speed:
            self.reset()
            self.out_us = p.neutral_us
            if encoder_ok and measured > p.brake_speed:
                return p.brake_us
            return p.neutral_us
        ff = p.neutral_us + p.deadband_us + p.kff * target
        if p.open_loop or not encoder_ok:
            self.reset()
            return self._slew(min(p.max_forward_us, ff), dt)
        err = target - measured
        d = (err - self.prev_err) / dt if dt > 0 else 0.0
        self.prev_err = err
        raw = ff + p.kp * err + self.i + p.kd * d
        # 적분 누적(windup) 방지: 출발 직후(엔코더가 아직 0 근처), 가속 중(오차가 i_band 이상),
        # 출력이 상한에 걸린 동안은 적분하지 않는다 → 출발할 때 적분이 쌓여 목표보다 튀어 나가던 문제
        saturated = raw >= p.max_forward_us and err > 0
        if measured > p.brake_speed and not saturated and err < p.i_band:   # 너무 빠를 땐 항상 적분
            self.i = max(-p.i_limit, min(p.i_limit, self.i + p.ki * err * dt))
        us = ff + p.kp * err + self.i + p.kd * d
        # 전진 중에는 중립 아래로 내리지 않음 (감속은 중립 + 마찰로)
        return self._slew(max(p.neutral_us, min(p.max_forward_us, us)), dt)

    def _slew(self, us, dt):
        """출력 µs 증가를 throttle_slew 로 제한. 정지 상태에서는 바퀴가 도는 문턱(neutral+deadband)까지는 바로."""
        p = self.p
        start = p.neutral_us + p.deadband_us
        prev = max(self.out_us, start) if us >= start else self.out_us
        if p.throttle_slew > 0 and us > prev:
            us = min(us, prev + p.throttle_slew * dt)
        self.out_us = us
        return us
