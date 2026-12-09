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
    deadband_us: float = 40.0    # 피드포워드 시작점 (정지 마찰로는 1765 부터 돌지만, 굴러가는 중엔 1745 µs ≈ 0.4 m/s)
    kff: float = 70.0            # µs per m/s (피드포워드). 12-04 bag 162051·164418·170619 정속 구간에서 맞춤
    kp: float = 80.0
    ki: float = 120.0
    kd: float = 0.0
    i_limit: float = 120.0       # 적분 항 최대 µs
    max_forward_us: float = 1950.0
    brake_us: float = 1580.0     # 정지 명령 + 아직 움직이면 브레이크 (ESC 역방향 = 브레이크)
    brake_speed: float = 0.10    # 이 속도 이상일 때만 브레이크
    brake_margin: float = 0.60   # 측정 속도가 목표보다 이만큼(m/s) 넘게 빠르면 감속용 브레이크 (0 = 끔)
    brake_gain: float = 100.0    # 그 초과분 1 m/s 당 중립에서 내리는 µs (최대 neutral_us - brake_us)
    # 감속 브레이크: 목표가 한 번에 decel_step 이상 떨어졌는데(서행 시작·커브 감속) 측정 속도가 목표보다
    # decel_trigger 넘게 빠르면, 목표 + decel_release 까지 내려올 때까지 브레이크 (0 = 끔).
    # brake_margin(0.6) 만으로는 1.0 → 0.45 m/s 를 중립·마찰로만 줄여 2 초 / 1.6 m 걸림 (12-04 bag 164418)
    decel_step: float = 0.15
    decel_trigger: float = 0.30
    decel_release: float = 0.15
    accel: float = 3.0           # 목표 속도 증가율 제한 m/s^2
    stop_speed: float = 0.02     # 목표가 이보다 작으면 정지
    open_loop: bool = False      # 엔코더 없을 때 피드포워드만
    min_forward_us: float = 0.0  # 0이면 중립을 전진 PWM 하한으로 사용
    # 멈춤 방지 킥: 목표는 kick_speed 보다 큰데 측정 속도가 그보다 느리면(사실상 정지) 최소 kick_us.
    # 1745 µs 아래로는 굴러가던 차도 서고, 정지에서는 1765 µs 는 돼야 출발 → 0.3 m/s 명령(≈1741)으로는
    # 선 채 적분이 찰 때까지 1 초 넘게 멈춤 (12-08 bag 162209 42.7 초 코너 앞, 47.4 초 서행). 0 = 끔
    kick_us: float = 0.0
    kick_speed: float = 0.08
    # 브레이크 중 엔코더는 실제보다 빠르게 읽힌다 (12-08 LiDAR 이동량 비교: bag 184830 서행 진입 18.6~19.1 초 실제 0.9→0.4,
    # 엔코더 1.0~1.7 / bag 143424 12.9~13.6 초 실제 0.8→0.2, 엔코더 1.0~1.6). 그래서 브레이크를 실제로 필요한 것보다
    # 0.3~0.5 초 더 잡아 서행 구간 안에서 완전히 섰다가 느리게 출발함.
    # brake_est_decel > 0: 브레이크 중에는 엔코더 대신 '브레이크 시작 때 속도 − brake_est_decel × 시간' 을 속도로 쓰고,
    # 브레이크를 놓은 뒤 brake_settle 초 동안은 엔코더가 목표보다 빠르게 읽혀도 목표 속도로 본다. 0 = 끔 (예전과 같음)
    brake_est_decel: float = 0.0   # m/s². LiDAR 실측 브레이크 감속 약 0.85
    brake_settle: float = 0.3      # s
    # ESC 브레이크 지연: 브레이크 µs 를 줘도 실제 감속은 약 0.3 초 뒤에 시작 (12-08 bag 203804 23.5 초 LiDAR: 명령 후
    # 0.35 초 동안 1.05 m/s 그대로). 그동안 추정 속도를 줄이지 않고(brake_dead_time), 얕은 비례 브레이크 대신 최소
    # brake_kick_us 깊이로 걸어 빨리 먹히게 함. 둘 다 brake_est_decel > 0 일 때만. 0 = 끔
    brake_dead_time: float = 0.0   # s
    brake_kick_us: float = 0.0     # µs (중립보다 낮은 값, 예 1600)
    # 조향 보상: 꺾으면 타이어가 끌려 같은 µs 로도 훨씬 느려진다 (12-08 bag 201425: 조향비 0.4 에 1700~1730 µs →
    # 1.1 → 0.1 m/s 로 0.7 초 만에 거의 정지, 풀 조향에서는 상한 1800 µs 로도 0.46 → 0.19 m/s).
    # |조향비|(0~1, 풀 조향 = 1) 에 비례해 피드포워드에 steer_ff_us, 스로틀 상한에 steer_cap_us 를 더함. 0 = 끔
    steer_ff_us: float = 0.0
    steer_cap_us: float = 0.0


class SpeedPID:

    def __init__(self, p: SpeedParams):
        self.p = p
        self.i = 0.0
        self.prev_err = 0.0
        self.target = 0.0
        self.decel = False           # 감속 브레이크 중
        self.brake_v = None          # (brake_est_decel) 브레이크 중 추정 속도. None = 브레이크 아님
        self.settle = 0.0            # (brake_est_decel) 브레이크를 놓은 뒤 엔코더를 덜 믿는 남은 시간
        self.brake_t = 0.0           # (brake_est_decel) 이번 브레이크를 건 뒤 지난 시간
        self.settle_v = 0.0          # (brake_est_decel) 브레이크를 놓을 때의 목표 속도
        self.brake_dead = 0.0        # (brake_est_decel) 이번 브레이크의 ESC 지연 (목표 급감 브레이크만 > 0)
        self.prev_raw = None         # 직전 엔코더 속도 (브레이크 시작 속도 = 이번·직전 중 작은 값, 튀는 값 방지)
        self._prev = None

    def reset(self):
        self.i = 0.0
        self.prev_err = 0.0

    def _brake(self, us, measured, decel):
        """감속 브레이크 출력. 처음 걸 때의 속도(아직 전진 중이라 엔코더가 맞음)에서 추정을 시작.
        decel: 목표가 급감한 감속 브레이크. ESC 지연(brake_dead_time)·깊은 브레이크(brake_kick_us)는 이때만.
        측정 속도만 튄 brake_margin 브레이크에 쓰면, 엔코더가 한 번 튀어도 1 초 넘게 잡아 완전히 섬 (bag 205456)"""
        p = self.p
        if p.brake_est_decel <= 0:
            return us
        if self.brake_v is None:
            self.brake_v = measured if self._prev is None else min(measured, self._prev)
            self.brake_t = 0.0
            self.brake_dead = p.brake_dead_time if decel else 0.0
        if p.brake_kick_us > 0 and self.brake_t < self.brake_dead:
            us = min(us, p.brake_kick_us)   # ESC 가 브레이크를 잡기 전까지는 깊게
        return us

    def _estimate(self, measured, target, dt):
        """brake_est_decel: 브레이크 중·직후에는 엔코더 대신 쓸 속도."""
        p = self.p
        if p.brake_est_decel <= 0:
            return measured
        if self.brake_v is not None:
            self.brake_t += dt
            if self.brake_t > self.brake_dead:     # ESC 지연 동안은 속도 그대로로 봄
                self.brake_v = max(0.0, self.brake_v - p.brake_est_decel * dt)
            return self.brake_v
        if self.settle > 0:
            # 놓을 때의 목표(settle_v)보다 빠르게는 안 봄. 그 사이 목표가 더 떨어지면(코너 감속 직후 서행 등)
            # settle_v 기준으로 다시 브레이크할 수 있게, 현재 목표가 아니라 max(목표, settle_v) 로 자름
            self.settle -= dt
            return min(measured, max(target, self.settle_v))
        return measured

    def step(self, target, measured, dt, encoder_ok=True, steer=0.0, max_forward_us=None):
        """steer: 조향비 (-1 오른쪽 ~ +1 왼쪽, 크기만 씀). 조향 보상(steer_ff_us·steer_cap_us)용.
        max_forward_us: 이번 틱 스로틀 상한 (None = 파라미터 값). 구간별로 상한을 바꿀 때."""
        p = self.p
        s = min(1.0, abs(steer))
        # 이 차는 앞으로만 간다 (target >= 0). 엔코더 속도 부호가 틀려도(후진으로 읽어도)
        # 크기만 보면 실제 속도와 같다 → 음수 속도를 보고 ESC 를 최대로 올리는 폭주 방지
        measured = abs(measured)
        prev_target = self.target
        if prev_target - target >= p.decel_step:
            # 목표가 크게 떨어지면 가속 때 쌓인 적분을 비움. 상한(max_forward_us)에 붙어 가속하는 동안 적분이
            # i_limit 까지 차서 서행 선을 지나도 1770~1800 µs 를 2 초 동안 유지했음 (12-08 bag 162209 35 초)
            self.i = min(self.i, 0.0)
        if target > self.target:
            target = min(target, self.target + p.accel * dt)
        self.target = target
        if target < p.stop_speed:
            self.reset()
            self.decel = False
            self.brake_v, self.settle = None, 0.0
            if encoder_ok and measured > p.brake_speed:
                return p.brake_us
            return p.neutral_us
        forward_floor = max(p.neutral_us, p.min_forward_us)
        max_us = (p.max_forward_us if max_forward_us is None else max_forward_us) + p.steer_cap_us * s
        ff = p.neutral_us + p.deadband_us + p.kff * target + p.steer_ff_us * s
        if p.open_loop or not encoder_ok:
            self.reset()
            return min(max_us, max(forward_floor, ff))
        raw = measured
        measured = self._estimate(measured, target, dt)
        self._prev, self.prev_raw = self.prev_raw, raw
        err = target - measured
        if p.decel_trigger > 0.0:
            if prev_target - target >= p.decel_step and -err > p.decel_trigger:
                self.decel = True
            if self.decel and -err <= p.decel_release:
                self.decel = False
            if self.decel:
                self.i = 0.0
                self.prev_err = err
                depth = min(p.neutral_us - p.brake_us, p.brake_gain * (-err - p.decel_release) + 20.0)
                return self._brake(p.neutral_us - depth, raw, True)
        if p.brake_margin > 0.0 and err < -p.brake_margin:
            # 목표가 갑자기 낮아졌는데(서행 선·코너) 중립 + 마찰로만 줄이면 선을 한참 지나서야 느려진다 → 브레이크
            self.i = 0.0
            self.prev_err = err
            depth = min(p.neutral_us - p.brake_us, p.brake_gain * (-err - p.brake_margin) + 20.0)
            return self._brake(p.neutral_us - depth, raw, False)
        if self.brake_v is not None:
            # 브레이크를 놓음 → 잠깐 엔코더 덜 믿기
            self.brake_v, self.settle, self.settle_v = None, p.brake_settle, target
        if self.settle > 0:
            # 엔코더를 못 믿는 동안은 피드포워드만 (P·I 갱신 안 함). 측정을 목표로 잘라 PID 를 돌리면 오차가 늘 0 이상이라
            # 적분이 계속 쌓여 1790 µs 까지 올라가 실제로 과속 → settle 끝나자마자 브레이크 → 정지 → 반복 (bag 205456 131~147 초)
            self.prev_err = err
            us = ff + self.i
            if p.kick_us > 0 and target > p.kick_speed and measured < p.kick_speed:
                us = max(us, p.kick_us)
            return min(max_us, max(forward_floor, us))
        d = (err - self.prev_err) / dt if dt > 0 else 0.0
        self.prev_err = err
        i_new = max(-p.i_limit, min(p.i_limit, self.i + p.ki * err * dt))
        us = ff + p.kp * err + i_new + p.kd * d
        # 적분 와인드업 방지: 출력이 상한·하한에 붙은 채 그쪽으로 더 미는 적분은 쌓지 않음
        if not ((us > max_us and err > 0) or (us < forward_floor and err < 0)):
            self.i = i_new
        us = ff + p.kp * err + self.i + p.kd * d
        if p.kick_us > 0 and target > p.kick_speed and measured < p.kick_speed:
            us = max(us, p.kick_us)
        return min(max_us, max(forward_floor, us))
