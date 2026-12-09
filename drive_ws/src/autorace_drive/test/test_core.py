from autorace_drive.core import SpeedParams, SpeedPID, SteerParams, steer_ratio, steer_to_us


def test_steer_mapping():
    p = SteerParams()
    assert steer_to_us(0.0, p) == 1660
    assert steer_to_us(0.349, p) == 2000
    assert steer_to_us(-0.401, p) == 1400
    assert steer_to_us(-1.0, p) == 1400
    assert abs(steer_ratio(1830, p) - 0.5) < 1e-6


# 단순 차량 모델 (12-04 bag 162051·164418·170619 실측): 정상상태 v ≈ (us - 1725) / 55
#   1745 µs ≈ 0.36 m/s, 1790 µs ≈ 1.2 m/s. 예전 모델 (us - 1765) / 150 은 실제 차보다 훨씬 느렸음
def _car(us):
    return max(0.0, us - 1725) / 55.0


def test_pid_converges_and_brakes():
    p = SpeedParams()
    pid = SpeedPID(p)
    v = 0.0
    for _ in range(300):
        us = pid.step(1.0, v, 0.02)
        v += (_car(us) - v) * 0.1
    assert abs(v - 1.0) < 0.05
    assert pid.step(0.0, 0.8, 0.02) == p.brake_us
    assert pid.step(0.0, 0.0, 0.02) == p.neutral_us


def test_negative_encoder_speed_does_not_run_away():
    """run_20261202_144027: 엔코더가 전진을 후진(-)으로 읽어도 ESC 가 최대로 가지 않아야 함."""
    p = SpeedParams()
    pid = SpeedPID(p)
    v_real = 0.0
    outs = []
    for _ in range(150):                      # 3 초, 목표 0.3 m/s
        us = pid.step(0.3, -v_real, 0.02)     # 부호가 뒤집힌 엔코더
        outs.append(us)
        v_real += (_car(us) - v_real) * 0.1
    assert max(outs) < p.max_forward_us       # 상한(1950)에 붙지 않음
    assert abs(v_real - 0.3) < 0.05           # 목표 속도로 수렴


def test_brakes_when_much_faster_than_target():
    from autorace_drive.core import SpeedParams, SpeedPID
    p = SpeedParams()
    pid = SpeedPID(p)
    pid.target = 0.45                    # 가속 제한 때문에 목표를 미리 올려 둠
    us = pid.step(0.45, 1.6, 0.02)       # 목표 0.45 인데 1.6 m/s
    assert p.brake_us <= us < p.neutral_us
    us = pid.step(0.45, 0.6, 0.02)       # 0.15 초과 → 브레이크 아님
    assert us >= p.neutral_us


def test_decel_brake_on_target_drop():
    """12-04 bag 164418: 서행 시작(0.98 → 0.45)에서 1.0 m/s 대는 중립·마찰로만 줄어 2 초 걸림 → 브레이크."""
    p = SpeedParams()
    pid = SpeedPID(p)
    pid.target = 0.98
    pid.step(0.98, 1.1, 0.02)
    us = pid.step(0.45, 1.0, 0.02)       # 목표가 한 번에 떨어짐, 0.55 빠름 (brake_margin 0.6 미만)
    assert us < p.neutral_us and pid.decel
    us = pid.step(0.45, 0.8, 0.02)       # 아직 0.35 빠름 → 계속 브레이크
    assert us < p.neutral_us
    us = pid.step(0.45, 0.58, 0.02)      # 0.13 빠름 → 해제
    assert us >= p.neutral_us and not pid.decel


def test_no_decel_brake_on_small_drop():
    p = SpeedParams()
    pid = SpeedPID(p)
    pid.target = 1.0
    pid.step(1.0, 1.0, 0.02)
    us = pid.step(0.9, 1.35, 0.02)       # 0.1 만 떨어짐 → 감속 브레이크 아님 (0.45 빠르지만 brake_margin 미만)
    assert us >= p.neutral_us and not pid.decel


def test_feedforward_near_measured():
    """정속 실측: 1745 µs ≈ 0.4 m/s. 피드포워드가 그 근처여야 목표보다 크게 빨라지지 않는다."""
    p = SpeedParams()
    ff = p.neutral_us + p.deadband_us + p.kff * 0.45
    assert 1740 <= ff <= 1760


def test_no_windup_when_capped_then_slow_line():
    """12-08 bag 162209 35 초: 상한 1800 에 붙어 가속하는 동안 적분이 차서, 서행(0.45) 선을 지나도
    1770~1800 µs 를 2 초 유지. 이제 목표가 떨어지면 곧바로 피드포워드 근처로 내려와야 함."""
    p = SpeedParams(max_forward_us=1800.0, decel_trigger=0.0)
    pid = SpeedPID(p)
    v = 0.0
    for _ in range(100):                      # 목표 1.3, 상한에 막혀 덜 빠름
        us = pid.step(1.3, v, 0.02)
        v += (min(_car(us), 1.0) - v) * 0.1
    assert pid.i <= p.i_limit
    us = pid.step(0.45, 0.95, 0.02)           # 서행 선
    ff = p.neutral_us + p.deadband_us + p.kff * 0.45
    assert us <= ff                           # 예전엔 1800 근처


def test_kick_when_stalled_below_target():
    """정지에 가까운데 목표 0.3 → 피드포워드(≈1741)만으로는 출발 못 함 → kick_us 이상."""
    p = SpeedParams(kick_us=1770.0)
    pid = SpeedPID(p)
    pid.target = 0.3                          # 굴러가다 선 상황 (목표는 이미 0.3)
    assert pid.step(0.3, 0.0, 0.02) >= 1770.0
    assert pid.step(0.3, 0.3, 0.02) < 1770.0  # 굴러가면 킥 없음
    assert pid.step(0.0, 0.0, 0.02) == p.neutral_us   # 정지 명령엔 킥 없음


def test_steer_compensation_raises_ff_and_cap():
    p = SpeedParams(max_forward_us=1800.0, steer_ff_us=50.0, steer_cap_us=60.0)

    def at(v, steer=0.0, measured=None):
        pid = SpeedPID(p)
        pid.target = v                    # 이미 그 목표로 주행 중 (accel 제한 건너뜀)
        return pid.step(v, v if measured is None else measured, 0.02, steer=steer)
    straight, half, full = at(0.6), at(0.6, -0.5), at(0.6, 1.0)
    assert abs((half - straight) - 25.0) < 1e-6         # 조향비에 비례, 방향 무관
    assert abs((full - straight) - 50.0) < 1e-6
    assert at(1.5, measured=0.2) == 1800.0              # 직진 상한 그대로
    assert at(1.5, 1.0, measured=0.2) == 1860.0
    assert SpeedPID(p).step(0.0, 0.0, 0.02, steer=1.0) == p.neutral_us   # 정지 명령엔 영향 없음


def test_steer_compensation_off_by_default():
    p = SpeedParams()
    assert SpeedPID(p).step(0.6, 0.6, 0.02, steer=1.0) == SpeedPID(p).step(0.6, 0.6, 0.02)


def _brake_params(**kw):
    return SpeedParams(brake_est_decel=0.85, brake_settle=1.0, brake_dead_time=0.3, brake_kick_us=1600.0,
                       brake_margin=0.6, decel_step=0.15, decel_trigger=0.30, decel_release=0.15, **kw)


def test_brake_dead_time_holds_estimate_and_kicks_deep():
    p = _brake_params()
    pid = SpeedPID(p)
    pid.target = 1.2
    pid.step(1.2, 1.2, 0.02)
    us = pid.step(0.6, 1.2, 0.02)                 # 목표 급감 → 감속 브레이크
    assert us <= 1600.0                           # 지연 동안은 깊게
    for _ in range(14):                           # 0.28 초: ESC 아직 안 잡음
        us = pid.step(0.6, 1.2, 0.02)
        assert us <= 1600.0
    assert abs(pid.brake_v - 1.2) < 1e-9          # 지연 동안 추정 속도 그대로
    for _ in range(10):
        pid.step(0.6, 1.5, 0.02)                  # 지연 뒤: 엔코더가 튀어도 추정은 줄어듦
    assert pid.brake_v < 1.2


def test_settle_keeps_throttle_at_feedforward_despite_fast_encoder():
    p = _brake_params()
    pid = SpeedPID(p)
    pid.target = 1.2
    pid.step(1.2, 1.2, 0.02)
    t = 0.0
    while pid.brake_v is not None or t == 0.0:    # 추정이 목표+0.15 까지 내려와 놓을 때까지
        pid.step(0.6, 1.4, 0.02)
        t += 0.02
        assert t < 2.0
    ff = p.neutral_us + p.deadband_us + p.kff * 0.6
    for _ in range(40):                           # 놓은 뒤 0.8 초: 엔코더는 실제의 2 배(1.2)로 읽힘
        us = pid.step(0.6, 1.2, 0.02)
        assert us >= ff - 5.0                     # 1700 바닥으로 안 내려감 (놓는 프레임의 적분 오차 정도만)
        assert us <= ff + 5.0                     # 적분이 쌓여 과속하지도 않음 (bag 205456)


def test_settle_still_brakes_on_second_drop():
    p = _brake_params()
    pid = SpeedPID(p)
    pid.target = 1.2
    pid.step(1.2, 1.2, 0.02)
    while True:
        pid.step(0.75, 1.4, 0.02)
        if pid.brake_v is None and pid.settle > 0:
            break
    us = pid.step(0.3, 1.2, 0.02)                 # 놓은 직후 목표가 또 크게 떨어짐 (서행)
    assert us < p.neutral_us                      # 다시 브레이크


def test_margin_brake_has_no_dead_time_or_kick():
    """측정 속도만 튄 경우(목표 그대로)는 깊은 브레이크·지연 없이 예전처럼."""
    p = _brake_params()
    pid = SpeedPID(p)
    pid.target = 0.45
    pid.step(0.45, 0.45, 0.02)
    us = pid.step(0.45, 1.5, 0.02)                # 엔코더가 1.5 로 튐
    assert us > 1600.0                            # brake_kick_us 아님
    us = pid.step(0.45, 1.5, 0.02)
    assert us > p.neutral_us                      # 한 프레임 튄 값이면 (직전 0.45 기준) 바로 놓음


def test_max_forward_override_raises_cap_for_one_call():
    # (12-09) 장애물 찾는 중에만 스로틀 상한을 올림: 기본 1780 → 1795
    p = SpeedParams(max_forward_us=1780.0, kp=80.0, ki=0.0, accel=1000.0)
    pid = SpeedPID(p)
    assert pid.step(1.0, 0.4, 0.02) == 1780.0
    pid = SpeedPID(p)
    assert pid.step(1.0, 0.4, 0.02, max_forward_us=1795.0) == 1795.0
