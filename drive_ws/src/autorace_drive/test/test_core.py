from autorace_drive.core import SpeedParams, SpeedPID, SteerParams, steer_ratio, steer_to_us


def test_steer_mapping():
    p = SteerParams()
    assert steer_to_us(0.0, p) == 1660
    assert steer_to_us(0.349, p) == 2000
    assert steer_to_us(-0.401, p) == 1400
    assert steer_to_us(-1.0, p) == 1400
    assert abs(steer_ratio(1830, p) - 0.5) < 1e-6


def test_pid_converges_and_brakes():
    p = SpeedParams()
    pid = SpeedPID(p)
    v = 0.0
    for _ in range(300):  # 단순 차량 모델: 정상상태 v = (us - 1765)/150
        us = pid.step(1.0, v, 0.02)
        v += (max(0.0, us - 1765) / 150.0 - v) * 0.1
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
        v_real += (max(0.0, us - 1765) / 150.0 - v_real) * 0.1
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
