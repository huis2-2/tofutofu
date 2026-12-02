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


def _launch(p, kff_real, target=1.2, steps=300, dt=0.02):
    """출발 시뮬: 차 1차 지연 0.3 s + 엔코더 지연 0.1 s."""
    pid = SpeedPID(p)
    v, meas, vmax, outs = 0.0, [0.0] * 5, 0.0, []
    for _ in range(steps):
        us = pid.step(target, meas[0], dt)
        outs.append(us)
        v += (max(0.0, us - 1765) / kff_real - v) * dt / 0.3
        meas = meas[1:] + [v]
        vmax = max(vmax, v)
    return vmax, v, outs


def test_no_launch_overshoot_when_kff_matches():
    vmax, v_end, outs = _launch(SpeedParams(kff=120.0), 120.0)
    assert vmax < 1.2 * 1.05, vmax          # 급발진(목표 초과) 없음
    assert abs(v_end - 1.2) < 0.03


def test_throttle_slew_limits_kick():
    p = SpeedParams()
    _, _, outs = _launch(p, 120.0, steps=20)
    start = p.neutral_us + p.deadband_us
    assert outs[0] <= start + p.throttle_slew * 0.02 + 1e-6     # 바퀴 도는 문턱까지는 바로
    rises = [b - a for a, b in zip(outs, outs[1:])]
    assert max(rises) <= p.throttle_slew * 0.02 + 1e-6          # 그 뒤로는 천천히


def test_too_high_kff_still_corrects_to_target():
    _, v_end, _ = _launch(SpeedParams(kff=120.0), 86.0, steps=500)
    assert abs(v_end - 1.2) < 0.05          # 적분이 결국 끌어내림
