from autorace_signal.core import SignalMission, StopAtLine


def run(m, line_s, light, line_trigger=False, steps=1500, dt=0.02):
    """light(t) → 신호 코드 또는 None. 반환: (정지 위치, 출발 시각, 초록 시각, 최종 s)."""
    s, v, t = 0.0, 0.0, 0.0
    stop_s = go_t = None
    for _ in range(steps):
        code = light(t)
        if code is not None:
            m.on_signal(code, t)
        dist = line_s - s
        cmd = m.step(t, s, v, dist if 0.06 < dist < 1.2 else -1.0, 1.0,
                     line_trigger=line_trigger)
        v = 1.0 if cmd is None else cmd
        if m.state == 'HOLD' and stop_s is None:
            stop_s = s
        if m.state == 'PASS' and go_t is None:
            go_t = t
        s += v * dt
        t += dt
    return stop_s, go_t, s


def test_red_then_green():
    m = SignalMission(StopAtLine(stop_before=0.02))
    stop_s, go_t, s = run(m, 2.0, lambda t: 0 if t < 8.0 else 2)
    assert abs(stop_s - 1.98) < 0.03, stop_s
    assert 8.0 <= go_t < 8.5 and s > 2.5


def test_always_stops_even_if_green():
    m = SignalMission(StopAtLine(stop_before=0.02), min_stop_sec=0.5)
    stop_s, go_t, s = run(m, 2.0, lambda t: 2, line_trigger=True)
    assert stop_s is not None and abs(stop_s - 1.98) < 0.03   # 초록이어도 정지
    assert go_t is not None and s > 2.5


def test_no_line_trigger_outside_course_zone():
    m = SignalMission(StopAtLine())
    assert m.step(0.0, 0.0, 1.0, 0.8, 1.0, line_trigger=False) is None
    assert m.step(0.0, 0.0, 1.0, 0.8, 1.0, allowed=False, line_trigger=True) is None


def test_legacy_green_passes():
    m = SignalMission(StopAtLine(), always_stop=False)
    m.on_signal(SignalMission.RED, 0.0)
    assert m.step(0.0, 0.0, 1.0, 0.8, 1.0) is not None
    m.on_signal(SignalMission.GREEN, 0.1)
    m.on_signal(SignalMission.GREEN, 0.15)
    assert m.step(0.2, 0.1, 1.0, 0.7, 1.0) is None
