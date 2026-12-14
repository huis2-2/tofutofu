from autorace_crosswalk.core import CrosswalkMission, StopAtLine


def simulate(mission, line_s, v_lane=1.0, dt=0.02, steps=2000, signal=False):
    """1차원 차량: 명령 속도로 즉시 반응 (브레이크 이상적). 앞바퀴→선 거리 = line_s - s."""
    s, v, t = 0.0, 0.0, 0.0
    log = []
    for _ in range(steps):
        dist = line_s - s
        cmd = mission.step(t, s, v, dist if 0 < dist < 1.2 else -1.0, v_lane)
        v = v_lane if cmd is None else cmd
        s += v * dt
        t += dt
        log.append((t, s, v, mission.state))
    return log


def test_stops_at_line_and_waits():
    m = CrosswalkMission(StopAtLine(stop_before=0.05), hold_sec=3.5)
    log = simulate(m, line_s=3.0)
    stopped = [(t, s) for t, s, v, st in log if st == 'HOLD']
    assert stopped, 'HOLD 상태가 없음'
    s_stop = stopped[0][1]
    assert abs(s_stop - (3.0 - 0.05)) < 0.03, s_stop
    hold_time = stopped[-1][0] - stopped[0][0]
    assert hold_time >= 3.4
    assert log[-1][3] in ('DONE', 'PASS') and log[-1][2] > 0  # 다시 출발


def test_ignored_near_signal():
    m = CrosswalkMission(StopAtLine())
    m.on_signal(0.0)
    assert m.step(0.1, 0.0, 1.0, 0.5, 1.0) is None


def test_known_course_ignores_far_signal():
    m = CrosswalkMission(StopAtLine())
    m.on_signal(0.0)
    assert m.step(0.1, 0.0, 1.0, 0.5, 1.0, ignore_signal=True) is not None
    assert m.state == m.APPROACH


def test_target_update_does_not_jump_speed():
    st = StopAtLine(stop_before=0.0, decel=1.5, max_rise=0.03)
    st.observe(0.3, 0.0)
    v0 = st.speed(0.0, 1.0)
    st.target_s = 0.8          # 정지선이 더 멀리 있었던 것으로 갱신
    v1 = st.speed(0.0, 1.0)
    assert v1 <= v0 + 0.03 + 1e-9


def test_stopped_early_resumes_before_hold_timer_can_start():
    m = CrosswalkMission(StopAtLine(stop_before=0.02))
    assert m.step(0, 0, 0, 0.8, 0) == 0
    assert m.step(5, 0, 0, -1, 0) == 0 and m.state == m.APPROACH
    assert m.step(5.1, 0, 0, -1, 0.45) > 0
    assert m.step(7, 0.78, 0.1, -1, 0.45) == 0 and m.state == m.APPROACH
    assert m.step(7.1, 0.78, 0, -1, 0.45) == 0 and m.state == m.HOLD


def test_camera_confirmed_stop_recovers_drifted_target_and_departs():
    m = CrosswalkMission(StopAtLine(stop_before=0.02), hold_sec=3.3)
    m.step(0, 0, 0.45, 0.8, 0.45)
    m.stop.target_s = 23.99  # run_20261203_200424의 정차 시점 추정 목표
    for t in (1.0, 1.05, 1.10):
        assert m.step(t, 24.514, 0, 0.022, 0.98) == 0
    assert m.state == m.HOLD
    assert m.step(4.39, 24.514, 0, -1, 0.98) == 0
    assert m.step(4.41, 24.514, 0, -1, 0.98) is None
    assert m.state == m.PASS and m.count == 1


def test_arrival_requires_new_valid_frames_and_stopped_encoder():
    m = CrosswalkMission(StopAtLine(stop_before=0.02))
    m.step(0, 0, 0.45, 0.8, 0.45)
    for distance, speed in ((-1, 0), (0.8, 0), (0.022, 0.1), (0.022, float('inf'))):
        for i in range(4):
            m.step(i, 2, speed, distance, 0)
        assert m.state == m.APPROACH and m.arrival_count == 0
    m.step(5, 2, 0, 0.022, 0)
    for i in range(100):
        m.step(5 + i / 30, 2, 0, 0.022, 0, observation_new=False)
    assert m.state == m.APPROACH and m.arrival_count == 1
    m.step(9, 2, 0, -1, 0, observation_new=False)
    assert m.arrival_count == 0


def test_approach_reduces_speed_immediately_from_slow_zone_speed():
    mission = CrosswalkMission(StopAtLine(stop_before=0.02))
    first = mission.step(0.0, 0.0, 0.45, 0.99, 0.45)
    second = mission.step(0.2, 0.08, first, 0.91, 0.45)
    assert mission.state == mission.APPROACH
    assert 0.0 < second < first < 0.45


def test_close_target_does_not_move_forward_with_stuck_camera_distance():
    stop = StopAtLine(stop_before=0.01, tolerance=0.005)
    mission = CrosswalkMission(stop, hold_sec=3.3, target_lock_distance=0.15)
    mission.step(0.0, 0.0, 0.4, 0.50, 0.4)
    mission.step(1.0, 0.34, 0.15, 0.16, 0.4)
    assert mission.target_locked
    target = stop.target_s
    mission.step(1.2, 0.40, 0.1, 0.16, 0.4)
    assert stop.target_s == target
    assert mission.step(2.0, target + 0.006, 0.0, 0.16, 0.4) == 0.0
    assert mission.state == mission.HOLD
    assert mission.step(2.1, target + 0.012, 0.0, 0.16, 0.4) == 0.0
    assert mission.state == mission.HOLD
    assert mission.step(5.31, target + 0.012, 0.0, 0.16, 0.4) is None


def test_camera_arrival_does_not_shorten_locked_forward_offset():
    stop = StopAtLine(stop_before=-0.04, tolerance=0.005)
    mission = CrosswalkMission(stop, target_lock_distance=0.15, arrival_distance=0.015)
    mission.step(0.0, 0.0, 0.4, 0.50, 0.4)
    for tick in range(1, 5):
        assert mission.step(tick * 0.1, 0.50, 0.0, 0.01, 0.4) > 0.0
    assert mission.state == mission.APPROACH
    assert stop.target_s == 0.54
    assert mission.step(1.0, 0.54, 0.0, 0.01, 0.4) == 0.0
    assert mission.state == mission.HOLD
