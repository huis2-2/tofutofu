from autorace_lane.control_core import SignGate


def test_sign_only_in_its_zone_and_once():
    g = SignGate(stages=[2, 3], max_uses=1)
    assert not g.accept(-1, 0.0)        # 코스 모름 (missions:=false) → 무시
    assert not g.accept(1, 0.5)         # 출발 구간 → 무시
    assert g.accept(3, 5.0)             # 3번 구간 → 인정
    assert g.accept(3, 5.3)             # 같은 표지 계속 보는 중
    assert not g.accept(3, 9.0)         # 같은 주행에서 두 번째 → 무시
    assert not g.accept(8, 30.0)        # 다른 구간 → 무시


def test_sign_without_course_when_allowed():
    g = SignGate(stages=[2, 3], max_uses=0, require_course=False)
    assert g.accept(-1, 0.0) and g.accept(-1, 10.0)


def _straight(lat):
    import numpy as np
    xs = np.linspace(0.35, 1.2, 10)
    return np.column_stack([xs, np.full_like(xs, lat)])


def test_reacquire_and_jump_cap_speed():
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(v_max=1.2, trust_speed=0.5, trust_frames=10, accel=100.0)
    c = LaneController(p)
    dt, t = 0.033, 0.0
    for _ in range(20):                                   # 안정 주행 → v_max
        v, _, info = c.step(t, dt, True, _straight(0.0), 0.0, 1.0, lat=0.0)
        t += dt
    assert info['trusted'] and v == 1.2
    for _ in range(10):                                   # 차선 놓침 → 느려짐
        v, _, _ = c.step(t, dt, False, None, 0.0, 0.3)
        t += dt
    speeds = []
    for _ in range(15):                                   # 다시 잡음 (엉뚱한 선일 수 있음)
        v, _, info = c.step(t, dt, True, _straight(0.0), 0.0, 0.3, lat=0.2)
        speeds.append(v)
        t += dt
    assert max(speeds[:10]) <= 0.5                        # 바로 v_max 로 튀지 않음
    assert speeds[-1] == 1.2                              # 안정되면 해제
    v, _, info = c.step(t, dt, True, _straight(0.0), 0.0, 1.0, lat=-0.1)    # 한 프레임에 0.3 m 급변
    assert not info['trusted'] and v <= 0.5


def test_start_jumps_to_start_speed():
    from autorace_lane.control_core import ControlParams, LaneController
    c = LaneController(ControlParams(v_max=1.2, accel=1.5, start_speed=0.4, trust_speed=3.0))
    v, _, _ = c.step(0.0, 0.033, True, _straight(0.0), 0.0, 0.0, lat=0.0)
    assert abs(v - 0.4) < 1e-9                      # 첫 명령부터 0.4 m/s
    v2, _, _ = c.step(0.033, 0.033, True, _straight(0.0), 0.0, 0.4, lat=0.0)
    assert abs(v2 - (0.4 + 1.5 * 0.033)) < 1e-9     # 그 뒤로는 accel 로
    c2 = LaneController(ControlParams(v_max=0.3, start_speed=0.4, trust_speed=3.0))
    v3, _, _ = c2.step(0.0, 0.033, True, _straight(0.0), 0.0, 0.0, lat=0.0)
    assert v3 <= 0.3 + 1e-9                         # 원하는 속도가 더 낮으면 그 속도
