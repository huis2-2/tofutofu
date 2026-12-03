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


def test_far_start_path_follows_curve():
    # 커브에서 경로가 lookahead 보다 멀리서 시작하면, 시작점이 아니라 경로를 따라간 점을 겨눠야 한다
    import numpy as np
    from autorace_lane.control_core import ControlParams, pure_pursuit
    xs = np.linspace(0.45, 1.0, 12)
    path = np.column_stack([xs, -1.2 * (xs - 0.45) ** 2 / 0.55])   # 0.45 m 부터 오른쪽으로 휨
    delta, (tx, ty), ld = pure_pursuit(path, 0.3, ControlParams())
    assert ty < -0.05 and delta < -0.1


def test_curvature_floor_only_when_outside():
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.0)
    xs = np.linspace(0.4, 1.0, 16)
    R = 0.7
    right = np.column_stack([xs, -(R - np.sqrt(R * R - (xs - 0.4) ** 2))])   # 0.4 m 부터 우커브
    want, ff = curvature_floor(-0.05, right, p)          # PP 가 약하면 곡률만큼 키움
    assert ff < -0.2 and want == ff
    want, _ = curvature_floor(-0.6, right, p)            # PP 가 더 세면 그대로
    assert want == -0.6
    inside = right + [0.0, 0.15]                         # 경로가 차 왼쪽 = 차가 커브 안쪽
    assert curvature_floor(-0.05, inside, p) == (-0.05, 0.0)
    straight = np.column_stack([xs, np.zeros_like(xs)])
    assert curvature_floor(0.02, straight, p) == (0.02, 0.0)


def test_lateral_integral_pushes_back_to_center():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(lat_ki=0.3, lat_i_max=0.06, accel=100.0)
    c = LaneController(p)
    xs = np.linspace(0.35, 1.5, 16)
    path = np.column_stack([xs, np.full_like(xs, 0.08)])   # 경로가 계속 8 cm 왼쪽 = 차가 오른쪽에 붙어 있음
    steers = [c.step(i / 30, 1 / 30, True, path, 0.0, 1.0, lat=0.08)[1] for i in range(90)]
    assert steers[-1] > steers[5] + 0.03          # 3 초 동안 왼쪽 조향이 점점 커짐
    assert c.lat_i <= p.lat_i_max + 1e-9
    c.step(4.0, 1 / 30, False, None, 0.0, 1.0)
    c.step(5.0, 1 / 30, False, None, 0.0, 1.0)
    assert c.lat_i == 0.0                         # 차선 놓치면 초기화


def test_lateral_integral_decays_in_curve():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(lat_ki=0.3, lat_i_max=0.06, lat_i_decay=2.0, accel=100.0)
    c = LaneController(p)
    c.lat_i = 0.06                                 # 직선에서 쌓인 값
    xs = np.linspace(0.35, 1.5, 16)
    curve = np.column_stack([xs, 0.8 * xs ** 2])   # 급한 왼쪽 커브 → PP 조향 > lat_i_steer
    for i in range(30):
        c.step(i / 30, 1 / 30, True, curve, 0.0, 1.0, lat=0.0)
    assert c.lat_i < 0.06 * 0.5                    # 1 초 안에 절반 이하
    p0 = ControlParams(lat_ki=0.3, lat_i_max=0.06, lat_i_decay=0.0, accel=100.0)
    c0 = LaneController(p0)
    c0.lat_i = 0.06
    for i in range(30):
        c0.step(i / 30, 1 / 30, True, curve, 0.0, 1.0, lat=0.0)
    assert c0.lat_i == 0.06                        # 0 이면 예전처럼 유지



def test_map_hint_none_is_unchanged():
    from autorace_lane.control_core import ControlParams, LaneController
    a, b = LaneController(ControlParams()), LaneController(ControlParams())
    t = 0.0
    for i in range(40):
        valid = not (15 <= i < 30)
        ra = a.step(t, 0.033, valid, _straight(0.0) if valid else None, 0.0, 0.5, lat=0.0)
        rb = b.step(t, 0.033, valid, _straight(0.0) if valid else None, 0.0, 0.5, lat=0.0,
                    hint=None, odo=0.02 * i)
        assert ra[:2] == rb[:2]
        t += 0.033


def test_map_hint_speed_cap_and_lost_follow():
    from autorace_lane.control_core import ControlParams, LaneController
    c = LaneController(ControlParams(v_max=1.2, trust_speed=3.0, accel=100.0))
    hint = {'speed_cap': 0.6, 'lost_steer': -0.3, 'lost_speed': 0.3, 'lost_dist': 0.5}
    v, _, _ = c.step(0.0, 0.033, True, _straight(0.0), 0.0, 1.0, lat=0.0, hint=hint, odo=0.0)
    assert v <= 0.6                                       # 코너 전 감속 (낮추기만)
    odo, t = 0.0, 0.033
    follow = []
    for _ in range(40):                                   # 차선 놓침
        v, steer, info = c.step(t, 0.033, False, None, 0.0, 0.3, hint=hint, odo=odo)
        follow.append((odo, v, steer, info.get('map_lost_follow', False)))
        odo += 0.02
        t += 0.033
    on = [f for f in follow if f[3]]
    assert on and all(f[1] == 0.3 for f in on)            # 지도 곡률로 0.3 m/s
    assert on[-1][2] < -0.2                               # 오른쪽으로 꺾음
    assert max(f[0] for f in on) < 0.5                    # lost_dist 까지만
    assert follow[-1][1] == 0.0                           # 그 뒤 예전처럼 정지


def test_map_corner_steers_with_straight_camera_path_and_stops_on_lane_loss():
    import math

    from autorace_lane.control_core import ControlParams, LaneController, decode_map_hint

    params = ControlParams(steer_filter=1.0, accel=100.0, trust_frames=0.0, curv_ff=0.8)
    controller = LaneController(params)
    legacy = [1.0, 0.5, 0.0, 0.0, 0.8, 8.065, 1.0, -1.6]
    path = _straight(0.0)
    _, steer, _ = controller.step(0.0, 0.033, True, path, 0.0, 0.5,
                                  hint=decode_map_hint(legacy))
    assert steer == 0.0
    hint = decode_map_hint(legacy + [-1.6])
    speed, steer, info = controller.step(0.03, 0.033, True, path, 0.0, 0.5, hint=hint)
    assert steer == info['ff'] == math.atan(-params.wheelbase * 1.6)
    assert speed == 0.5

    _, steer, _ = controller.step(0.06, 0.033, True, path, 0.0, 0.5,
                                  hint=decode_map_hint(legacy + [10.0]))
    assert steer == params.max_steer
    _, steer, _ = controller.step(0.09, 0.033, True, path, 0.0, 0.5,
                                  hint=decode_map_hint(legacy + [-10.0]))
    assert steer == -params.max_steer_right

    speed, _, info = controller.step(0.6, 0.033, False, None, 0.0, 0.5, hint=hint)
    assert speed == 0.0
    assert not info.get('map_lost_follow')


def test_map_hint_rejects_invalid_messages():
    from autorace_lane.control_core import decode_map_hint

    assert decode_map_hint([1.0]) is None
    assert decode_map_hint([0.0, 0.5, 0.0, 0.0, 0.8]) is None
    assert decode_map_hint([float('nan'), 0.5, 0.0, 0.0, 0.8]) is None
    assert decode_map_hint([1.0, float('nan'), 0.0, 0.0, 0.8]) is None
    assert decode_map_hint([1.0, 0.5, 0.0, 0.0, 0.8, 8.065, 1.0, -1.6, float('nan')])['corner_kappa'] == 0.0
