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


def test_curvature_floor_skips_when_pp_opposite():
    # 12-04 bag: 우커브 진입에서 PP 는 왼쪽(+)을 원하는데 ff 가 오른쪽으로 덮어써 안쪽 선으로 파고들었다
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.3)
    xs = np.linspace(0.4, 1.0, 16)
    R = 0.7
    right = np.column_stack([xs, -(R - np.sqrt(R * R - (xs - 0.4) ** 2))])
    assert curvature_floor(0.15, right, p) == (0.15, 0.0)     # PP 반대 방향 → 그대로
    want, ff = curvature_floor(0.01, right, p)                 # 잡음 수준(tol 이하)이면 ff 사용
    assert ff < -0.2 and want == ff


def test_curvature_floor_caps_curvature():
    import math
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.3, curv_ff_kmax=2.0)
    R = 0.15                                                   # 엉터리로 급한 경로 (곡률 6.7)
    th = np.linspace(0.0, 1.4, 16)
    path = np.column_stack([0.35 + R * np.sin(th), -R * (1 - np.cos(th))])
    p.curv_ff_span = 0.1
    _, ff = curvature_floor(-0.05, path, p)
    assert math.isclose(ff, -0.8 * math.atan(0.26 * 2.0), rel_tol=1e-6)


def test_local_curvature_ignores_far_curve():
    # 직선 0.4 m 뒤에 R0.6 커브: 앞부분은 직선이라 곡률 ~0 이어야 한다 (2차식 재피팅은 -0.9 정도로 번짐)
    import math
    import numpy as np
    from autorace_lane.control_core import ControlParams, path_curvature_ahead
    p = ControlParams(curv_ff_x=0.3)
    xs = list(np.arange(0.35, 0.75, 0.03))
    ys = [-0.0] * len(xs)
    for t in np.linspace(0.05, 1.0, 10):
        xs.append(0.75 + 0.6 * math.sin(t))
        ys.append(-0.6 * (1 - math.cos(t)))
    path = np.column_stack([xs, ys])
    assert abs(path_curvature_ahead(path, p)) < 0.1
    th = np.linspace(0.0, 1.2, 20)
    arc = np.column_stack([0.35 + 0.6 * np.sin(th), -0.6 * (1 - np.cos(th))])
    assert math.isclose(path_curvature_ahead(arc, p), -1 / 0.6, rel_tol=0.02)


def _right_curve_with_left_bulge():
    # 12-04 bag 164418 34.3 s 처럼: 시작점이 왼쪽(+0.14)에 있고 왼쪽을 향하다가 오른쪽으로 휘는 경로
    import numpy as np
    xs = np.linspace(0.33, 0.98, 16)
    R = 1.2
    return np.column_stack([xs, 0.14 - (R - np.sqrt(R * R - (xs - 0.33) ** 2))])


def test_single_line_inside_threshold():
    from autorace_lane.control_core import ControlParams, curvature_floor
    path = _right_curve_with_left_bulge()
    p = ControlParams(curv_ff=1.0, curv_ff_x=0.3, curv_ff_inside=0.06, curv_ff_inside_single=0.20,
                      curv_ff_pp_tol=0.08)
    assert curvature_floor(0.05, path, p, single=False) == (0.05, 0.0)   # 양쪽 선: 기존처럼 '안쪽' → 끔
    want, ff = curvature_floor(0.05, path, p, single=True)              # 한쪽 선: 0.14 < 0.20 → ff 사용
    assert ff < -0.1 and want == ff


def test_no_counter_steer_before_curve():
    # PP 가 왼쪽을 겨눠도 앞에 우커브가 보이면 왼쪽으로는 안 꺾음
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    path = _right_curve_with_left_bulge()
    p = ControlParams(curv_ff=0.0, curv_ff_x=0.3, steer_filter=1.0, accel=100.0)
    c = LaneController(p)
    _, steer, info = c.step(0.0, 0.03, True, path, 0.3, 1.0, lat=0.14)
    assert info['pp'] > 0.02 and steer == 0.0
    p.curv_block_counter = 0.0
    c = LaneController(p)
    _, steer, _ = c.step(0.0, 0.03, True, path, 0.3, 1.0, lat=0.14)
    assert steer > 0.02
    # 직선이면 묶지 않음
    straight = np.column_stack([np.linspace(0.33, 0.98, 16), np.linspace(0.1, 0.15, 16)])
    p.curv_block_counter = 1.0
    c = LaneController(p)
    _, steer, _ = c.step(0.0, 0.03, True, straight, 0.1, 1.0, lat=0.1)
    assert steer > 0.02


def test_heading_toward_curve_keeps_floor():
    # 12-04 bag 173155 121~128 s: 안쪽 선에 붙어 우커브를 돌 때 PP 는 왼쪽인데 경로는 이미 오른쪽을 향함
    # → 게이트가 ff 를 끄면 0° 로 직진해 바깥으로 밀림. 경로 방향이 커브 쪽이면 ff 유지.
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.3, curv_ff_gate_heading=0.03)
    xs = np.linspace(0.4, 1.0, 16)
    R = 0.7
    right = np.column_stack([xs, -(R - np.sqrt(R * R - (xs - 0.4) ** 2))])
    want, ff = curvature_floor(0.15, right, p, heading=-0.10)    # 경로가 오른쪽을 향함 → ff 사용
    assert ff < -0.2 and want == ff
    assert curvature_floor(0.15, right, p, heading=0.20) == (0.15, 0.0)   # 왼쪽을 향함 → 예전처럼 게이트
    assert curvature_floor(0.15, right, p, heading=-0.01) == (0.15, 0.0)  # 기준 미만
    p.curv_ff_gate_heading = 0.0
    assert curvature_floor(0.15, right, p, heading=-0.10) == (0.15, 0.0)  # 끄면 예전과 같음


def _arc_right(R=0.7):
    import numpy as np
    th = np.linspace(0.0, 1.0, 16)
    return np.column_stack([0.35 + R * np.sin(th), -R * (1 - np.cos(th))])


def test_lost_in_curve_searches_toward_curve_then_stops():
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.3, lost_search_dist=0.8, lost_search_speed=0.3,
                      steer_filter=1.0, accel=100.0)
    c = LaneController(p)
    t, dt, odo = 0.0, 0.033, 10.0
    for _ in range(5):                                     # 우커브 주행
        c.step(t, dt, True, _arc_right(), -0.3, 0.8, lat=0.0, odo=odo)
        t += dt
        odo += 0.03
    v, steer, info = c.step(t, dt, False, None, 0.0, 0.8, odo=odo)   # 놓침
    assert info.get('lost_search') == -1 and v == 0.3 and steer == -p.max_steer_right
    v, steer, info = c.step(t + dt, dt, False, None, 0.0, 0.3, odo=odo + 0.5)
    assert info.get('lost_search') == -1
    v, _, info = c.step(t + 0.5, dt, False, None, 0.0, 0.3, odo=odo + 0.85)  # 0.8 m 넘음 → 정지
    assert 'lost_search' not in info and v == 0.0
    v, _, info = c.step(t + 0.6, dt, False, None, 0.0, 0.0, odo=odo + 0.85)  # 다시 찾지 않음
    assert 'lost_search' not in info and v == 0.0
    v, _, info = c.step(t + 0.7, dt, True, _arc_right(), -0.3, 0.0, lat=0.0, odo=odo + 0.85)
    assert v > 0.0                                          # 다시 잡으면 출발


def test_lost_on_straight_stops_as_before():
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(lost_search_dist=0.8, accel=100.0)
    c = LaneController(p)
    t, dt = 0.0, 0.033
    for _ in range(5):
        c.step(t, dt, True, _straight(0.0), 0.0, 0.8, lat=0.0, odo=1.0)
        t += dt
    _, _, info = c.step(t, dt, False, None, 0.0, 0.8, odo=1.0)
    assert 'lost_search' not in info                        # 직선 → 예전처럼 잠깐 유지 후 정지
    v, _, _ = c.step(t + 1.0, dt, False, None, 0.0, 0.0, odo=1.0)
    assert v == 0.0


def test_lost_search_vetoed_when_heading_opposes():
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.3, lost_search_dist=0.8)
    c = LaneController(p)
    c.step(0.0, 0.033, True, _arc_right(), 0.5, 0.8, lat=0.0, odo=1.0)   # 우커브인데 경로가 왼쪽 30° 향함
    _, _, info = c.step(0.033, 0.033, False, None, 0.0, 0.8, odo=1.0)
    assert 'lost_search' not in info
