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


def test_lost_search_direction_from_curvature_sum_not_last_blip():
    """12-09 bag 235735: 우커브 0.6 초 뒤 2차식 오차로 왼쪽 곡률 0.17 초 → 놓치면 오른쪽으로 찾아야 함 (free_lr 구간)."""
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(curv_ff=0.8, curv_ff_x=0.3, lost_search_dist=0.8, steer_filter=1.0, accel=100.0,
                      curve_right_only=0.0)
    c = LaneController(p)
    left = _arc_right()
    left[:, 1] *= -1
    t, dt, odo = 0.0, 0.033, 10.0
    for _ in range(18):                                    # 우커브 0.6 초
        c.step(t, dt, True, _arc_right(), -0.3, 0.5, lat=0.0, odo=odo)
        t += dt
        odo += 0.02
    for _ in range(5):                                     # 왼쪽 곡률 잠깐
        c.step(t, dt, True, left, 0.0, 0.5, lat=0.0, odo=odo)
        t += dt
        odo += 0.02
    _, steer, info = c.step(t, dt, False, None, 0.0, 0.5, odo=odo)
    assert info.get('lost_search') == -1 and steer < 0
    p.lost_search_dir_sec = 0.1                            # 창을 줄이면 예전처럼 마지막 방향(왼쪽)
    c2 = LaneController(p)
    for _ in range(18):
        c2.step(t, dt, True, _arc_right(), -0.3, 0.5, lat=0.0, odo=odo)
        t += dt
    for _ in range(5):
        c2.step(t, dt, True, left, 0.0, 0.5, lat=0.0, odo=odo)
        t += dt
    _, _, info = c2.step(t, dt, False, None, 0.0, 0.5, odo=odo)
    assert info.get('lost_search') == 1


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


def test_steer_rate_limit():
    import math
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 1.2, 10)
    left = np.column_stack([xs, 0.3 * xs])               # 왼쪽으로 크게 꺾는 경로
    dt = 0.033
    free = LaneController(ControlParams(steer_filter=1.0))
    _, s_free, _ = free.step(0.0, dt, True, left, 0.0, 0.5, lat=0.0)
    lim = LaneController(ControlParams(steer_filter=1.0, steer_rate_max=2.0))
    steers = []
    for i in range(20):
        _, s, _ = lim.step(i * dt, dt, True, left, 0.0, 0.5, lat=0.0)
        steers.append(s)
    assert s_free > 2.0 * dt * 2                          # 제한이 없으면 한 번에 크게 꺾음
    assert all(abs(b - a) <= 2.0 * dt + 1e-9 for a, b in zip([0.0] + steers, steers))
    assert math.isclose(steers[-1], s_free, abs_tol=1e-6)  # 결국 같은 각까지 따라감


def test_steer_rate_limit_off_by_default():
    from autorace_lane.control_core import ControlParams
    assert ControlParams().steer_rate_max == 0.0


def test_ff_fades_with_inside_offset():
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    xs = np.linspace(0.35, 1.2, 12)
    p = ControlParams(curv_ff=1.5, curv_ff_x=0.3, curv_ff_min=0.25, curv_ff_inside=0.20,
                      curv_ff_pp_tol=1.0, curv_ff_inside_fade=1.0)
    def right_curve(y0):                                  # 우커브 (곡률 −1), 시작점이 y0 만큼 왼쪽
        return np.column_stack([xs, y0 - 0.5 * (xs - xs[0]) ** 2])
    ffs = [curvature_floor(0.0, right_curve(y0), p)[1] for y0 in (0.0, 0.05, 0.10, 0.15, 0.25)]
    assert ffs[0] < 0                                     # 안쪽 아님 → ff 전부
    assert ffs[0] < ffs[1] < ffs[2] < ffs[3] < 0          # 안쪽으로 갈수록 연속으로 줄어듦
    assert abs(ffs[2] - 0.5 * ffs[0]) < 0.02              # 절반 지점 ≈ 절반
    assert ffs[4] == 0.0                                  # inside 넘으면 0
    p.curv_ff_inside_fade = 0.0                           # 끄면 예전처럼 inside 까지는 전부
    assert abs(curvature_floor(0.0, right_curve(0.15), p)[1] - ffs[0]) < 1e-9


def test_curve_right_only_ignores_left_curvature():
    import numpy as np
    from autorace_lane.control_core import ControlParams, curve_ahead
    xs = np.linspace(0.35, 1.2, 12)
    left = np.column_stack([xs, 0.5 * (xs - xs[0]) ** 2])
    right = np.column_stack([xs, -0.5 * (xs - xs[0]) ** 2])
    p = ControlParams(curv_ff_x=0.3, curv_ff_min=0.25)
    assert curve_ahead(left, p) > 0 and curve_ahead(right, p) < 0
    p.curve_right_only = 1.0
    assert curve_ahead(left, p) == 0.0 and curve_ahead(right, p) < 0


def test_outer_line_only_uses_stronger_ff():
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    xs = np.linspace(0.35, 1.2, 12)
    right = np.column_stack([xs, -0.5 * (xs - xs[0]) ** 2])   # 우커브
    p = ControlParams(curv_ff=0.3, curv_ff_outer=0.8, curv_ff_x=0.3, curv_ff_min=0.25, curv_ff_pp_tol=1.0)
    _, ff_both = curvature_floor(0.0, right, p, only_line=0)
    _, ff_outer = curvature_floor(0.0, right, p, single=True, only_line=1)    # 왼쪽(바깥) 선만
    _, ff_inner = curvature_floor(0.0, right, p, single=True, only_line=-1)   # 오른쪽(안쪽) 선만
    assert ff_outer < ff_both < 0
    assert abs(ff_outer / ff_both - 0.8 / 0.3) < 1e-6
    assert ff_inner == ff_both                                                 # 안쪽 선만이면 그대로


def test_integral_cleared_when_curve_opposes():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 1.2, 12)
    straight = np.column_stack([xs, np.full_like(xs, 0.03)])
    right = np.column_stack([xs, 0.03 - 0.5 * (xs - xs[0]) ** 2])
    p = ControlParams(lat_ki=0.3, lat_i_max=0.06, curv_ff=0.3, curv_ff_x=0.3, curv_ff_min=0.25,
                      curv_ff_pp_tol=1.0, lat_i_curve_reset=1.0, steer_filter=1.0)
    c = LaneController(p)
    t, dt = 0.0, 0.033
    for _ in range(300):                       # 긴 직선: 왼쪽 적분이 쌓임
        c.step(t, dt, True, straight, 0.0, 1.0, lat=0.03); t += dt
    assert c.lat_i > 0.05
    _, steer, _ = c.step(t, dt, True, right, 0.0, 1.0, lat=0.03)
    assert c.lat_i == 0.0 and steer < 0        # 우커브가 보이면 적분 비우고 오른쪽으로


def test_block_counter_only_small_counter_steer():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 1.2, 12)
    p = ControlParams(curv_block_counter=1.0, curv_block_max=0.12, curv_ff=0.0, curv_ff_x=0.3,
                      curv_ff_min=0.25, steer_filter=1.0)
    # 우커브인데 경로가 왼쪽으로 조금 / 많이 비켜 있음
    small = np.column_stack([xs, 0.02 - 0.5 * (xs - xs[0]) ** 2])
    big = np.column_stack([xs, 0.40 - 0.5 * (xs - xs[0]) ** 2])
    _, s_small, _ = LaneController(p).step(0.0, 0.033, True, small, 0.0, 0.6, lat=0.0)
    _, s_big, _ = LaneController(p).step(0.0, 0.033, True, big, 0.0, 0.6, lat=0.0)
    assert s_small == 0.0                     # 작은 반대 조향 = 착시 → 0 으로 묶음
    assert s_big > 0.12                       # 크게 반대 = 실제로 안쪽 → 그대로 왼쪽


def test_outer_far_right_floor_needs_persistence_and_no_bias():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.85, 1.3, 10)
    far = np.column_stack([xs, np.full_like(xs, 0.10)])   # 왼쪽 선만, 경로가 멀리서 시작 (거의 직진)
    p = ControlParams(curve_right_only=1.0, outer_far_x=0.7, outer_far_steer=0.25, outer_far_frames=4,
                      steer_filter=1.0, curv_block_counter=0.0)
    c = LaneController(p)
    steers = [c.step(i * 0.033, 0.033, True, far, 0.0, 0.6, lat=0.1, only_line=1)[1] for i in range(5)]
    assert steers[2] > 0 and steers[3] <= -0.25 + 1e-9   # 4 번째 프레임부터 오른쪽
    c2 = LaneController(p)
    s_bias = [c2.step(i * 0.033, 0.033, True, far, 0.0, 0.6, lat=0.1, only_line=1, bias=1)[1] for i in range(5)]
    assert s_bias[-1] > 0                                 # 갈림길(bias) 에선 안 씀


def test_map_corner_floor_only_with_outer_line():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.6, 1.5, 10)
    left = np.column_stack([xs, 0.3 * (xs - xs[0])])       # 바깥(왼쪽) 선만 보이고 경로가 왼쪽을 향함 (bag 193115)
    p = ControlParams(map_corner_gain=1.0, map_corner_min=0.2, steer_filter=1.0, curv_block_counter=1.0)
    hint = {'speed_cap': 99.0, 'lost_steer': -0.39, 'lost_speed': 0.0, 'lost_dist': 0.8}
    _, s, info = LaneController(p).step(0.0, 0.033, True, left, 0.3, 0.8, lat=0.0, only_line=1, hint=hint)
    assert s <= -0.39 + 1e-6 and info['map_corner']
    _, s_both, _ = LaneController(p).step(0.0, 0.033, True, left, 0.3, 0.8, lat=0.0, only_line=0, hint=hint)
    assert s_both > -0.2                                    # 두 선 다 보이면 카메라 그대로
    _, s_off, _ = LaneController(p).step(0.0, 0.033, True, left, 0.3, 0.8, lat=0.0, only_line=1,
                                         hint=dict(hint, lost_steer=0.0))
    assert s_off > -0.2                                     # 지도상 코너 밖


def test_head_floor_only_near_map_corner():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(1.0, 1.5, 8)
    far = np.column_stack([xs, -0.16 - 0.3 * (xs - 1.0)])  # 오른쪽 선만 멀리, heading −0.47 (bag 193115 36.0 초)
    p = ControlParams(head_floor_gain=1.0, head_floor_dead=0.1, head_floor_map_gate=1.0, curve_right_only=1.0,
                      steer_filter=1.0, curv_block_counter=0.0)
    far_hint = {'speed_cap': 99.0, 'lost_steer': 0.0, 'lost_speed': 0.0, 'lost_dist': 0.8}
    _, s_far, _ = LaneController(p).step(0.0, 0.033, True, far, -0.47, 0.8, lat=0.0, only_line=-1, hint=far_hint)
    _, s_near, _ = LaneController(p).step(0.0, 0.033, True, far, -0.47, 0.8, lat=0.0, only_line=-1,
                                          hint=dict(far_hint, speed_cap=1.1))
    _, s_nomap, _ = LaneController(p).step(0.0, 0.033, True, far, -0.47, 0.8, lat=0.0, only_line=-1)
    assert s_far > -0.2 and s_near <= -0.37 + 1e-6 and s_nomap <= -0.37 + 1e-6


def test_ff_hold_decays_instead_of_dropping():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 1.2, 12)
    right = np.column_stack([xs, -0.5 * (xs - xs[0]) ** 2])
    straight = np.column_stack([xs, np.zeros_like(xs)])
    p = ControlParams(curv_ff=1.0, curv_ff_x=0.3, curv_ff_min=0.25, curv_ff_pp_tol=1.0, curv_ff_hold=0.3,
                      steer_filter=1.0, curv_block_counter=0.0)
    c = LaneController(p)
    _, s0, _ = c.step(0.0, 0.033, True, right, 0.0, 0.6, lat=0.0)
    _, s1, _ = c.step(0.1, 0.1, True, straight, 0.0, 0.6, lat=0.0)    # 한 프레임 ff 꺼짐
    _, s2, _ = c.step(0.5, 0.4, True, straight, 0.0, 0.6, lat=0.0)    # hold 지나면 0
    assert s0 < s1 < 0 and abs(s2) < 1e-6


def test_lane_yaml_controller_params_are_floats():
    # controller_node 는 ControlParams 를 float 로 선언 → yaml 에 정수(4)로 쓰면 시작하자마자 죽음 (12-04)
    import os
    import yaml
    from autorace_lane.control_core import ControlParams
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'lane.yaml')
    y = yaml.safe_load(open(path))['controller_node']['ros__parameters']
    bad = [k for k in ControlParams.__dataclass_fields__ if k in y and not isinstance(y[k], float)]
    assert not bad, f'소수점으로 적어야 함 (예: 4 → 4.0): {bad}'


def test_lost_search_right_even_if_last_heading_points_left():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 1.2, 12)
    right = np.column_stack([xs, -0.5 * (xs - xs[0]) ** 2])
    p = ControlParams(curve_right_only=1.0, lost_search_dist=0.8, lost_hold_sec=0.0, curv_ff=0.3,
                      curv_ff_x=0.3, curv_ff_min=0.25, steer_filter=1.0)
    c = LaneController(p)
    c.step(0.0, 0.033, True, right, 0.85, 1.0, lat=0.0, odo=0.0)    # 우커브 보임, 경로 방향은 왼쪽 +49° (착시)
    v, steer, info = c.step(0.1, 0.033, False, None, 0.0, 1.0, odo=0.05)
    assert info.get('lost_search') == -1 and v > 0 and steer < -0.3   # 오른쪽으로 다시 찾기


def test_free_lr_lets_left_steer_through_in_fork():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 1.2, 12)
    # 앞은 우커브인데 경로가 왼쪽으로 크게 비켜 있음 (갈림길 B 경로의 왼쪽 굽이)
    path = np.column_stack([xs, 0.40 - 0.5 * (xs - xs[0]) ** 2])
    p = ControlParams(curv_block_counter=1.0, curv_block_max=0.0, curve_right_only=1.0, curv_ff=0.0,
                      curv_ff_x=0.3, curv_ff_min=0.25, steer_filter=1.0)
    c = LaneController(p)
    _, s_lane, _ = c.step(0.0, 0.033, True, path, 0.0, 0.6, lat=0.0)
    _, s_fork, _ = LaneController(p).step(0.0, 0.033, True, path, 0.0, 0.6, lat=0.0, free_lr=True)
    assert s_lane == 0.0                      # 평소 차선: 0 으로 묶음 (예전 그대로)
    assert s_fork > 0.1                       # 갈림길: 왼쪽 그대로
    assert c.p.curve_right_only == 1.0 and c.p.curv_block_counter == 1.0   # 설정은 되돌려 둠


def test_outer_head_floor_right_when_only_outer_line_heads_right():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.48, 0.73, 6)
    path = np.column_stack([xs, 0.07 - 0.64 * (xs - xs[0])])   # 짧고 완만해 PP 는 거의 직진 (bag 140237 135.5 초)
    p = ControlParams(outer_head_min=0.5, outer_head_steer=0.35, outer_head_frames=3, steer_filter=1.0,
                      curv_block_counter=0.0)
    c = LaneController(p)
    s = [c.step(i * 0.033, 0.033, True, path, -0.8, 0.6, lat=0.0, only_line=1)[1] for i in range(4)]
    assert s[0] > -0.2 and s[3] <= -0.35 + 1e-9               # 3 프레임 연속부터 오른쪽 최소
    c2 = LaneController(p)
    s2 = [c2.step(i * 0.033, 0.033, True, path, -0.8, 0.6, lat=0.0, only_line=0)[1] for i in range(4)]
    assert s2[3] > -0.2                                        # 양쪽 선 보이면 안 씀
    c3 = LaneController(p)
    s3 = [c3.step(i * 0.033, 0.033, True, path, -0.8, 0.6, lat=0.0, only_line=1, bias=-1)[1] for i in range(4)]
    assert s3[3] > -0.2                                        # 갈림길 bias 중엔 안 씀


def test_sharp_curve_keeps_ff_even_if_pp_opposite():
    # 12-08 bag 164233 21.5 초: 곡률 1.4~1.9 급커브 입구에서 PP 가 왼쪽 +0.11~+0.21 (2차식 착시), 경로 시작이
    # 왼쪽 9 cm → ff 꺼짐(PP 게이트 + 안쪽 판정) → 0.4 초 조향 0. 급커브면 ff 유지
    import numpy as np
    from autorace_lane.control_core import ControlParams, curvature_floor
    xs = np.linspace(0.4, 1.0, 16)
    R = 0.6
    path = np.column_stack([xs, 0.09 - (R - np.sqrt(R * R - (xs - 0.4) ** 2))])
    p = ControlParams(curv_ff=0.3, curv_ff_x=0.3, curv_ff_pp_tol=0.08, curv_ff_inside=0.06,
                      curv_ff_inside_single=0.20)
    assert curvature_floor(0.15, path, p) == (0.15, 0.0)       # 예전: 그대로 (조향 반대쪽)
    p.curv_ff_sharp_k = 1.2
    want, ff = curvature_floor(0.15, path, p)
    assert ff < -0.05 and want == ff                            # 급커브: 커브 쪽으로


def test_head_floor_steers_right_when_only_inner_line_points_right():
    # 12-08 bag 170521 17.6~18.8 초: 오른쪽(안쪽) 선만, 경로 방향 −0.2 rad, 경로가 0.6 m 앞에서 시작 → PP ≈ 0 으로 직진
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.6, 1.4, 12)
    path = np.column_stack([xs, 0.05 - 0.2 * (xs - 0.6)])
    p = ControlParams(head_floor_gain=1.0, head_floor_dead=0.10, curve_right_only=1.0)
    on = LaneController(p).step(0.0, 0.033, True, path, -0.25, 1.2, lat=0.0, only_line=-1)[2]['want']
    off = LaneController(p).step(0.0, 0.033, True, path, -0.25, 1.2, lat=0.0, only_line=-1,
                                 head_floor=False)[2]['want']
    assert on <= -0.15 + 1e-9 and off > -0.1                    # 1.0 × (0.25 − 0.10) = 0.15 오른쪽
    both = LaneController(p).step(0.0, 0.033, True, path, -0.25, 1.2, lat=0.0, only_line=0)[2]['want']
    assert both > -0.1                                          # 두 선이 다 보이면 안 씀


def test_lost_creep_goes_straight_then_stops():
    # 12-08 bag 174810 87 초: 놓치고 찾기도 끝난 뒤 서 있으면 1 m 앞 선을 영영 못 잡음 → 직진 재탐색
    from autorace_lane.control_core import ControlParams, LaneController
    p = ControlParams(lost_creep_dist=1.0, lost_creep_speed=0.3, lost_hold_sec=0.4, lost_search_dist=0.0)
    c = LaneController(p)
    v, st, info = c.step(1.0, 0.033, False, None, 0.0, 0.3, odo=5.0)
    assert info.get('lost_creep') and v > 0
    v, st, info = c.step(2.0, 0.033, False, None, 0.0, 0.3, odo=6.1)
    assert v == 0.0                                              # 1 m 가도 못 찾으면 정지
    off = LaneController(p).step(1.0, 0.033, False, None, 0.0, 0.3, odo=5.0, creep=False)[0]
    assert off == 0.0                                            # 구간 밖이면 예전처럼


def test_large_steering_caps_speed_even_when_estimated_curvature_is_zero():
    from autorace_lane.control_core import ControlParams, LaneController

    controller = LaneController(ControlParams(
        v_max=1.3, v_boost=1.4, turn_speed=0.55, start_speed=0.0,
        trust_speed=3.0, accel=100.0, steer_filter=0.5))
    straight = _straight(0.0)
    speed, _, _ = controller.step(0.0, 0.033, True, straight, 0.0, 1.0, boost=True)
    assert speed == 1.4

    for i in range(1, 6):
        speed, steer, info = controller.step(i * 0.033, 0.033, True, _straight(-0.32),
                                              0.0, 1.0, boost=True)
        assert info['kappa'] < 1e-6
        assert speed <= 0.55
    assert abs(steer) > 0.30

    speed, steer, _ = controller.step(0.20, 0.033, True, straight, 0.0, 1.0, boost=True)
    assert speed <= 0.55
    for i in range(7, 13):
        speed, steer, _ = controller.step(i * 0.033, 0.033, True, straight, 0.0, 1.0, boost=True)
    assert speed == 1.4


def test_straight_lookahead_softens_offset_correction():
    """12-10 bag 001327 19.5 초: 직선에서 오른쪽으로 15 cm 밀림, 0.85 m/s. Ld 0.46 → +0.39 (왼쪽 끝) 이던 것을 줄인다."""
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController, path_is_straight
    xs = np.linspace(0.35, 1.3, 16)
    off = np.column_stack([xs, np.full_like(xs, 0.15)])
    curve = _arc_right()
    p = ControlParams(lookahead_base=0.20, lookahead_gain=0.30, steer_filter=1.0, steer_rate_max=0.0, accel=100.0)
    assert path_is_straight(off, p) and not path_is_straight(curve, p)

    def run(v):
        c = LaneController(p)
        out = 0.0
        for k in range(15):
            _, out, _ = c.step(0.033 * k, 0.033, True, off, 0.0, v, lat=0.15)
        return out
    s_old = run(0.85)
    p.straight_lookahead = 0.70
    s_new = run(0.85)
    assert s_old > 0.3 and 0.1 < s_new < 0.2
    s_slow = run(0.3)
    p.straight_lookahead = 0.0
    assert s_slow == run(0.3)                              # 느리면 예전 그대로


def test_fork_b_turn_starts_earlier_only_with_right_turn_evidence():
    import numpy as np

    from autorace_lane.control_core import ControlParams, LaneController

    hint = {'speed_cap': 99.0, 'lost_steer': -0.39}
    params = ControlParams(fork_b_turn_gain=1.1, curv_ff=0.0, curv_ff_outer=0.0)
    ctrl = LaneController(params)
    opts = dict(hint=hint, only_line=1, fork_b=True, free_lr=True, fork_exit=True)
    _, _, straight = ctrl.step(0.0, 0.03, True, _straight(0.05), -0.43, 0.25, **opts)
    assert straight['want'] > 0.0
    x = np.linspace(0.25, 1.20, 24)
    path = np.column_stack((x, 0.05 - 0.5 * (x - 0.25)**2))
    for frame in range(1, 4):
        _, _, info = ctrl.step(frame * 0.03, 0.03, True, path, -0.43, 0.25, **opts)
        assert (info['want'] <= -0.30) == (frame == 3)


def test_fork_a_exit_ignores_a_turn_only_in_the_far_path():
    import numpy as np

    from autorace_lane.control_core import ControlParams, LaneController

    x = np.linspace(0.25, 1.20, 24)
    path = np.column_stack((x, 3.0 * np.maximum(x - 0.65, 0.0)**2))
    ctrl = LaneController(ControlParams(lookahead_base=0.9))
    _, _, info = ctrl.step(0.0, 0.03, True, path, 0.0, 0.25,
                          fork_a=True, fork_exit=True, free_lr=True)
    assert abs(info['want']) < 1e-6


def test_fork_b_confirms_right_facing_near_path_without_fitted_curvature():
    import numpy as np

    from autorace_lane.control_core import ControlParams, LaneController

    x = np.linspace(0.52, 1.0, 20)
    path = np.column_stack((x, 0.19 - 0.7 * (x - 0.52)))
    ctrl = LaneController(ControlParams(fork_b_turn_gain=1.0, fork_b_turn_dead=0.15))
    for frame in range(3):
        _, _, info = ctrl.step(frame * 0.03, 0.03, True, path, -0.52, 0.25,
                               fork_b=True, fork_exit=True, free_lr=True)
        assert (info['want'] <= -0.30) == (frame == 2)


def test_fork_a_single_left_line_needs_confirmation_for_sharp_right_turn():
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController

    xs = np.linspace(0.25, 1.0, 12)
    path = np.column_stack((xs, -0.8 * xs**2))
    params = ControlParams(fork_a_right_limit=0.08, steer_filter=1.0, curv_ff=1.0,
                           lost_search_dist=0.8, lost_hold_sec=0.4)
    opts = dict(fork_a=True, free_lr=True)
    controller = LaneController(params)
    _, steer, info = controller.step(0.0, 0.03, True, path, -0.5, 0.25,
                                     single=True, only_line=1, **opts)
    assert steer == -0.08 and info['ff'] == 0.0
    speed, steer, info = controller.step(0.5, 0.03, False, None, 0.0, 0.25, odo=0.0, **opts)
    assert speed == 0.0 and steer >= -0.08 and 'lost_search' not in info

    for lines, hint in ((False, None), (True, {'speed_cap': 99.0, 'lost_steer': -0.39})):
        _, steer, _ = LaneController(params).step(0.0, 0.03, True, path, -0.5, 0.25,
                                                  single=lines, only_line=int(lines), hint=hint, **opts)
        assert steer < -0.08


def test_cone_curve_overrides_turn_earlier_from_inside():
    """12-14 bag 182422 79~81 초: 콘 입구 직전 급우커브(곡률 -1), 차가 커브 안쪽(경로 시작 +0.12)이라
    ff 가 거의 꺼져 PP 왼쪽 → 직진. 7 구간 콘 커브 설정(overrides)이면 오른쪽으로 더 꺾는다."""
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    a = np.linspace(0.0, 1.0, 15)
    path = np.column_stack([0.32 + np.sin(a), 0.12 - (1.0 - np.cos(a))])    # R1 우커브, 시작 왼쪽 12 cm

    def steer(**kw):
        p = ControlParams(curv_ff=0.3, curv_ff_outer=0.8, curv_ff_x=0.2, curv_ff_min=0.25, curv_ff_inside=0.06,
                          curv_ff_inside_single=0.20, curv_ff_inside_fade=1.0, curv_ff_span=0.30,
                          curv_ff_kmax=2.0, curv_ff_sharp_k=1.2, trust_frames=1)
        c = LaneController(p)
        out = None
        for i in range(5):
            _, out, _ = c.step(0.033 * i, 0.033, True, path, -0.05, 0.25, False, 0.12, None, 0.0, True,
                               only_line=-1, free_lr=True, head_floor=False, **kw)
        return out

    base = steer()
    cone = steer(curve_preview=0.42, curve_ff_scale=2.0,
                 overrides={'curv_ff_sharp_k': 0.8, 'curv_ff_inside_single': 0.45})
    assert cone < base - 0.05
    assert cone < 0.0
