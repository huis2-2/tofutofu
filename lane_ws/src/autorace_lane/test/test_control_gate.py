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
    p = ControlParams(v_max=1.2, trust_speed=0.5, trust_sec=0.3, accel=100.0)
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


def test_lane_yaml_controller_params_are_floats():
    # controller_node 는 ControlParams 를 float 로 선언 → yaml 에 정수(4)로 쓰면 시작하자마자 죽음 (12-04)
    import os
    import yaml
    from autorace_lane.control_core import ControlParams
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'lane.yaml')
    y = yaml.safe_load(open(path))['controller_node']['ros__parameters']
    bad = [k for k in ControlParams.__dataclass_fields__ if k in y and not isinstance(y[k], float)]
    assert not bad, f'소수점으로 적어야 함 (예: 4 → 4.0): {bad}'


def test_controller_params_match_lane_yaml():
    # 커브 보정 15개를 걷어낸 뒤 yaml 에 옛 이름이 남아 있으면 조용히 무시된다 → 이름이 서로 맞아야 함
    import os
    import yaml
    from autorace_lane.control_core import ControlParams
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'lane.yaml')
    y = yaml.safe_load(open(path))['controller_node']['ros__parameters']
    node_only = {'boost_distance', 'sign_boost_stages', 'sign_boost_max', 'sign_boost_need_course',
                 'boost_stages', 'input_timeout', 'map_hint_timeout'}
    unknown = sorted(set(y) - set(ControlParams.__dataclass_fields__) - node_only)
    assert not unknown, f'control_core 에 없는 이름: {unknown}'


def _arc(R, sign=-1, x0=0.05, n=16, length=1.2):
    """차 앞 x0 부터 반지름 R 원호 (sign -1 = 오른쪽으로 휨)."""
    import numpy as np
    s = np.linspace(0, length, n)
    return np.column_stack([x0 + R * np.sin(s / R), sign * R * (1 - np.cos(s / R))])


def test_predict_path_moves_and_rotates():
    import math
    import numpy as np
    from autorace_lane.control_core import predict_path
    path = np.column_stack([np.linspace(0.5, 1.5, 5), np.zeros(5)])
    straight = predict_path(path, 1.0, 0.0, 0.26, 0.1)        # 직진 0.1 m
    assert np.allclose(straight[:, 0], path[:, 0] - 0.1) and np.allclose(straight[:, 1], 0.0)
    turned = predict_path(path, 1.0, -0.4, 0.26, 0.1)         # 오른쪽으로 돌면서 감 → 앞 직선은 왼쪽으로 보임
    assert (turned[:, 1] > 0).all()
    k = math.tan(-0.4) / 0.26
    assert abs(math.atan2(turned[-1, 1] - turned[0, 1], turned[-1, 0] - turned[0, 0]) + k * 0.1) < 1e-6
    assert predict_path(path, 0.0, -0.4, 0.26, 0.1) is path   # 서 있으면 그대로


def test_latency_comp_turns_in_earlier_at_curve_entry():
    # 커브가 lookahead 근처로 들어오는 순간: 지연 동안 차가 더 갔을 것 → 보상하면 더 일찍·많이 꺾음
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.35, 0.65, 5)
    path = np.vstack([np.column_stack([xs, np.zeros(5)]), _arc(0.7, -1, x0=0.70, n=11)])
    on = LaneController(ControlParams(steer_tau=0.0, trust_speed=3.0))
    off = LaneController(ControlParams(steer_tau=0.0, trust_speed=3.0, latency_comp=0.0))
    s_on = on.step(0.0, 0.06, True, path, 0.0, 1.2, lat=0.0, age=0.08)[1]
    s_off = off.step(0.0, 0.06, True, path, 0.0, 1.2, lat=0.0, age=0.08)[1]
    assert s_off <= 0.0 and s_on < s_off - 0.005


def test_steer_filter_same_in_time_at_any_frame_rate():
    # 예전 steer_filter 는 프레임마다 60% → 30 번/초와 17 번/초에서 반응 속도가 달랐다. 이제 시간 상수
    from autorace_lane.control_core import ControlParams, LaneController
    path = _arc(0.8, -1)

    def after(rate, sec=0.12):
        c = LaneController(ControlParams(steer_tau=0.06, latency_comp=0.0, trust_speed=3.0))
        n = int(round(sec * rate))
        for i in range(n):
            s = c.step(i / rate, 1 / rate, True, path, 0.0, 0.8, lat=0.0)[1]
        return s

    a, b = after(30.0), after(16.7)
    assert a < -0.1 and abs(a - b) < 0.02


def test_ff_off_by_default_and_curvature():
    import math
    from autorace_lane.control_core import ControlParams, ff_curvature
    assert ControlParams().ff_gain == 0.0
    p = ControlParams(ff_span=0.4)
    assert abs(ff_curvature(_arc(0.8, -1), p) + 1 / 0.8) < 0.07       # 16 점 원호 근사 오차
    tight = ControlParams(ff_span=0.4, ff_min_path=0.2)                          # R0.3 원호는 x 로 0.3 m 도 못 감
    assert ff_curvature(_arc(0.3, -1, length=0.5), tight) == -p.ff_kmax              # 상한
    assert ff_curvature(_arc(0.8, -1, length=0.2), p) is None              # 경로가 짧으면 안 씀
    assert math.isfinite(ff_curvature(_straight(0.0), p))


def test_ff_waits_until_car_reaches_seen_curve():
    # 카메라는 0.55 m 앞부터 본다 → 거기서 본 곡률은 차가 그만큼 가야 필요 (그 전에 꺾으면 커브 안쪽을 깎음)
    import math
    from autorace_lane.control_core import ControlParams, LaneController
    path = _arc(0.8, -1, x0=0.55)                       # 커브가 0.55 m 앞에서 시작
    p = ControlParams(ff_gain=0.5, ff_span=0.4, steer_tau=0.0, latency_comp=0.0, trust_speed=3.0,
                      actuator_delay=0.08, latency_default=0.08)
    c = LaneController(p)
    first = c.step(0.0, 0.05, True, path, 0.0, 1.0, lat=0.0, odo=0.0)[2]
    assert first['ff'] == 0.0
    # 처음 본 곡률의 위치 = 0 − 1.0×0.08 + 0.55 + 0.2 = 0.67 m → 0.08 m 앞서 0.59 m 부터 씀
    on = []
    for i in range(1, 21):                      # odo 1.0 m 넘으면 보이는 경로가 너무 짧아짐
        odo = 0.05 * i
        seen = _arc(0.8, -1, x0=0.55 - odo, n=40, length=1.5)       # 같은 커브가 차 쪽으로 다가옴
        seen = seen[seen[:, 0] >= 0.32]
        info = c.step(0.05 * i, 0.05, True, seen, 0.0, 1.0, lat=0.0, odo=odo)[2]
        on.append((odo, info['ff']))
    first_on = next(odo for odo, ff in on if ff != 0.0)
    assert 0.58 <= first_on <= 0.65                     # 그 전(직선)에는 꺾지 않음
    ff = dict(on)[first_on]
    assert abs(ff - 0.5 * math.atan(0.26 * -1 / 0.8)) < 0.03


def test_ff_is_added_to_pp():
    from autorace_lane.control_core import ControlParams, LaneController
    c = LaneController(ControlParams(ff_gain=0.3, steer_tau=0.0, latency_comp=0.0, trust_speed=3.0))
    for i in range(20):
        info = c.step(0.05 * i, 0.05, True, _arc(0.8, -1, x0=0.4), 0.0, 1.0, lat=0.0, odo=0.05 * i)[2]
    assert info['ff'] < 0 and abs(info['want'] - (info['pp'] + info['ff'] + info['lat_i'])) < 1e-9


def test_no_curve_patches_left():
    # 커브 직전 반대 조향 0 묶음·안쪽 판정 같은 덧댄 규칙 없이 PP 그대로: 경로가 왼쪽에 있으면 왼쪽으로 간다
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    path = _arc(0.7, -1) + np.array([0.0, 0.15])
    c = LaneController(ControlParams(steer_tau=0.0, latency_comp=0.0, trust_speed=3.0))
    _, _, info = c.step(0.0, 0.06, True, path, 0.0, 0.5, lat=0.15)
    assert info['want'] == info['pp'] + info['ff'] + info['lat_i']


def test_lost_in_curve_searches_toward_path_end_then_stops():
    # 12-04 bag 175851 52 초: 오른쪽(안쪽) 선만 보이고 경로 끝 −42°, 조향은 거의 0 인 채로 놓침 → 오른쪽으로 찾기
    import numpy as np
    from autorace_lane.control_core import ControlParams, LaneController
    xs = np.linspace(0.36, 1.21, 16)
    path = np.column_stack([xs, 0.19 - 0.53 * ((xs - 0.36) / 0.85) ** 2])
    p = ControlParams(lost_search_dist=0.8, lost_search_speed=0.3, lost_hold_sec=0.0, steer_tau=0.0,
                      latency_comp=0.0, trust_speed=3.0)
    c = LaneController(p)
    c.step(0.0, 0.06, True, path, -0.3, 1.0, lat=0.17, odo=0.0)
    out = []
    odo = 0.05
    for i in range(60):
        v, steer, info = c.step(0.06 * (i + 1), 0.06, False, None, 0.0, 0.3, odo=odo)
        out.append((odo, v, steer, info.get('lost_search', 0)))
        odo += 0.02
    on = [o for o in out if o[3]]
    assert on and all(o[3] == -1 and o[1] == 0.3 for o in on) and on[0][2] < -0.3
    assert max(o[0] for o in on) - 0.05 < 0.8 + 1e-6
    assert out[-1][1] == 0.0


def test_lost_on_straight_stops():
    from autorace_lane.control_core import ControlParams, LaneController
    c = LaneController(ControlParams(lost_search_dist=0.8, lost_hold_sec=0.2, accel=100.0, trust_speed=3.0))
    c.step(0.0, 0.06, True, _straight(0.0), 0.0, 1.0, lat=0.0, odo=0.0)
    v1, _, info = c.step(0.1, 0.06, False, None, 0.0, 1.0, odo=0.1)
    assert not info.get('lost_search') and 0 < v1 <= 0.3          # 잠깐 유지
    v2, _, _ = c.step(0.5, 0.06, False, None, 0.0, 0.3, odo=0.2)
    assert v2 == 0.0                                               # 그 뒤 정지


def test_steer_rate_limit():
    from autorace_lane.control_core import ControlParams, LaneController
    path = _arc(0.6, -1)
    free = LaneController(ControlParams(steer_tau=0.0, latency_comp=0.0, trust_speed=3.0))
    lim = LaneController(ControlParams(steer_tau=0.0, latency_comp=0.0, trust_speed=3.0, steer_rate_max=2.0))
    s_free = free.step(0.0, 0.06, True, path, 0.0, 0.8, lat=0.0)[1]
    s_lim = lim.step(0.0, 0.06, True, path, 0.0, 0.8, lat=0.0)[1]
    assert s_free < -0.2 and abs(s_lim - (-2.0 * 0.06)) < 1e-9
