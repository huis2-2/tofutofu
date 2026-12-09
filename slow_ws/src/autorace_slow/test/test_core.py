from autorace_slow.core import ARMED, IDLE, SLOW, SlowMission


def drive(m, s0, s1, ds=0.02, **kw):
    """s0 → s1 까지 진행. kw 의 함수는 s 를 받아 값 반환."""
    out = []
    s = s0
    while s <= s1 + 1e-9:
        args = {k: (f(s) if callable(f) else f) for k, f in kw.items()}
        out.append((s, m.step(s, **args)))
        s = round(s + ds, 6)
    return out


def test_zone2_starts_at_line_and_ends_at_next_line():
    m = SlowMission(ratio=0.5, max_speed=1.0)
    line1, diamond, line2 = 1.0, 1.10, 3.3

    def line(s):   # 카메라는 앞바퀴 앞 0.06 ~ 1.2 m 만 본다
        for ls in (line1, line2):
            d = ls - s
            if 0.06 < d < 1.2:
                return d
        return -1.0

    def mark(s):
        d = diamond - s
        return d if 0.06 < d < 1.2 else -1.0

    out = drive(m, 0.0, 4.0, v_lane=1.0, v_meas=1.0, marker_dist=mark, line_dist=line, stage=1)
    slow = [s for s, v in out if v is not None]
    assert slow, '서행이 시작되지 않음'
    assert abs(slow[0] - line1) < 0.05            # 선을 넘는 순간 시작 (미리 X)
    assert abs(slow[-1] - line2) < 0.05           # 다음 선에서 끝
    assert all(v == 0.5 for s, v in out if v is not None)
    assert m.state == IDLE


def test_entry_speed_latched():
    m = SlowMission(ratio=0.45, max_speed=1.0, min_speed=0.1)
    m.step(0.0, 1.0, 1.2, marker_dist=0.5, line_dist=0.4, stage=3)
    assert m.state == ARMED
    v = m.step(0.45, 1.0, 1.2, stage=3)
    assert m.state == SLOW and abs(v - 0.54) < 1e-6
    # 감속해서 측정 속도가 떨어져도 목표는 진입 속도 기준 그대로
    assert abs(m.step(0.6, 1.0, 0.6, stage=4) - 0.54) < 1e-6


def start_zone4(m, done=None):
    m.step(0.0, 1.0, 1.0, marker_dist=0.3, line_dist=0.2, stage=4, done=done)
    v = m.step(0.25, 1.0, 1.0, stage=4, done=done)
    assert v is not None and m.mode == 'handoff' and m.mission == 'crosswalk'
    return v


def test_handoff_until_stop_mission_done():
    m = SlowMission(max_speed=0.4)
    start_zone4(m, {'crosswalk': 0})
    assert m.step(1.5, 1.0, 0.4, stage=5, done={'crosswalk': 0}) is not None  # 정지 중에도 유지
    # 코스가 6번이 돼도 횡단보도 PASS 를 못 봤으면 유지 (장애물이 먼저 보여 6번이 된 경우 등)
    assert m.step(2.0, 1.0, 0.4, stage=6, done={'crosswalk': 0}) is not None
    assert m.step(2.1, 1.0, 0.4, stage=6, done={'crosswalk': 1}) is None      # PASS 확인 후 끝
    assert m.end_reason == 'mission_complete'


def test_cue_loss_keeps_slow():
    m = SlowMission(max_speed=0.45)
    v = start_zone4(m)
    for i in range(30):   # 표지가 안 보여도 유지
        assert m.step(0.3 + 0.1 * i, 1.0, 0.45, stage=4) == v


def test_signal_completion_does_not_end_zone4():
    m = SlowMission()
    start_zone4(m, {'crosswalk': 0, 'signal': 0})
    assert m.step(1.0, 1.0, 0.4, stage=5, done={'crosswalk': 0, 'signal': 1}) is not None


def test_old_completion_not_reused():
    m = SlowMission()
    start_zone4(m, {'crosswalk': 1})       # 지난 완료 1회 (이번 주행 서행 시작 전)
    assert m.step(1.0, 1.0, 0.4, stage=5, done={'crosswalk': 1}) is not None


def test_distance_over_keeps_limit_then_controlled_stop():
    m = SlowMission(max_speed=0.45, handoff_max=4.0, handoff_stop=8.0)
    v = start_zone4(m)
    assert m.step(4.5, 1.0, 0.45, stage=5) == v           # 4 m 넘어도 lane 속도로 안 돌아감
    assert m.warn == 'distance_limit'
    assert m.step(8.5, 1.0, 0.45, stage=5) == 0.0         # 정지 미션을 끝내 못 만나면 제어된 정지
    assert m.warn == 'controlled_stop'


def test_handoff_without_course_accepts_new_completion():
    m = SlowMission(handoff_max=4.0)
    m.zone_count = 1                                       # 두 번째 서행 → handoff
    m.step(0.0, 1.0, 1.0, marker_dist=0.3, line_dist=0.2)
    assert m.step(0.25, 1.0, 1.0) is not None and m.mode == 'handoff'
    assert m.step(4.5, 1.0, 0.4) == m.target
    assert m.step(4.5, 1.0, 0.4, done={'crosswalk': 1}) is None
    assert m.end_reason == 'mission_complete'


def test_stage_skip_requires_completion_or_explicit_abort():
    m = SlowMission()
    start_zone4(m)
    assert m.step(2.0, 1.0, 0.4, stage=6) is not None
    assert m.step(3.0, 1.0, 0.4, stage=8, done={'signal': 1}) == m.target
    assert m.step(5.0, 1.0, 0.4, stage=-1) == m.target
    assert m.step(8.5, 1.0, 0.4, stage=8) == m.target
    assert m.step(8.5, 1.0, 0.4, stage=8, done={'crosswalk': 1}) is None
    start_zone4(m)
    m.abort_handoff()
    assert m.state == IDLE and m.end_reason == 'operator_abort'


def test_marker_fallback_without_line():
    m = SlowMission()
    m.step(0.0, 1.0, 1.0, marker_dist=0.5, stage=8)
    assert m.step(0.35, 1.0, 1.0, stage=8) is None
    assert m.step(0.41, 1.0, 1.0, stage=8) is not None     # 마름모 - 0.10


def test_not_armed_outside_stage():
    m = SlowMission()
    assert m.step(0.0, 1.0, 1.0, marker_dist=0.5, line_dist=0.4, arm_allowed=False) is None
    assert m.state == IDLE


def test_first_slow_waits_for_visual_exit_despite_distance_jump():
    m = SlowMission()
    m.step(0, 1, 1, marker_dist=0.3, line_dist=0.2, stage=1)
    m.step(0.25, 1, 1, stage=2)
    assert m.step(30, 1, 1, stage=2) == m.target
    m.on_free_sign()
    assert m.state == SLOW                              # 표지만으로는 안 끝남 (선을 넘을 때 끝)
    assert m.step(30.1, 1, 1, stage=2) is None and m.end_reason == 'free_sign'   # 선을 못 봤어도 충분히 왔으면 끝
    start_zone4(m)
    m.on_free_sign()
    assert m.state == SLOW


def test_missed_first_slow_exit_hands_off_to_crosswalk():
    m = SlowMission()
    m.step(0, 1, 1, marker_dist=0.3, line_dist=0.2, stage=1)
    m.step(0.25, 1, 1, stage=2)
    m.on_crosswalk({'crosswalk': 0})
    assert m.mission == 'crosswalk'
    assert m.step(10, 1, 0, stage=5, done={'crosswalk': 0}) == m.target
    assert m.step(10, 1, 0, stage=6, done={'crosswalk': 1}) is None


def test_free_sign_waits_for_line():
    m = SlowMission(ratio=0.5, max_speed=1.0, until_line_min=1.0, until_line_max=3.0)
    m.step(0.0, 1.0, 1.0, marker_dist=0.5, line_dist=0.4, stage=1)
    assert m.step(0.45, 1.0, 1.0, stage=1) is not None and m.state == SLOW
    m.on_free_sign()                                   # 표지가 선보다 먼저 보임
    assert m.state == SLOW and m.step(1.0, 1.0, 0.5, stage=1) is not None
    m.step(1.2, 1.0, 0.5, line_dist=0.5, stage=1)      # 다음 선이 앞에 보임 (s=1.7)
    assert m.step(1.6, 1.0, 0.5, stage=1) is not None
    assert m.step(1.75, 1.0, 0.5, stage=1) is None and m.end_reason == 'next_line'


def test_zigzag_starts_without_line():
    m = SlowMission(ratio=0.5, max_speed=1.0)
    out = drive(m, 0.0, 1.0, v_lane=1.0, v_meas=1.0, zigzag=lambda s: s >= 0.5, stage=8)
    slow = [s for s, v in out if v is not None]
    assert slow and abs(slow[0] - 0.5) < 0.03
    assert m.reason == 'zigzag'


def test_zigzag_waits_for_visible_line():
    m = SlowMission(ratio=0.5, max_speed=1.0)

    def line(s):
        d = 1.0 - s
        return d if 0.06 < d < 1.2 else -1.0

    out = drive(m, 0.0, 1.5, v_lane=1.0, v_meas=1.0, line_dist=line, zigzag=True, stage=8)
    slow = [s for s, v in out if v is not None]
    assert slow and abs(slow[0] - 1.0) < 0.05     # 선이 보이면 선에서 시작 (미리 X)
    assert m.reason == 'line'


def test_speed_offset_raises_slow_target_before_the_lane_cap():
    mission = SlowMission(ratio=0.45, min_speed=0.35, max_speed=0.75, speed_offset=0.30)
    mission.step(0.0, 1.0, 0.8, marker_dist=0.3, line_dist=0.2, stage=4)
    assert abs(mission.step(0.25, 1.0, 0.8, stage=4) - 0.66) < 1e-6
    assert mission.step(0.35, 0.5, 0.8, stage=4) == 0.5
    assert mission.step(0.45, 0.0, 0.8, stage=4) == 0.0


def test_entry_ratio_caps_target_below_half_of_entry_speed():
    # bag 131343: 진입 0.42 m/s → offset·min_speed 로 목표 0.49 (진입보다 빠름) → 50% 로 자름
    m = SlowMission(ratio=0.45, min_speed=0.35, max_speed=0.75, speed_offset=0.30, max_entry_ratio=0.5)
    m.step(0.0, 1.0, 0.42, marker_dist=0.3, line_dist=0.2, stage=1)
    assert abs(m.step(0.25, 1.0, 0.42, stage=1) - 0.21) < 1e-6
    m = SlowMission(ratio=0.45, min_speed=0.35, max_speed=0.75, speed_offset=0.30, max_entry_ratio=0.5)
    m.step(0.0, 1.5, 1.4, marker_dist=0.3, line_dist=0.2, stage=4)
    assert abs(m.step(0.25, 1.5, 1.4, stage=4) - 0.70) < 1e-6   # 1.4×0.45+0.30=0.93 → 0.70


def test_floor_speed_keeps_slow_target_drivable():
    # bag 133146: 진입 0.33 → 50% = 0.17 → 가다 서다. 하한 0.30
    m = SlowMission(ratio=0.45, min_speed=0.35, max_speed=0.75, speed_offset=0.30, max_entry_ratio=0.5,
                    floor_speed=0.30)
    m.step(0.0, 1.0, 0.33, marker_dist=0.3, line_dist=0.2, stage=1)
    assert abs(m.step(0.25, 1.0, 0.33, stage=1) - 0.30) < 1e-6
    m = SlowMission(ratio=0.45, min_speed=0.35, max_speed=0.75, speed_offset=0.30, max_entry_ratio=0.5,
                    floor_speed=0.30)
    m.step(0.0, 1.5, 1.2, marker_dist=0.3, line_dist=0.2, stage=1)
    assert abs(m.step(0.25, 1.5, 1.2, stage=1) - 0.60) < 1e-6    # 빠르게 들어오면 50% 그대로
