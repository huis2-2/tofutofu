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


def test_handoff_until_stop_mission_done():
    m = SlowMission(max_speed=0.4)
    m.step(0.0, 1.0, 1.0, marker_dist=0.3, line_dist=0.2, stage=3)
    assert m.step(0.25, 1.0, 1.0, stage=3) is not None
    assert m.mode == 'handoff'
    assert m.step(1.5, 1.0, 0.4, stage=5) is not None      # 횡단보도 정지 중에도 유지
    assert m.step(2.0, 1.0, 0.4, stage=6) is None          # 횡단보도 출발 후 끝


def test_marker_fallback_without_line():
    m = SlowMission()
    m.step(0.0, 1.0, 1.0, marker_dist=0.5, stage=8)
    assert m.step(0.35, 1.0, 1.0, stage=8) is None
    assert m.step(0.41, 1.0, 1.0, stage=8) is not None     # 마름모 - 0.10


def test_not_armed_outside_stage():
    m = SlowMission()
    assert m.step(0.0, 1.0, 1.0, marker_dist=0.5, line_dist=0.4, arm_allowed=False) is None
    assert m.state == IDLE
