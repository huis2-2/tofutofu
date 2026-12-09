import math

from autorace_parking.core import Parking


def test_sequence():
    p = Parking(slot_width=0.5, turn_radius=0.55, enter_distance=0.3)
    assert p.step(0.0, -1, 0.0, 1.0) is None
    p.on_sign(0.0)
    s = 0.0
    states = []
    grid_s = 2.0  # 뒷바퀴 기준 구역 시작 위치
    while p.state != 'PARKED' and s < 10:
        dist = grid_s - s - 0.26
        out = p.step(s, dist if 0.05 < dist < 1.2 else -1, 0.0, 1.0)
        states.append((p.state, s, out))
        s += 0.005
    turn = [x for x in states if x[0] == 'TURN']
    assert abs(turn[0][1] - (2.0 + 0.75 - 0.55)) < 0.02
    assert turn[0][2][1] < 0  # 오른쪽 최대 조향
    assert abs((turn[-1][1] - turn[0][1]) - 0.55 * math.pi / 2) < 0.02
    assert p.step(s, -1, 0.0, 1.0) == (0.0, 0.0)


def test_geometry_default_fits_with_pre_shift():
    p = Parking()                       # R 0.613, pre_shift 0.12, 칸 0.27~0.85
    g = p.geometry()
    assert g['ok'], g
    assert abs(g['turn_depth'] - 0.493) < 1e-6
    assert g['front'] <= 0.85 and g['rear'] >= 0.27


def test_geometry_without_shift_hits_lower_slot():
    g = Parking(pre_shift=0.0).geometry()
    assert not g['ok'] and g['front'] > 0.85     # 아래 칸 박스 침범


def test_auto_enter_distance_centers_car():
    p = Parking(turn_radius=0.4, pre_shift=0.0, car_front=0.30, car_rear=0.08)
    want = (0.27 + 0.85) / 2 - (0.30 - 0.08) / 2
    assert abs(p.enter_distance - (want - 0.4)) < 1e-6 and p.enter_distance > 0
    assert p.geometry()['ok']


def test_shifting_only_before_turn():
    p = Parking()
    assert not p.shifting()
    p.arm(0.0)
    assert p.shifting()


def test_turn_from_horizontal_line_reference():
    """(12-09 실측) 가로선 → 칸 중심 앞 1.15 m. 가로선을 보면 주차선보다 우선."""
    p = Parking(turn_radius=0.613, ref_to_slot=1.15, slot_lateral=0.60)
    line = 3.0                       # 뒷바퀴 기준 가로선 위치
    s = 1.5
    p.observe_stop(0.0, 0.5)             # 신호등 앞(ARMED 전)에 본 선은 무시 (bag 234303)
    assert p.line_s is None
    p.arm(s)
    turn_at = None
    while p.state != 'PARKED' and s < 10:
        d = line - s - 0.26
        p.observe_stop(s, d if 0.05 < d < 1.2 else -1)
        p.step(s, 2.0 - s if s < 1.9 else -1, 0.0, 1.0)   # 주차선(엉뚱한 위치)도 보이지만 가로선 우선
        if p.state == 'TURN' and turn_at is None:
            turn_at = s
        s += 0.005
    assert abs(turn_at - (line + 1.15 - 0.613)) < 0.02


def test_horizontal_line_newer_one_ahead_replaces():
    p = Parking(ref_to_slot=1.15)
    p.arm(0.0)
    p.observe_stop(0.0, 0.5)         # 신호등 정지선
    first = p.line_s
    p.observe_stop(2.0, 0.6)         # 더 앞의 새 가로선 (주차 구역 옆)
    assert p.line_s > first + 1.0


def test_geometry_with_measured_lateral():
    g = Parking(slot_lateral=0.60).geometry()
    assert g['ok'], g
    assert abs(g['slot_near'] - 0.31) < 1e-6 and abs(g['slot_far'] - 0.89) < 1e-6


def test_ignores_crosswalk_end_line_right_after_arming():
    """bag 234818: 시작 0.66 m 뒤 횡단보도 끝 선을 잡아 2 m 일찍 회전. 진짜 주차 옆 선은 2.7 m 뒤."""
    p = Parking(ref_to_slot=1.15, line_min_after_arm=1.2)
    p.arm(28.59)
    p.observe_stop(28.92, 0.07)          # 29.25: 무시
    assert p.line_s is None
    p.observe_stop(29.84, 1.17)          # 31.27: 사용
    assert abs(p.line_s - 31.27) < 0.01


def test_first_line_after_arm_is_kept_when_replace_off():
    """bag 003359: 27.67 m 선을 잡은 뒤 28.18, 30.22 m 선으로 바뀌어 라인 지나쳐 주차."""
    p = Parking(ref_to_slot=1.15, line_min_after_arm=1.2, line_replace=False)
    p.arm(24.92)
    p.observe_stop(26.48, 0.93)
    first = p.line_s
    assert first is not None
    p.observe_stop(27.35, 0.57)
    p.observe_stop(28.97, 0.99)
    assert abs(p.line_s - first) < 0.01
