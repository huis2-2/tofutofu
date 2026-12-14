"""합성 차선(곡선)을 카메라 모델로 마스크에 그려서 전체 파이프라인을 검증."""


import cv2
import numpy as np

from autorace_lane.control_core import ControlParams, LaneController
from autorace_lane.ground import GroundModel
from autorace_lane.lane_core import DASHED, LaneEstimator, LaneParams, YELLOW

MW, MH = 320, 240


def render(model, lines, width_m=0.025):
    """lines: [(cls, f(x)->y)] 지면 선 → 마스크."""
    mask = np.zeros((MH, MW), np.uint8)
    xs = np.linspace(0.2, 2.5, 200)
    for cls, f in lines:
        left = np.column_stack([xs, f(xs) + width_m / 2])
        right = np.column_stack([xs, f(xs) - width_m / 2])
        poly = np.vstack([left, right[::-1]])
        uv = model.ground_to_image(poly) * [MW / 640, MH / 480]
        cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], cls)
    return mask


def run(mask, model, est, bias=0):
    p = est.p
    lut = model.build_lut(MW, MH, p.x_min - 0.05, p.x_max + 0.05, 1.5)
    vv, uu = np.nonzero(mask)
    xy = lut[vv, uu].astype(np.float64)
    cls = mask[vv, uu]
    ok = np.isfinite(xy[:, 0])
    return est.update(xy[ok], cls[ok], bias)


def model():
    return GroundModel(640, 480, '', cam_x=0.25, cam_h=0.20, pitch_deg=25, hfov_deg=100)


def test_round_trip():
    m = model()
    pts = np.array([[0.5, 0.0], [1.0, 0.3], [0.8, -0.2]])
    uv = m.ground_to_image(pts)
    back = m.image_to_ground(uv)
    assert np.allclose(back, pts, atol=1e-6)
    # 화면 아래는 가깝고 위는 멀다
    assert m.ground_to_image(np.array([[0.5, 0.0]]))[0, 1] > m.ground_to_image(np.array([[1.5, 0.0]]))[0, 1]


def test_fork_tracks_outside_of_yellow_divider_in_both_directions():
    x = np.repeat(np.linspace(0.32, 1.8, 160), 3)
    for side in (1, -1):
        divider = np.column_stack((x, np.full(len(x), side * 0.25)))
        outer = np.column_stack((x, np.full(len(x), side * 0.75)))
        points = np.vstack((divider, outer))
        est = LaneEstimator(LaneParams())
        result = est.update(points, np.full(len(points), YELLOW), bias=side, fork_zone=True)
        assert result.valid
        assert side * result.lateral_error > 0.40


def test_fork_can_follow_inside_dashed_line_when_outer_line_is_missing():
    x = np.repeat(np.linspace(0.32, 1.8, 160), 3)
    for side in (1, -1):
        inside = np.column_stack((x, np.full(len(x), -side * 0.10)))
        result = LaneEstimator(LaneParams()).update(
            inside, np.full(len(inside), DASHED), bias=side, fork_zone=True)
        assert result.valid
        assert side * result.lateral_error > 0.10


def test_fork_b_centers_between_inside_dash_and_adjacent_yellow():
    x = np.repeat(np.linspace(0.32, 1.8, 160), 3)
    inside, right, far_right = (np.column_stack((x, np.full(len(x), y)))
                                for y in (0.10, -0.40, -0.90))
    points = np.vstack((inside, right, far_right))
    classes = np.repeat([DASHED, YELLOW, YELLOW], len(x))
    result = LaneEstimator(LaneParams()).update(points, classes, bias=-1, fork_zone=True)
    assert result.valid and result.left.poly is not None and result.right.poly is not None
    assert abs(result.lateral_error + 0.15) < 0.06


def test_straight_offset():
    m = model()
    est = LaneEstimator(LaneParams())
    # 차가 차선 중앙에서 오른쪽으로 0.05 치우침 → 중앙선은 y=+0.05
    mask = render(m, [(YELLOW, lambda x: 0.05 + 0.25 + 0 * x),
                      (YELLOW, lambda x: 0.05 - 0.25 + 0 * x)])
    res = run(mask, m, est)
    assert res.valid and res.left.poly is not None and res.right.poly is not None
    assert abs(res.lateral_error - 0.05) < 0.02, res.lateral_error
    assert abs(res.heading) < 0.05


def test_curve_one_side_and_steer():
    m = model()
    R = 0.9  # 왼쪽으로 도는 커브 (중심 y=+R)
    center = lambda x: R - np.sqrt(np.maximum(R * R - x * x, 0))  # noqa: E731
    est = LaneEstimator(LaneParams())
    outer = lambda x: R - np.sqrt(np.maximum((R + 0.25) ** 2 - x * x, 0))  # noqa: E731
    mask = render(m, [(YELLOW, outer)])  # 오른쪽(바깥) 선만 보임
    res = run(mask, m, est)
    assert res.valid and res.right.poly is not None and res.left.poly is None
    y_true = center(0.55)
    assert abs(res.lateral_error - y_true) < 0.06, (res.lateral_error, y_true)
    ctrl = LaneController(ControlParams())
    v, steer, _ = ctrl.step(0.0, 0.03, True, res.path, res.heading, 0.8)
    assert steer > 0.1  # 왼쪽 조향


def test_dashed_and_lane_change():
    m = model()
    est = LaneEstimator(LaneParams())
    lines = [(YELLOW, lambda x: 0.25 + 0.50 + 0 * x), (DASHED, lambda x: 0.25 + 0 * x),
             (YELLOW, lambda x: -0.25 + 0 * x)]
    mask = render(m, lines)
    res = run(mask, m, est)
    assert abs(res.lateral_error) < 0.03
    assert res.left.dashed_ratio > 0.5 and res.right.dashed_ratio < 0.5
    est.lane_change(+1)
    res = run(mask, m, est)
    assert abs(res.lateral_error - 0.50) < 0.05, res.lateral_error


def test_fork_bias():
    m = model()
    est = LaneEstimator(LaneParams())
    # 갈림길: 왼쪽 길은 왼쪽으로, 오른쪽 길은 오른쪽으로 벌어짐
    lines = [(YELLOW, lambda x: 0.25 + 0.3 * x * x), (YELLOW, lambda x: -0.25 - 0.3 * x * x)]
    mask = render(m, lines)
    res_a = run(mask, m, LaneEstimator(LaneParams()), bias=+1)
    res_b = run(mask, m, LaneEstimator(LaneParams()), bias=-1)
    assert res_a.path[-1, 1] > 0.2 and res_b.path[-1, 1] < -0.2
    del est


def test_crosswalk_distance():
    m = model()
    est = LaneEstimator(LaneParams())
    mask = render(m, [(YELLOW, lambda x: 0.25 + 0 * x), (YELLOW, lambda x: -0.25 + 0 * x)])
    cw = np.array([[1.0, 0.2], [1.0, -0.2], [1.3, -0.2], [1.3, 0.2]])
    uv = m.ground_to_image(cw) * [MW / 640, MH / 480]
    cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], 5)
    res = run(mask, m, est)
    assert abs(res.crosswalk - (1.0 - 0.26)) < 0.04, res.crosswalk


def test_steep_camera_57deg():
    """실제 장착 각도(57도 숙임): 보이는 범위가 짧아도 경로가 보이는 범위 안에서 나와야 함."""
    m = GroundModel(640, 480, '', cam_x=0.25, cam_h=0.20, pitch_deg=57, hfov_deg=100)
    est = LaneEstimator(LaneParams())
    mask = render(m, [(YELLOW, lambda x: 0.03 + 0.25 + 0 * x), (YELLOW, lambda x: 0.03 - 0.25 + 0 * x)])
    res = run(mask, m, est)
    assert res.valid
    assert abs(res.lateral_error - 0.03) < 0.02, res.lateral_error
    assert res.path[-1, 0] < 1.1  # 보이는 범위(~1.0m) 밖으로 외삽하지 않음


def test_camera_40deg_and_offset():
    """대회 장착 각도(40도): 경로 + /lane/offset (주차 전 왼쪽으로 붙기)."""
    m = GroundModel(640, 480, '', cam_x=0.33, cam_h=0.115, pitch_deg=40, hfov_deg=100)
    est = LaneEstimator(LaneParams(x_max=1.5))
    mask = render(m, [(YELLOW, lambda x: 0.25 + 0 * x), (YELLOW, lambda x: -0.25 + 0 * x)])
    res = run(mask, m, est)
    assert res.valid and abs(res.lateral_error) < 0.02, res.lateral_error
    lut = m.build_lut(MW, MH, est.p.x_min - 0.05, est.p.x_max + 0.05, 1.5)
    vv, uu = np.nonzero(mask)
    xy = lut[vv, uu].astype(np.float64)
    ok = np.isfinite(xy[:, 0])
    res = est.update(xy[ok], mask[vv, uu][ok], 0, offset=0.12)
    assert abs(res.lateral_error - 0.12) < 0.02
    assert abs(np.mean(res.path[:, 1]) - 0.12) < 0.03


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k)


def test_curve_hug_moves_to_outside():
    import numpy as np
    from autorace_lane.lane_core import LaneParams, curve_hug
    p = LaneParams()
    R = 0.6
    xs = np.linspace(0.0, 0.5, 16)   # 원 위의 점 (x < R)
    right_curve = np.column_stack([xs, -(R - np.sqrt(R * R - xs ** 2))])
    left_curve = right_curve * [1, -1]
    straight = np.column_stack([xs, np.zeros_like(xs)])
    assert 0.05 < curve_hug(right_curve, p) <= p.hug_max      # 오른쪽 커브 → 왼쪽(+)으로
    assert -p.hug_max <= curve_hug(left_curve, p) < -0.05     # 왼쪽 커브 → 오른쪽(-)으로
    assert curve_hug(straight, p) == 0.0


def _line_points(y, cls=YELLOW):
    xs = np.repeat(np.arange(0.33, 1.15, 0.01), 3)
    ys = y + np.tile([-0.005, 0.0, 0.005], len(xs) // 3)
    return np.column_stack([xs, ys]), np.full(len(xs), cls, np.uint8)


def test_single_line_flip_rejected():
    # 커브 안쪽(오른쪽) 선을 다음 프레임에 왼쪽 선으로 잘못 잡으면 경로가 차선 폭만큼 넘어간다 → 버림
    est = LaneEstimator(LaneParams())
    xy, cls = _line_points(0.05)
    est.prev_lat = 0.05 + 0.25                    # 직전: 이 선이 오른쪽 선 → 횡오차 +0.30
    est.prev_left = np.array([0.0, 0.0, 0.05])    # 추적 상태가 꼬여 같은 선을 왼쪽으로 잡게 됨
    est.prev_right = np.array([0.0, 0.0, -0.45])
    res = est.update(xy, cls)
    assert res.flip_rejected and not res.valid
    assert np.allclose(est.prev_left, [0.0, 0.0, 0.05])     # 추적 상태는 그대로
    # 계속 같은 상태면 lost 로 쌓이다가 reset → 다시 잡음
    for _ in range(16):
        res = est.update(xy, cls)
    res = est.update(xy, cls)
    assert res.valid and not res.flip_rejected


def test_flip_check_skips_lane_change_and_two_lines():
    est = LaneEstimator(LaneParams())
    xy, cls = _line_points(0.25)
    est.prev_left = np.array([0.0, 0.0, 0.25])
    est.prev_right = np.array([0.0, 0.0, -0.25])
    res = est.update(xy, cls)
    assert res.valid and abs(res.lateral_error) < 0.03
    est.lane_change(1)                            # 왼쪽 차선으로: 같은 선이 이제 오른쪽 선 → 횡오차 +0.5 가 정상
    res = est.update(xy, cls)
    assert res.valid and not res.flip_rejected and res.lateral_error > 0.4
    # 양쪽 선이 다 보이면 검사 안 함
    est = LaneEstimator(LaneParams())
    est.prev_lat = 0.4
    a, ca = _line_points(0.25)
    b, cb = _line_points(-0.25)
    res = est.update(np.vstack([a, b]), np.concatenate([ca, cb]))
    assert res.valid and abs(res.lateral_error) < 0.03


def test_zigzag_near_lane_is_reported_even_if_not_tracked_as_boundary():
    from autorace_lane.lane_core import ZIGZAG
    m = model()
    base = [(YELLOW, lambda x: 0.25 + 0 * x), (YELLOW, lambda x: -0.25 + 0 * x)]
    est = LaneEstimator(LaneParams(lane_width=0.5))
    assert run(render(m, base), m, est).zigzag == 0
    # 차선 안쪽 가까이에 짧은 지그재그 선 (경계로는 안 잡힘)
    zig = base + [(ZIGZAG, lambda x: 0.12 + 0.04 * np.sign(np.sin(x * 30)))]
    est = LaneEstimator(LaneParams(lane_width=0.5))
    assert run(render(m, zig, width_m=0.03), m, est).zigzag >= 1


def test_adjacent_dashed_boundary_replaces_outer_solid_track():
    m = model()
    est = LaneEstimator(LaneParams())
    est.prev_right = np.array([0.0, 0.0, -0.75])
    mask = render(m, [(DASHED, lambda x: 0.25 + 0 * x),
                      (DASHED, lambda x: -0.25 + 0 * x),
                      (YELLOW, lambda x: -0.75 + 0 * x)])

    res = run(mask, m, est)

    assert res.valid
    assert res.right.dashed_ratio > 0.5
    assert abs(np.polyval(res.right.poly, 0.55) + 0.25) < 0.05


def test_lane_change_keeps_old_line_when_new_lane_unseen():
    """12-10 bag 134340 55.94 초: 박스가 흰 점선을 가려 노란선만 보임 → 오른쪽 변경 즉시 차선 놓침 → 원래 차로로 복귀.
    새 차로 선이 하나도 안 보이면 노란선을 계속 따라가며 경로만 한 차로 오른쪽."""
    m = model()
    lines = [(YELLOW, lambda x: 0.25 + 0 * x)]          # 왼쪽 노란선만 (오른쪽 점선 가려짐)
    mask = render(m, lines)
    for frames, ok in ((0, False), (90, True)):
        est = LaneEstimator(LaneParams(change_anchor_frames=frames))
        res = run(mask, m, est)
        assert res.valid and abs(res.lateral_error) < 0.05
        est.lane_change(-1)
        res = run(mask, m, est)
        if ok:
            assert res.valid and res.lateral_error < -0.4, res.lateral_error
            assert res.target_array(0)[8] == 0.0 and res.target_array(0)[9] == 0.0   # 가상 선 = 종류 모름
        else:
            assert not res.valid or res.lateral_error > -0.2


def test_fix_side_moves_right_line_on_car_left_only():
    """우커브에서 선을 놓친 뒤 바깥 선(차 왼쪽)을 '오른쪽 선'으로 잡으면 왼쪽으로 옮긴다 (bag 153206)."""
    import numpy as np
    from autorace_lane.lane_core import LaneEstimator, LaneParams, Side
    est = LaneEstimator(LaneParams())
    line = Side(poly=np.array([0.0, -0.3, 0.6]), x_near=0.4, x_far=1.0)   # y(0.4) = 0.48 > 0
    l, r, sw = est._fix_side(Side(), line)
    assert sw and l is line and r.poly is None
    # 반대 방향(왼쪽 선이 차 오른쪽)은 side_swap_right_only 기본값이면 그대로
    l, r, sw = est._fix_side(Side(poly=np.array([0.0, 0.0, -0.4]), x_near=0.4), Side())
    assert not sw and l.poly is not None
    # 장애물·갈림길 구간에서는 노드가 끈다
    est.side_swap_enabled = False
    assert not est._fix_side(Side(), line)[2]
    # 정상 오른쪽 선은 그대로
    est.side_swap_enabled = True
    assert not est._fix_side(Side(), Side(poly=np.array([0.0, 0.0, -0.26]), x_near=0.4))[2]
