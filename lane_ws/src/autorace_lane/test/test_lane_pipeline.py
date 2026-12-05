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


def _line_pts(y, x0=0.35, x1=1.2):
    xs = np.repeat(np.arange(x0, x1, 0.005), 3)
    ys = np.full_like(xs, y) + np.tile([-0.004, 0.0, 0.004], len(xs) // 3)
    return np.column_stack([xs, ys]), np.full(len(xs), YELLOW, np.uint8)


def test_flip_check_does_not_ratchet():
    # 12-05 시뮬: 횡오차가 0 → 0.25 → 0.47 로 문턱(차선 폭 × 0.5 = 0.25) 바로 아래씩 두 번 뛰어
    # 바깥 선을 반대편 선으로 잡은 경로가 통과했다. 기준은 양쪽 선이 보였거나 변화가 작았던 값으로만 갱신
    p = LaneParams(lane_width=0.5, first_margin=0.5, flip_jump_ratio=0.5)
    est = LaneEstimator(p)
    est.prev_lat = 0.0
    xy, cls = _line_pts(0.25 + 0.20)              # 왼쪽 선만, 횡오차 +0.20 (문턱 아래)
    res = est.update(xy, cls)
    assert res.valid and abs(res.lateral_error - 0.20) < 0.02
    assert est.prev_lat == 0.0                    # 크게 바뀐 한쪽 선 프레임은 기준을 안 옮김
    est.prev_left = est.prev_right = None
    xy, cls = _line_pts(0.25 + 0.40)              # 다시 +0.20 더 (합 0.40)
    res = est.update(xy, cls)
    assert res.flip_rejected and not res.valid


def test_points_path_follows_straight_then_curve():
    # 2차식 경로는 '직선 다음 커브'를 고르게 휜 곡선으로 만들어 직선 위에서도 휘어 보였다
    R, x_c = 0.8, 0.9                             # 0.9 m 앞부터 오른쪽 커브

    def line(off):
        xs = np.arange(0.35, 1.3, 0.004)
        y = np.where(xs < x_c, off, off - ((R - off) - np.sqrt(np.maximum((R - off) ** 2 - (xs - x_c) ** 2, 0))))
        keep = xs < x_c + (R - off) * 0.9
        return np.column_stack([xs[keep], y[keep]])

    pts = np.vstack([line(0.25), line(-0.25)])
    cls = np.full(len(pts), YELLOW, np.uint8)
    new = LaneEstimator(LaneParams(path_from_points=1.0)).update(pts, cls)
    old = LaneEstimator(LaneParams(path_from_points=0.0)).update(pts, cls)
    from autorace_lane.control_core import ControlParams, ff_curvature
    straight = new.path[:, 0] < x_c - 0.1
    assert np.max(np.abs(new.path[straight, 1])) < 0.005          # 직선 구간은 곧게
    cp = ControlParams(ff_span=0.4)
    assert abs(ff_curvature(new.path, cp)) < 0.05                 # 경로 앞부분(직선) 곡률 ≈ 0
    assert ff_curvature(old.path, cp) < -0.2                       # 예전 2차식은 직선 위인데도 R3 커브로 보임
    curve = new.path[new.path[:, 0] > x_c + 0.15]
    assert len(curve) and curve[-1, 1] < -0.05                     # 커브는 따라감
