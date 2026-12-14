import math

import numpy as np

from autorace_cone.core import (ConeCourse, ConeMap, boxes_to_pixels, build_chains, clusters,
                                fuse)


def cone(x, y, r=0.04):
    a = np.linspace(-np.pi / 2, np.pi / 2, 6)  # LiDAR 쪽 반원
    return np.column_stack([x - r * np.cos(a), y + r * np.sin(a)])


def test_clusters_and_steer_between():
    pts = np.vstack([cone(0.6, 0.35), cone(0.6, -0.15), cone(1.1, 0.45), cone(1.1, -0.05)])
    c = clusters(pts)
    assert len(c) == 4
    cc = ConeCourse(require_yolo=False)
    speed, steer = cc.step(0.0, c)
    assert speed > 0 and steer > 0.02  # 콘 중앙이 왼쪽(+0.1) → 왼쪽 조향


def test_fuse_prefers_lidar_position():
    cam = [[1.0, 0.30], [1.5, -0.2]]
    lidar = [[1.05, 0.27], [3.0, 0.0]]
    out = fuse(cam, lidar, match_dist=0.15, use_lidar_only=False)
    assert np.allclose(out, [[1.05, 0.27], [1.5, -0.2]])
    assert len(fuse(cam, lidar, use_lidar_only=True)) == 3


def test_boxes_to_pixels():
    dets = [7, 0.9, 0.4, 0.5, 0.6, 0.8, 0, 0.9, 0, 0, 0.1, 0.1]
    uv = boxes_to_pixels(dets, 7, 640, 480)
    assert np.allclose(uv, [[320.0, 384.0]])


def test_map_remembers_cone_after_passing():
    m = ConeMap(min_hits=1)
    m.add([[0.6, 0.25]])
    m.move(0.5, 0.0)
    v = m.vehicle_cones()
    assert np.allclose(v, [[0.1, 0.25]], atol=1e-6)
    m.move(0.6, 0.0)
    assert len(m.vehicle_cones()) == 0   # 0.4 m 이상 뒤 → 삭제


def s_course(n=14, spacing=0.3, half=0.27, amp=0.35, period=3.0):
    """S자 콘 두 줄. 중앙선 y = amp*sin(2πx/period). 반환: 왼쪽, 오른쪽, 중앙선 함수."""
    xs = 0.6 + spacing * np.arange(n)
    f = lambda x: amp * np.sin(2 * np.pi * (x - 0.6) / period)  # noqa: E731
    df = lambda x: amp * 2 * np.pi / period * np.cos(2 * np.pi * (x - 0.6) / period)  # noqa: E731
    nrm = np.column_stack([-df(xs), np.ones_like(xs)]) / np.sqrt(1 + df(xs) ** 2)[:, None]
    c = np.column_stack([xs, f(xs)])
    return c + half * nrm, c - half * nrm, f


def test_chains_split_s_shape():
    left, right, _ = s_course()
    cones = np.vstack([left, right])
    L, R = build_chains(cones[np.argsort(cones[:, 0])][:16])
    assert len(L) >= 6 and len(R) >= 6
    assert all(any(np.allclose(p, q) for q in left) for p in L)
    assert all(any(np.allclose(p, q) for q in right) for p in R)


import pytest  # noqa: E402


@pytest.mark.parametrize('kw', [dict(max_steer=0.349),
                                dict(max_steer=0.30, steer_gain=0.85, lookahead=0.55),
                                dict(max_steer=0.30, steer_gain=0.85, lookahead=0.55,
                                     steer_filter=0.35, max_steer_step=0.03)])  # cone.yaml
def test_drives_through_s_course_without_hitting_cones(kw):
    """차량 모델 + 카메라 시야(앞 0.35~1.8 m, ±50°)로 S자 통과."""
    left, right, f = s_course()
    world = np.vstack([left, right])
    cc = ConeCourse(require_yolo=False, speed=0.5, **kw)
    x, y, yaw, s, dt, L = 0.0, 0.0, 0.0, 0.0, 0.033, 0.26
    min_clear, worst_off, ran = 9.0, 0.0, False
    rng = np.random.default_rng(0)
    for _ in range(400):
        c, sn = math.cos(yaw), math.sin(yaw)
        rel = world - [x, y]
        veh = np.column_stack([c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]])
        vis = (veh[:, 0] > 0.35) & (veh[:, 0] < 1.8) & (np.abs(np.arctan2(veh[:, 1], veh[:, 0])) < 0.87)
        obs = veh[vis] + rng.normal(0, 0.02, (int(vis.sum()), 2))
        out = cc.step(s, obs, None, course_known=True)
        if out is None:
            if ran:
                break
            v, steer = 0.5, 0.0
        else:
            ran = True
            v, steer = out
        x += v * dt * math.cos(yaw)
        y += v * dt * math.sin(yaw)
        yaw += v * dt * math.tan(steer) / L
        s += v * dt
        # 차 몸체(뒷축~앞 0.33) 중심선의 콘 거리
        for t in np.linspace(-0.08, 0.33, 6):
            px, py = x + t * math.cos(yaw), y + t * math.sin(yaw)
            min_clear = min(min_clear, float(np.min(np.hypot(world[:, 0] - px, world[:, 1] - py))))
        if 0.8 < x < left[-1, 0] - 0.3:
            worst_off = max(worst_off, abs(y - f(x)))
    assert ran and x > left[-1, 0] - 0.2, x       # 끝까지 통과
    assert min_clear > 0.12, min_clear             # 차 반폭(~0.1) + 여유
    assert worst_off < 0.15, worst_off


def test_lidar_only_does_not_create_cones():
    m = ConeMap(min_hits=1)
    m.add([[0.8, 0.3]], create=False)          # LiDAR 단독 군집 → 새 콘 X
    assert len(m.vehicle_cones()) == 0
    m.add([[0.8, 0.3]])                        # 카메라 콘
    m.add([[0.83, 0.32]], create=False)        # LiDAR 로 위치 갱신만
    v = m.vehicle_cones()
    assert len(v) == 1 and v[0][0] > 0.8


def test_start_needs_camera_cone():
    cc = ConeCourse(require_yolo=True)
    two = [[0.6, 0.3], [0.6, -0.2]]
    assert cc.step(0.0, two, course_known=True, cam_count=0) is None
    assert cc.reason == 'no_camera_cone'
    assert cc.step(0.0, two, course_known=False, cam_count=2) is None   # 8번 아님 + YOLO 확인 없음
    assert cc.reason == 'no_arm'
    assert cc.step(0.0, two, course_known=True, cam_count=2) is not None


def test_split_fuse():
    from autorace_cone.core import split_fuse
    cones, extra = split_fuse([[1.0, 0.3]], [[1.05, 0.28], [0.3, -0.25]])
    assert np.allclose(cones, [[1.05, 0.28]])          # LiDAR 와 맞음 → LiDAR 위치
    assert np.allclose(extra, [[0.3, -0.25]])
    cones, _ = split_fuse([[1.0, 0.3], [1.2, -0.3]], [[1.05, 0.28]])
    assert np.allclose(cones, [[1.05, 0.28], [1.2, -0.3]])   # LiDAR 에 없는 카메라 콘도 씀
    cones, _ = split_fuse([[1.2, -0.3]], np.zeros((0, 2)), cam_only=False)
    assert len(cones) == 0


def test_slows_without_path():
    cc = ConeCourse(require_yolo=False, speed=0.5, blind_speed=0.2, exit_distance=1.0)
    assert cc.step(0.0, [[0.6, 0.3], [0.6, -0.2]]) is not None
    cc.map.reset()
    speed, _ = cc.step(0.05, np.zeros((0, 2)))
    assert speed <= 0.2


def test_no_start_before_fork():
    cc = ConeCourse(require_yolo=False)
    two = [[0.6, 0.3], [0.6, -0.2]]
    assert cc.step(0.0, two, course_known=True, cam_count=2, fork_ok=False) is None
    assert cc.reason == 'before_fork'
    assert cc.step(0.01, two, course_known=True, cam_count=2, fork_ok=True) is not None


def test_single_cone_starts_and_moves():
    cc = ConeCourse(require_yolo=False)
    out = cc.step(0.0, [[0.6, 0.3]], cam_count=1)   # 왼쪽 콘 하나
    assert out is not None
    speed, steer = out
    assert speed > 0
    assert cc.path is not None and cc.path[0][1] < 0.3   # 콘보다 오른쪽(안쪽)으로


def test_start_ignores_far_side_cones():
    cc = ConeCourse(require_yolo=False, start_max_y=0.6)
    assert cc.step(0.0, [[0.6, 0.9]], cam_count=1) is None   # 옆 갈래 쪽 콘


def test_keeps_moving_when_path_lost():
    """콘이 옆으로 지나가 앞에 갈 점이 없어도 서지 않고, 결국 종료된다."""
    cc = ConeCourse(require_yolo=False, speed=0.5, blind_speed=0.25, exit_distance=0.6)
    assert cc.step(0.0, [[0.6, 0.3]]) is not None
    s, ended = 0.0, False
    for _ in range(200):
        out = cc.step(s, np.zeros((0, 2)), 0.0)
        if out is None:
            ended = True
            break
        assert out[0] > 0          # 멈추지 않음
        s += out[0] * 0.033
    assert ended and cc.reason == 'exit'


def test_steer_gain_and_limit():
    path = [[0.6, 0.3]]
    full = ConeCourse(require_yolo=False, steer_gain=1.0, max_steer=0.349, steer_filter=1.0)
    soft = ConeCourse(require_yolo=False, steer_gain=0.6, max_steer=0.26, steer_filter=1.0)
    a = full.step(0.0, path + [[0.6, -0.2]])[1]
    b = soft.step(0.0, path + [[0.6, -0.2]])[1]
    assert 0 < b < a and b <= 0.26 + 1e-9


def test_pursue_target_interpolated_at_lookahead():
    """목표점 = 경로 위 정확히 lookahead 거리 (경로 점이 띄엄띄엄이어도 안 튐)."""
    from autorace_cone.core import pursue
    path = np.array([[0.3, 0.0], [0.9, 0.3]])
    _, tgt = pursue(path, 0.55, 0.26, 1.0)
    assert abs(float(np.hypot(*tgt)) - 0.55) < 1e-6
    assert 0.3 < tgt[0] < 0.9 and 0.0 < tgt[1] < 0.3
    # 점이 하나 더 생겨도 같은 선분 위면 목표 그대로
    _, tgt2 = pursue(np.array([[0.3, 0.0], [0.6, 0.15], [0.9, 0.3]]), 0.55, 0.26, 1.0)
    assert np.allclose(tgt, tgt2, atol=1e-6)


def test_steer_step_limited():
    cc = ConeCourse(require_yolo=False, steer_filter=1.0, max_steer_step=0.03, max_steer=0.349)
    _, s1 = cc.step(0.0, [[0.6, 0.45], [0.6, -0.05]])    # 왼쪽으로 크게 꺾을 상황
    assert 0 < s1 <= 0.03 + 1e-9
    _, s2 = cc.step(0.01, [[0.6, 0.45], [0.6, -0.05]])
    assert s2 - s1 <= 0.03 + 1e-9


def test_locked_side_not_taken_by_other_chain():
    """왼쪽으로 고정된 콘은 차 오른쪽(y<0)에 있어도 왼쪽 줄 첫 콘이 되고, 오른쪽 줄로 안 감."""
    cones = np.array([[0.3, -0.05], [0.5, -0.45], [0.8, 0.1], [0.9, -0.3]])
    L, R = build_chains(cones)                          # 예전: y 부호로 나눔 → 첫 콘이 오른쪽 줄
    assert any(np.allclose(p, cones[0]) for p in R)
    L, R = build_chains(cones, sides=[1, -1, 0, 0])
    assert np.allclose(L[0], cones[0])
    assert not any(np.allclose(p, cones[0]) for p in R)


def test_side_votes_lock_after_n():
    m = ConeMap(min_hits=1, side_lock_votes=3)
    m.add([[0.6, 0.3], [0.6, -0.2]])
    for k in range(3):
        m.vehicle_cones()
        assert (m.sides() == 0).all() if k == 0 else True
        m.vote_sides([1, -1])
    m.vehicle_cones()
    assert list(m.sides()) == [1, -1]
    m.vote_sides([-1, 1])                    # 고정 뒤에는 반대 표로 안 바뀜
    assert list(m.sides()) == [1, -1]


def test_lock_sides_drives_s_course():
    left, right, f = s_course()
    world = np.vstack([left, right])
    cc = ConeCourse(require_yolo=False, speed=0.5, max_steer=0.30, steer_gain=0.85, lookahead=0.55,
                    steer_filter=0.35, max_steer_step=0.03, lock_sides=True)
    x, y, yaw, s, dt, L = 0.0, 0.0, 0.0, 0.0, 0.033, 0.26
    min_clear, ran = 9.0, False
    rng = np.random.default_rng(0)
    for _ in range(400):
        c, sn = math.cos(yaw), math.sin(yaw)
        rel = world - [x, y]
        veh = np.column_stack([c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]])
        vis = (veh[:, 0] > 0.35) & (veh[:, 0] < 1.8) & (np.abs(np.arctan2(veh[:, 1], veh[:, 0])) < 0.87)
        out = cc.step(s, veh[vis] + rng.normal(0, 0.02, (int(vis.sum()), 2)), None, course_known=True)
        if out is None:
            if ran:
                break
            v, steer = 0.5, 0.0
        else:
            ran = True
            v, steer = out
        x += v * dt * math.cos(yaw)
        y += v * dt * math.sin(yaw)
        yaw += v * dt * math.tan(steer) / L
        s += v * dt
        for t in np.linspace(-0.08, 0.33, 6):
            px, py = x + t * math.cos(yaw), y + t * math.sin(yaw)
            min_clear = min(min_clear, float(np.min(np.hypot(world[:, 0] - px, world[:, 1] - py))))
    assert ran and x > left[-1, 0] - 0.2
    assert min_clear > 0.12, min_clear


def test_start_keeps_current_steering():
    # 12-08 bag 180552 71.2 초: 갈림길 코너에서 −0.35 로 꺾던 중 콘 미션 시작 → 조향 0 으로 리셋돼 콘 줄로 직진
    import numpy as np
    from autorace_cone.core import ConeCourse
    c = ConeCourse(max_steer=0.30, steer_filter=0.0, max_steer_step=0.03)
    out = c.step(0.0, np.array([[0.5, 0.3], [0.9, 0.1]]), steer_cmd=-0.35, allowed=True, course_known=True)
    assert c.active and c.steer <= -0.29


def test_curving_single_row_is_not_split_into_two_rows():
    # 12-08 bag 182950 127 초: 왼쪽 줄이 오른쪽으로 휘어 뒷부분이 차 오른쪽(y<0)에 옴 → 예전엔 '오른쪽 줄'로 쪼개져
    # 중앙 경로가 콘 줄 위에 생김. 이어지는 콘이면 한 줄로 합쳐 그 오른쪽으로
    import numpy as np
    from autorace_cone.core import build_chains, center_path
    row = np.array([[0.55, 0.17], [0.86, 0.09], [1.51, -0.11]])
    left, right = build_chains(row)
    assert len(left) == 3 and len(right) == 0
    path = center_path(left, right, 0.25)
    assert path[-1, 1] < -0.2                                   # 줄의 오른쪽
    # 진짜 두 줄(옆에 나란히)은 그대로 두 줄
    two = np.array([[0.5, 0.25], [0.9, 0.25], [0.5, -0.25], [0.9, -0.25]])
    l2, r2 = build_chains(two)
    assert len(l2) == 2 and len(r2) == 2


def test_debug_dict_is_json():
    import json

    import numpy as np

    from autorace_cone.core import ConeCourse, debug_dict
    core = ConeCourse()
    d = debug_dict(core, 1.0, 0.3, np.array([[0.5, 0.2]]), np.zeros((0, 2)))
    out = json.loads(json.dumps(d))
    assert out['cam'] == [[0.5, 0.2]] and out['lidar'] == [] and out['target'] is None
    assert out['speed'] == 0.3 and 'left' in out and 'right' in out and 'path' in out


def test_drop_body_removes_self_cluster():
    import numpy as np

    from autorace_cone.core import drop_body
    pts = np.array([[0.16, 0.0], [0.15, -0.23], [0.6, 0.0], [-0.3, 0.0]])
    out = drop_body(pts, (-0.10, 0.34, 0.12))
    assert out.tolist() == [[0.15, -0.23], [0.6, 0.0], [-0.3, 0.0]]   # 옆 콘·앞 콘·뒤 콘은 남김
    assert len(drop_body(pts, None)) == 4 and len(drop_body(pts, (0, 0, 0))) == 4


def test_body_cone_not_in_chain():
    import numpy as np

    from autorace_cone.core import ConeCourse
    core = ConeCourse(body=(-0.10, 0.34, 0.12), require_yolo=False)
    # 통로: 왼쪽 줄 y=+0.27, 오른쪽 줄 y=-0.27, 그리고 차체 가짜 콘 (0.15, 0)
    left = [[x, 0.27] for x in (0.4, 0.7, 1.0)]
    right = [[x, -0.27] for x in (0.4, 0.7, 1.0)]
    cones = np.array(left + right + [[0.15, 0.0]])
    out = None
    for k in range(3):
        out = core.step(0.01 * k, cones, 0.0, True, course_known=True, cam_count=len(cones))
    assert out is not None
    allc = np.vstack([core.left, core.right])
    assert not ((np.abs(allc[:, 0] - 0.15) < 0.05) & (np.abs(allc[:, 1]) < 0.05)).any()
    assert abs(out[1]) < 0.05   # 가운데로 직진


def test_map_cone_drifting_into_body_is_kept():
    """12-09 bag 235735: 앞에서 본 진짜 콘이 차가 다가가며 몸통 사각형 모서리 (0.33, −0.12) 에 들어오면
    지도에서 빠지지 않아야 한다 (빠지면 어느 줄에도 없어 경로가 그 콘 쪽으로 감)."""
    import numpy as np

    from autorace_cone.core import ConeCourse
    core = ConeCourse(body=(-0.10, 0.34, 0.12), require_yolo=False, min_target_x=0.0)
    cones = np.array([[0.6, 0.22], [0.9, 0.22], [0.6, -0.20], [0.9, -0.20]])
    core.step(0.0, cones, 0.0, True, course_known=True, cam_count=4)
    core.step(0.01, cones, 0.0, True, course_known=True, cam_count=4)
    # 차가 다가가 (0.6, −0.20) 콘이 몸통 모서리 (0.33, −0.12) 에 온 상황 (지도 좌표를 직접 옮김)
    for c in core.map.cones:
        v = core.map.to_vehicle(np.array(c[:2]))
        if abs(v[0] - 0.6) < 0.05 and abs(v[1] + 0.20) < 0.05:
            c[0], c[1] = core.map.to_world(np.array([0.33, -0.12]))
    known = core.map.vehicle_cones()
    assert ((np.abs(known[:, 0] - 0.33) < 0.02) & (np.abs(known[:, 1] + 0.12) < 0.02)).any()
    core.step(0.02, np.zeros((0, 2)), 0.0, True, course_known=True, cam_count=0)
    allc = np.vstack([core.left, core.right])
    assert ((np.abs(allc[:, 0] - 0.33) < 0.02) & (np.abs(allc[:, 1] + 0.12) < 0.02)).any()


def test_near_target_counts_as_no_path():
    """12-09 bag 235735 89.1~90.2 초: 목표점이 차 바로 앞(x 0.07)이면 그쪽으로 꺾지 않고 직진 쪽으로 푼다."""
    import numpy as np

    from autorace_cone.core import ConeCourse
    for mtx, expect_turn in ((0.0, True), (0.2, False)):
        core = ConeCourse(require_yolo=False, min_target_x=mtx, max_steer_step=0.0, steer_filter=1.0,
                          seen_x=0.15, exit_distance=0.25)
        cones = np.array([[0.25, 0.20], [-0.05, -0.15]])
        out = core.step(0.0, cones, 0.0, True, course_known=True, cam_count=2)
        assert out is not None
        assert (abs(out[1]) > 0.05) == expect_turn


def test_single_cone_row_split_is_merged():
    """bag 003359 88.9 초: 대각선 한 줄의 첫 콘만 왼쪽으로 쪼개져 가운데 경로가 줄 위로 감."""
    import numpy as np

    from autorace_cone.core import build_chains
    L, R = build_chains(np.array([(0.48, 0.01), (0.78, -0.11), (1.06, -0.23), (1.29, -0.38)]), 0.7, 75)
    assert len(L) == 4 and len(R) == 0
    L, R = build_chains(np.array([(0.5, 0.27), (0.5, -0.27), (0.8, 0.27), (0.8, -0.27)]), 0.7, 75)
    assert len(L) == 2 and len(R) == 2


def test_curving_row_crossing_center_stays_one_row():
    """12-10 bag 132325 103.2 초: 오른쪽으로 휘는 왼쪽 줄의 (0.62,−0.01) 이 오른쪽 줄 첫 콘이 되어 뒤 콘까지 오른쪽 줄
    → 중앙선이 왼쪽 줄 위 → 조향 0 으로 콘 돌진. min_row_sep 이면 한 줄로 묶고, 경로는 줄 오른쪽."""
    import numpy as np

    from autorace_cone.core import build_chains, center_path
    m = np.array([[0.291, 0.144], [0.057, 0.179], [0.447, 0.084], [0.617, -0.012], [1.057, 0.027],
                  [1.095, -0.145], [1.436, -0.268]])
    L, R = build_chains(m, 0.7, 75)
    assert len(R) > 0                                   # 예전: 줄이 둘로 쪼개짐
    L, R = build_chains(m, 0.7, 75, min_row_sep=0.3)
    assert len(R) == 0 and any(np.allclose(c, (0.617, -0.012)) for c in L)
    path = center_path(L, R, 0.25, 0.65)
    near = path[(path[:, 0] > 0.4) & (path[:, 0] < 0.8)]
    assert len(near) and (near[:, 1] < -0.15).all()
    # 진짜 두 줄 (통로 0.44 m, 엇갈림) 은 그대로
    two = np.array([(0.5, 0.22), (0.67, -0.22), (0.85, 0.22), (1.02, -0.22), (1.2, 0.22)])
    a, b = build_chains(two, 0.7, 75)
    c, d = build_chains(two, 0.7, 75, min_row_sep=0.3)
    assert len(a) == len(c) and len(b) == len(d) and len(d) > 0


def test_lidar_only_cluster_creates_cone_while_active():
    """12-10 bag 132325 100~104 초: 오른쪽 줄이 카메라 화각 밖이라 LiDAR 로만 보임 → lidar_create 면 지도에 등록."""
    import numpy as np

    from autorace_cone.core import ConeCourse
    for create, want in ((False, 0), (True, 1)):
        core = ConeCourse(require_yolo=False, lidar_create=create)
        cam = np.array([[0.6, 0.22], [0.9, 0.22]])
        lid = np.array([[0.7, -0.40]])
        for k in range(3):
            core.step(0.01 * k, cam, 0.0, True, course_known=True, cam_count=2, lidar_only=lid)
        assert len(core.right) == want
    # 시작 전에는 LiDAR 만으로 시작 안 함
    core = ConeCourse(require_yolo=False, lidar_create=True)
    assert core.step(0.0, np.zeros((0, 2)), 0.0, True, course_known=True, cam_count=0,
                     lidar_only=np.array([[0.7, -0.4]])) is None


def test_blind_exit_after_last_cones():
    """12-10 bag 135651 87.1 초: 마지막 콘이 차 옆에 남아 목표점이 차 바로 앞 → +0.45 왼쪽 최대로 트랙 밖.
    목표점이 min_target_x 보다 가까운 상태가 blind_exit_distance 이어지면 종료. 0.6 m 앞에 콘이 남아 있으면 종료 안 함."""
    import numpy as np

    from autorace_cone.core import ConeCourse
    side = np.array([[0.15, 0.30], [0.25, 0.42], [0.10, -0.25]])     # 차 옆 콘만
    for far, want_exit in ((False, True), (True, False)):
        core = ConeCourse(require_yolo=False, min_target_x=0.35, blind_exit_distance=0.15, seen_x=0.4,
                          exit_distance=5.0)
        core.step(0.0, np.array([[0.6, 0.3], [0.6, -0.3]]), 0.0, True, course_known=True, cam_count=2)
        core.start_s = -1.0
        out = 1
        for k in range(1, 30):
            cones = np.vstack([side, [[1.2, 0.3]]]) if far else side
            out = core.step(0.02 * k, cones, 0.0, True, course_known=True, cam_count=len(cones))
            if out is None:
                break
        assert (out is None and core.reason == 'blind_exit') == want_exit, core.reason


def test_cone_clearance_reduces_unsafe_turn_and_pauses_for_steering(monkeypatch):
    import autorace_cone.core as core

    monkeypatch.setattr(core, 'pursue', lambda *args: (-0.24, np.array([0.55, -0.17])))
    course = core.ConeCourse(body=(-0.10, 0.34, 0.12), collision_horizon=0.30, steer_filter=1.0)
    cones = np.array([[0.55, -0.3], [0.90, -0.3], [0.55, 0.3], [0.90, 0.3]])
    obstacle = np.array([[0.28, -0.22]])
    speed, steer = course.step(0.0, cones, steer_cmd=-0.24, course_known=True, lidar_only=obstacle)
    assert speed == 0.0 and steer == -0.12
    speed, steer = course.step(0.0, cones, steer_cmd=steer, course_known=True, lidar_only=obstacle)
    assert speed > 0.0 and steer == -0.12


def test_cone_clearance_stops_when_straight_is_also_blocked(monkeypatch):
    import autorace_cone.core as core

    monkeypatch.setattr(core, 'pursue', lambda *args: (-0.24, np.array([0.55, -0.17])))
    course = core.ConeCourse(body=(-0.10, 0.34, 0.12), collision_horizon=0.30, steer_filter=1.0)
    cones = np.array([[0.55, -0.3], [0.90, -0.3], [0.55, 0.3], [0.90, 0.3]])
    speed, _ = course.step(0.0, cones, course_known=True, lidar_only=np.array([[0.40, 0.0]]))
    assert speed == 0.0 and course.reason == 'cone_stop'


def test_cone_waits_for_ahead_target_before_taking_steering(monkeypatch):
    import autorace_cone.core as core

    target = np.array([0.27, -0.48])
    monkeypatch.setattr(core, 'pursue', lambda *args: (-0.24, target))
    course = core.ConeCourse(min_target_x=0.35, require_entry_target=True)
    cones = np.array([[0.55, -0.3], [0.90, -0.3], [0.55, 0.3], [0.90, 0.3]])
    assert course.step(0.0, cones, steer_cmd=-0.20, course_known=True) is None
    assert course.reason == 'waiting_entry_target'
    assert not course.entry_target_acquired

    target[0] = 0.55
    speed, steer = course.step(0.05, cones, steer_cmd=-0.20, course_known=True)
    assert course.entry_target_acquired and speed > 0.0 and steer < 0.0


def test_cone_handoff_drops_steering_toward_wrong_row(monkeypatch):
    import autorace_cone.core as core

    monkeypatch.setattr(core, 'pursue', lambda *args: (-0.24, np.array([0.55, -0.17])))
    course = core.ConeCourse(require_entry_target=True, max_steer_step=0.03)
    rows = np.array([[0.55, -0.3], [0.90, -0.3], [0.55, 0.3], [0.90, 0.3]])
    speed, steer = course.step(0.0, rows, steer_cmd=0.349, course_known=True)
    assert speed > 0.0 and steer < 0.0


def test_a_branch_keeps_the_first_right_row_on_the_right():
    cones = np.array([[0.65, -0.25], [0.95, -0.31]])
    options = dict(entry_left_dist=1.5, entry_left_max_y=0.49)
    usual = ConeCourse(**options)
    usual.step(0.0, cones, course_known=True)
    assert usual.reason == 'entry_left'

    branch_a = ConeCourse(**options)
    branch_a.step(0.0, cones, course_known=True, allow_entry_left=False)
    assert branch_a.reason == 'follow'
    assert len(branch_a.right) > 0 and len(branch_a.left) == 0


def test_far_cone_conflict_crawls_but_near_conflict_stops(monkeypatch):
    import autorace_cone.core as core

    monkeypatch.setattr(core, 'pursue', lambda *args: (-0.224, np.array([0.53, -0.14])))
    course = core.ConeCourse(body=(-0.10, 0.34, 0.12), collision_horizon=0.30,
                             collision_stop_horizon=0.15, collision_crawl_speed=0.10,
                             steer_filter=1.0)
    rows = np.array([[0.55, -0.3], [0.90, -0.3], [0.55, 0.3], [0.90, 0.3]])
    speed, steer = course.step(0.0, rows, steer_cmd=-0.224, course_known=True,
                                lidar_only=np.array([[0.61, 0.09]]))
    assert (speed, steer) == (0.10, -0.224) and course.reason == 'cone_crawl'
    speed, _ = course.step(0.0, rows, steer_cmd=steer, course_known=True,
                           lidar_only=np.array([[0.43, 0.06]]))
    assert speed == 0.0 and course.reason == 'cone_stop'


def test_cone_tries_clear_opposite_steering_before_creeping_toward_cone(monkeypatch):
    import autorace_cone.core as core

    monkeypatch.setattr(core, 'pursue', lambda *args: (-0.4, np.array([0.46, -0.30])))
    course = core.ConeCourse(body=(-0.10, 0.34, 0.12), collision_horizon=0.30,
                             collision_stop_horizon=0.15, steer_filter=1.0,
                             max_steer=0.447, max_steer_left=0.349)
    rows = np.array([[0.55, -0.4], [0.90, -0.4], [0.55, 0.4], [0.90, 0.4]])
    speed, steer = course.step(0.0, rows, steer_cmd=-0.40, course_known=True,
                                lidar_only=np.array([[0.58, -0.12]]))
    assert speed == course.collision_crawl_speed and 0.0 < steer <= 0.349
    assert course.reason == 'cone_clearance'
