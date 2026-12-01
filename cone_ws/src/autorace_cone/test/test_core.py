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


def test_drives_through_s_course_without_hitting_cones():
    """차량 모델 + 카메라 시야(앞 0.35~1.8 m, ±50°)로 S자 통과."""
    left, right, f = s_course()
    world = np.vstack([left, right])
    cc = ConeCourse(require_yolo=False, speed=0.5, max_steer=0.349)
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
