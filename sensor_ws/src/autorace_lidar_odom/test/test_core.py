import math

import numpy as np

from autorace_lidar_odom.core import LidarOdom, icp, scan_to_points


def room_scan(x, y=0.0, yaw=0.0, n=720, walls=((-1.5, 1.2), (-1.0, 6.0)), noise=0.0, rng=None):
    """직사각형 방 (x: walls[1], y: walls[0]) 안의 차량 자세에서 본 스캔 → 차량 좌표 점 (LiDAR 원점=차량 원점)."""
    ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
    (ymin, ymax), (xmin, xmax) = walls
    r = np.full(n, np.inf)
    for i, a in enumerate(ang):
        dx, dy = math.cos(a + yaw), math.sin(a + yaw)
        best = np.inf
        for wall, lo, d, o in ((xmax, 'x', dx, x), (xmin, 'x', dx, x), (ymax, 'y', dy, y), (ymin, 'y', dy, y)):
            if abs(d) > 1e-9:
                s = (wall - o) / d
                if s > 0:
                    best = min(best, s)
        r[i] = best
    if noise and rng is not None:
        r = r + rng.normal(0, noise, n)
    return scan_to_points(r, -math.pi, 2 * math.pi / n, range_min=0.1, range_max=8.0, lidar_x=0.0, lidar_yaw=0.0)


def test_scan_to_points_mount_reversed():
    # 뒤집혀 달린 LiDAR: 스캔 180° 방향 1 m = 차 앞 1 m
    r = np.full(4, np.inf)
    r[0] = 1.0   # angle_min = -pi
    p = scan_to_points(r, -math.pi, math.pi / 2, lidar_x=0.26, lidar_yaw=math.pi)
    assert np.allclose(p, [[1.26, 0.0]], atol=1e-9)


def test_icp_recovers_motion():
    a = room_scan(0.0)
    b = room_scan(0.08, 0.01, 0.02)
    (tx, ty, th), *_ = icp(a, b)
    assert abs(tx - 0.08) < 0.01 and abs(ty - 0.01) < 0.01 and abs(th - 0.02) < 0.005


def test_odom_speed_forward():
    rng = np.random.default_rng(0)
    odom = LidarOdom()
    out = [odom.step(0.1 * k, room_scan(0.06 * k, noise=0.005, rng=rng)) for k in range(6)]
    assert out[0] is None
    v = [o['speed'] for o in out[1:]]
    assert all(o['valid'] for o in out[1:])
    assert np.allclose(v, 0.6, atol=0.05)


def test_odom_stationary_zero():
    rng = np.random.default_rng(1)
    odom = LidarOdom()
    out = [odom.step(0.1 * k, room_scan(1.0, noise=0.005, rng=rng)) for k in range(5)]
    assert all(abs(o['speed']) < 0.03 for o in out[1:])


def test_corridor_without_front_wall_invalid():
    # 앞뒤 벽이 범위 밖인 긴 복도: 옆벽만 → 전진 이동이 안 정해짐
    odom = LidarOdom()
    walls = ((-0.6, 0.6), (-50.0, 50.0))
    odom.step(0.0, room_scan(0.0, walls=walls))
    res = odom.step(0.1, room_scan(0.06, walls=walls))
    assert res is not None and not res['valid']


def test_few_points_resets():
    odom = LidarOdom()
    assert odom.step(0.0, np.zeros((10, 2))) is None
    assert odom.prev is None


def test_large_gap_skips():
    odom = LidarOdom()
    odom.step(0.0, room_scan(0.0))
    assert odom.step(1.0, room_scan(0.06)) is None
