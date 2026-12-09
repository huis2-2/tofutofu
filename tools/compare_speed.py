#!/usr/bin/env python3
"""bag 의 /scan 으로 LiDAR 속도(autorace_lidar_odom)를 다시 계산해 엔코더와 비교.

  source /opt/ros/jazzy/setup.bash
  python3 tools/compare_speed.py datasets/bags/run_20261209_135114 [-v] [k=v ...]   # k=v: LidarOdom 인자

출력: 스로틀 구간별(전진/중립/브레이크) LiDAR·엔코더 속도, 정면 벽 접근 거리로 본 실제 이동 vs 두 값.
"""
import os
import sys
import time

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'sensor_ws', 'src', 'autorace_lidar_odom'))
from autorace_lidar_odom.core import LidarOdom, scan_to_points  # noqa: E402


def read(bag, topics):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    t0 = r.get_metadata().starting_time.nanoseconds
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    out = {k: [] for k in topics}
    while r.has_next():
        k, d, t = r.read_next()
        out[k].append(((t - t0) / 1e9, deserialize_message(d, get_message(types[k]))))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-') and '=' not in a]
    kw = {a.split('=')[0]: float(a.split('=')[1]) for a in sys.argv[1:] if '=' in a}
    verbose = '-v' in sys.argv
    bag = args[0]
    o = read(bag, ['/scan', '/encoder/speed', '/encoder/distance', '/drive/throttle_us'])
    sp = np.array([(t, m.data) for t, m in o['/encoder/speed']])
    di = np.array([(t, m.data) for t, m in o['/encoder/distance']])
    th = np.array([(t, m.data) for t, m in o['/drive/throttle_us']])
    odom = LidarOdom(**kw)
    rows, fronts, cost = [], [], []
    for t, m in o['/scan']:
        c0 = time.perf_counter()
        pts = scan_to_points(m.ranges, m.angle_min, m.angle_increment)
        res = odom.step(t, pts)
        cost.append(time.perf_counter() - c0)
        # 정면 ±3° 거리 (차량 x 축)
        fr = pts[(pts[:, 0] > 0) & (np.abs(np.arctan2(pts[:, 1], pts[:, 0] - 0.26)) < np.radians(3))]
        fronts.append((t, np.median(fr[:, 0]) if len(fr) > 2 else np.nan))
        if res is None:
            continue
        rows.append((t, res['speed'], res['valid'], res['yaw_rate'], res['inlier'], res['rmse'], res['fwd_info'],
                     np.interp(t, sp[:, 0], sp[:, 1]), np.interp(t, th[:, 0], th[:, 1])))
    r = np.array(rows, float)
    v = r[:, 2] > 0
    print(os.path.basename(bag.rstrip('/')), 'scans %d, valid %d (%.0f%%), 계산 %.1f ms 중앙 / %.1f ms p95' % (
        len(r), v.sum(), 100 * v.mean(), 1e3 * np.median(cost), 1e3 * np.percentile(cost, 95)))
    for name, m in [('전진 >=1700', r[:, 8] >= 1700), ('중립 1680-1699', (r[:, 8] >= 1680) & (r[:, 8] < 1700)),
                    ('브레이크 <1680', r[:, 8] < 1680)]:
        m = m & v
        if m.sum() > 3:
            e = r[m, 7] - r[m, 1]
            print('  %-14s n=%3d  LiDAR %.2f  엔코더 %.2f  (엔코더-LiDAR 중앙 %+.2f, p10 %+.2f, p90 %+.2f)' % (
                name, m.sum(), np.median(r[m, 1]), np.median(r[m, 7]), np.median(e),
                np.percentile(e, 10), np.percentile(e, 90)))
    # 정면 벽 접근: 정면 거리가 꾸준히 줄어든 구간 = 실제 이동 (직진일 때만 정확)
    f = np.array(fronts)
    i = 0
    print('  정면 벽 접근 구간 (실제 / LiDAR 적분 / 엔코더):')
    while i < len(f) - 5:
        j = i
        while j + 1 < len(f) and np.isfinite(f[j + 1, 1]) and 0.0 < f[j, 1] - f[j + 1, 1] < 0.2:
            j += 1
        if f[j, 0] - f[i, 0] >= 0.8 and f[i, 1] - f[j, 1] > 0.3:
            m = (r[:, 0] > f[i, 0]) & (r[:, 0] <= f[j, 0])
            lid = np.sum(np.where(r[m, 2] > 0, r[m, 1], np.nan) * 0.1)
            nv = np.sum(m & ~v)
            enc = np.interp(f[j, 0], di[:, 0], di[:, 1]) - np.interp(f[i, 0], di[:, 0], di[:, 1])
            lid_full = np.nansum(r[m, 1] * np.diff(np.r_[f[i, 0], r[m, 0]]))
            print('    %5.1f-%5.1f  실제 %.2f  LiDAR %.2f  엔코더 %.2f%s' % (
                f[i, 0], f[j, 0], f[i, 1] - f[j, 1], lid_full, enc, '  (무효 %d)' % nv if nv else ''))
        i = j + 1
    if verbose:
        for x in r:
            print('   %.1f lidar %+.2f %s w %+.2f in %.2f rmse %.3f fwd %.2f | enc %.2f thr %d' % (
                x[0], x[1], 'ok' if x[2] else '--', x[3], x[4], x[5], x[6], x[7], x[8]))


if __name__ == '__main__':
    main()
