#!/usr/bin/env python3
"""주행 bag 의 /yolo/lane_mask 로 카메라가 바닥 캘리브레이션(camera_calib.yaml H) 뒤 몇 도 더 숙여졌는지 추정한다.

  source /opt/ros/jazzy/setup.bash && source source_all_ws.bash
  python3 tools/check_camera_pitch.py datasets/bags/run_20261210_142834          # 0~40 초 (출발~횡단보도)
  python3 tools/check_camera_pitch.py <bag> 0 40

직선 구간 프레임에서 좌/우 경계(노란선·점선) 점을 지면에 투영해 각각 직선으로 맞추고,
  평행 오차 = 왼쪽 기울기 − 오른쪽 기울기 (+ 면 멀수록 벌어짐 = 카메라가 캘리브레이션보다 더 숙여짐)
  폭 = x 0.75 m 에서 두 선 사이 (도면 500 mm + 선 20 mm = 0.52 m)
를 pitch_trim_deg 후보마다 계산한다. 평행 오차가 0 에 가깝고 폭이 0.52 m 근처인 값을 lane.yaml 의 pitch_trim_deg 에.
12-10 bag 141146·142834: +2.0 (평행 +0.01~0.03, 폭 0.52~0.53). 12-09 201411: 0.
"""

import os
import sys

import numpy as np
import rosbag2_py
import yaml
from autorace_lane.ground import GroundModel
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(ROOT, 'lane_ws/src/autorace_lane/config/camera_calib.yaml')
LANE_IDS = (1, 2)   # yellow_line, dashed_line


def read_masks(bag, t0, t1):
    start = yaml.safe_load(open(os.path.join(bag, 'metadata.yaml')))[
        'rosbag2_bagfile_information']['starting_time']['nanoseconds_since_epoch']
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/yolo/lane_mask']))
    while r.has_next():
        _, data, ts = r.read_next()
        t = (ts - start) / 1e9
        if t0 <= t <= t1:
            m = deserialize_message(data, Image)
            yield np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width]


def measure(masks, trim):
    g = GroundModel(calib_file=CALIB, pitch_trim_deg=trim)
    lut, out = None, []
    for a in masks:
        if lut is None:
            vv, uu = np.mgrid[0:a.shape[0], 0:a.shape[1]]
            uv = np.column_stack([(uu.ravel() + .5) * g.width / a.shape[1], (vv.ravel() + .5) * g.height / a.shape[0]])
            lut = g.image_to_ground(uv).reshape(a.shape[0], a.shape[1], 2)
        xy = lut[np.isin(a, LANE_IDS)]
        xy = xy[np.isfinite(xy).all(1)]
        xy = xy[(xy[:, 0] > 0.45) & (xy[:, 0] < 1.1) & (np.abs(xy[:, 1]) < 0.6)]
        left, right = xy[xy[:, 1] > 0.1], xy[xy[:, 1] < -0.1]
        if len(left) < 40 or len(right) < 40 or np.ptp(left[:, 0]) < 0.35 or np.ptp(right[:, 0]) < 0.35:
            continue
        pl, pr = np.polyfit(left[:, 0], left[:, 1], 1), np.polyfit(right[:, 0], right[:, 1], 1)
        if (np.std(left[:, 1] - np.polyval(pl, left[:, 0])) > 0.03 or
                np.std(right[:, 1] - np.polyval(pr, right[:, 0])) > 0.03 or abs(pl[0]) > 0.25 or abs(pr[0]) > 0.25):
            continue   # 커브·잡음
        w = (np.polyval(pl, 0.75) - np.polyval(pr, 0.75)) * np.cos(np.arctan((pl[0] + pr[0]) / 2))
        if 0.35 < w < 0.85:
            out.append((pl[0] - pr[0], w))
    return np.array(out).reshape(-1, 2)


def main():
    bag = sys.argv[1]
    t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
    masks = list(read_masks(bag, t0, t1))
    print(f'{bag}: 마스크 {len(masks)} 장 ({t0:.0f}~{t1:.0f} 초)')
    best = None
    for trim in np.arange(-1.0, 4.01, 0.5):
        r = measure(masks, trim)
        if len(r) < 20:
            print(f'  trim {trim:+.1f}°: 직선 프레임 {len(r)} 장 (부족)')
            continue
        par, w = np.median(r[:, 0]), np.median(r[:, 1])
        print(f'  trim {trim:+.1f}°: 프레임 {len(r):4d}  평행 오차 {par:+.3f}  폭 {w:.3f} m')
        if best is None or abs(par) < abs(best[1]):
            best = (trim, par, w)
    if best:
        print(f'→ pitch_trim_deg ≈ {best[0]:+.1f} (평행 오차 {best[1]:+.3f}, 폭 {best[2]:.3f} m, 실제 0.52 m)')


if __name__ == '__main__':
    main()
