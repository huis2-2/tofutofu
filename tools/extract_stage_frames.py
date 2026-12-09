#!/usr/bin/env python3
"""rosbag 에서 특정 코스 구간(/course/stage) 카메라 사진을 라벨링용으로 뽑는다.

  source /opt/ros/jazzy/setup.bash
  python3 tools/extract_stage_frames.py OUT_DIR BAG [BAG ...] [--stage 6] [--step 0.15] [--still 2.0]

- 주행 거리(/encoder/distance) step m 마다 한 장, 서 있으면 still 초마다 한 장 (같은 사진 반복 방지).
- OUT_DIR/images/<bag>_<초>.jpg 로 저장 (bag 안의 압축 JPG 그대로).
- OUT_DIR/frames.csv: file, bag, t, stage, dist, yolo (bag 에 기록된 /yolo/detections 중 fixed_obstacle conf 목록).
"""

import argparse
import csv
import os

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

OBSTACLE_IDX = 8   # yolo classes.SIGN_NAMES 의 fixed_obstacle
TOPICS = ['/camera/image_raw/compressed', '/course/stage', '/encoder/distance', '/yolo/detections']


def frames(bag, stages, step, still):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    topics = [t for t in TOPICS if t in types]
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    cls = {t: get_message(types[t]) for t in topics}
    t0 = r.get_metadata().starting_time.nanoseconds
    stage, dist, dets = -1, 0.0, []
    last_d, last_t = None, None
    while r.has_next():
        tp, data, ts = r.read_next()
        t = (ts - t0) * 1e-9
        m = deserialize_message(data, cls[tp])
        if tp == '/course/stage':
            stage = int(m.data)
        elif tp == '/encoder/distance':
            dist = float(m.data)
        elif tp == '/yolo/detections':
            a = np.asarray(m.data, np.float64).reshape(-1, 6)
            dets = [round(float(c), 2) for c in a[np.round(a[:, 0]) == OBSTACLE_IDX, 1]]
        elif stage in stages:
            if last_d is None or dist - last_d >= step or t - last_t >= still:
                last_d, last_t = dist, t
                yield t, stage, dist, dets, bytes(m.data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--stage', type=int, nargs='+', default=[6])
    ap.add_argument('--step', type=float, default=0.15)
    ap.add_argument('--still', type=float, default=2.0)
    a = ap.parse_args()
    img_dir = os.path.join(a.out, 'images')
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for bag in a.bags:
        name = os.path.basename(os.path.normpath(bag)).replace('run_', '')
        n = 0
        try:
            for t, stage, dist, dets, jpg in frames(bag, a.stage, a.step, a.still):
                fn = f'{name}_{t:07.2f}.jpg'
                with open(os.path.join(img_dir, fn), 'wb') as f:
                    f.write(jpg)
                rows.append([fn, name, f'{t:.2f}', stage, f'{dist:.2f}', ' '.join(map(str, dets))])
                n += 1
        except RuntimeError as e:   # 녹화 중 끊긴 bag
            print(f'{name}: 못 읽음 ({e})')
        print(f'{name}: {n}장')
    with open(os.path.join(a.out, 'frames.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file', 'bag', 't', 'stage', 'dist', 'yolo'])
        w.writerows(rows)
    print(f'합계 {len(rows)}장 → {img_dir}')


if __name__ == '__main__':
    main()
