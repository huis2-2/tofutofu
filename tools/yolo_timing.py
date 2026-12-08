#!/usr/bin/env python3
"""녹화된 /yolo/timing 구간별 p50, p95, max를 출력한다."""

import argparse
from collections import defaultdict
import json

import numpy as np

from check_bag import find_bag_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', help='rosbag 폴더')
    args = parser.parse_args()

    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import String

    topic = '/yolo/timing'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=find_bag_dir(args.path), storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))

    samples = defaultdict(list)
    while reader.has_next():
        _, data, _ = reader.read_next()
        for field, value in json.loads(deserialize_message(data, String).data).items():
            if value is not None:
                samples[field].append(value)

    if not samples:
        parser.exit(1, f'{args.path}: {topic} 기록이 없습니다.\n')

    print(f'{"stage":<18} {"samples":>8} {"p50 ms":>9} {"p95 ms":>9} {"max ms":>9}')
    for field, values in samples.items():
        p50, p95, maximum = np.percentile(values, [50, 95, 100])
        print(f'{field:<18} {len(values):8d} {p50:9.2f} {p95:9.2f} {maximum:9.2f}')


if __name__ == '__main__':
    main()
