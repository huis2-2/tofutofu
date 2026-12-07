#!/usr/bin/env python3
"""rosbag 에서 장애물 미션 판단 기록만 시간순으로 출력 (실차에서 왜 섰는지 보기).

  source /opt/ros/humble/setup.bash
  python3 tools/objavoid_log.py ~/bags/run_20261207_141204

출력: 시작 기준 초, 토픽, 내용
  /objavoid/state     판단이 바뀔 때마다 (상태·이유·차로 번호·경계·앞막힘·후보 탈락 이유·속도)
  /lane/change        차선 변경 요청
  /mux/active_source  지금 차를 모는 미션
  /course/stage       구간 (바뀔 때만)
"""

import os
import sys

TOPICS = ('/objavoid/state', '/lane/change', '/mux/active_source', '/course/stage')


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    bag = sys.argv[1]
    reader = rosbag2_py.SequentialReader()
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(bag)) else 'sqlite3'
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = [t for t in TOPICS if t not in types]
    if missing:
        print(f'이 bag 에 없음: {missing}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in TOPICS if t in types]))
    cls = {t: get_message(types[t]) for t in TOPICS if t in types}
    start, last_stage = None, None
    rows = []
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t = t_ns * 1e-9
        start = t if start is None else start
        msg = deserialize_message(data, cls[topic])
        if topic == '/course/stage':
            if msg.data == last_stage:
                continue
            last_stage = msg.data
        rows.append((t, topic, msg.data))
    if not rows:
        print('기록 없음')
        return
    start = min(r[0] for r in rows)
    for t, topic, value in sorted(rows):
        print(f'{t - start:7.2f}  {topic:20s} {value}')


if __name__ == '__main__':
    main()
