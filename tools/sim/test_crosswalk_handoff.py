"""서행 노드와 횡단보도 노드 사이의 실제 메시지 계약을 ROS 없이 검사한다."""

import sys
from pathlib import Path
from unittest.mock import patch


def test_zero_output_does_not_replace_slow_target():
    with patch.dict(sys.modules), patch.object(sys, 'path', sys.path.copy()):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ros_stubs
        ros_stubs.install()
        from ackermann_msgs.msg import AckermannDriveStamped
        from std_msgs.msg import Float32, Float32MultiArray, Float64, Int8
        from autorace_crosswalk.node import CrosswalkNode
        from autorace_slow.node import SlowNode

        slow, crosswalk = SlowNode(), CrosswalkNode()
        lane = AckermannDriveStamped()
        slow.feed('/course/stage', Int8(data=4))
        crosswalk.feed('/course/stage', Int8(data=4))
        with patch('time.monotonic', return_value=10):
            lane.drive.speed = 1.0
            slow.feed('/mission/lane', lane)
            slow.feed('/encoder/speed', Float32(data=1.0))
            slow.feed('/lane/target', Float32MultiArray([1, 0, 0, 0, 0.2, -1, -1, 0.3]))
            slow.tick()
            slow.feed('/encoder/distance', Float64(data=0.2))
            lane.drive.speed = 0.0
            slow.feed('/mission/lane', lane)
            slow.tick()
            for topic in ('/slow/target_speed', '/mission/slow/command_04'):
                crosswalk.feed(topic, slow.pubs[topic].msgs[-1])
            crosswalk.feed('/mission/lane', lane)
            crosswalk.feed('/encoder/speed', Float32(data=0.0))
            crosswalk.feed('/lane/target', Float32MultiArray([1, 0, 0, 0, 0.8, 0.87]))
            crosswalk.tick()
            assert crosswalk.pub.msgs[-1].drive.speed == 0
            assert crosswalk.mission.state == 'APPROACH'

            assert crosswalk.cap == slow.mission.target == 0.45

        # 서행 메시지가 끊기고 차선이 복구돼도 정상 서행 상한까지만 가속한다.
        with patch('time.monotonic', return_value=15):
            lane.drive.speed = 1.0
            crosswalk.feed('/mission/lane', lane)
            crosswalk.feed('/encoder/speed', Float32(data=0.0))
            for _ in range(30):
                crosswalk.tick()
            assert crosswalk.pub.msgs[-1].drive.speed == crosswalk.cap == 0.45
            assert crosswalk.mission.state == 'APPROACH'


def test_near_line_callbacks_start_hold_once_after_encoder_drift():
    with patch.dict(sys.modules), patch.object(sys, 'path', sys.path.copy()):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ros_stubs
        ros_stubs.install()
        from ackermann_msgs.msg import AckermannDriveStamped
        from std_msgs.msg import Float32, Float32MultiArray, Float64, Int8
        from autorace_crosswalk.node import CrosswalkNode

        node = CrosswalkNode()
        lane = AckermannDriveStamped()
        lane.drive.speed = 0.98
        with patch('time.monotonic', return_value=10):
            node.feed('/course/stage', Int8(data=5))
            node.feed('/mission/lane', lane)
            node.feed('/encoder/speed', Float32(data=0.45))
            node.feed('/lane/target', Float32MultiArray([1, 0, 0, 0, -1, 0.87]))
            node.tick()
        node.mission.stop.target_s = 23.99
        with patch('time.monotonic', return_value=11):
            node.feed('/encoder/distance', Float64(data=24.514))
            node.feed('/encoder/speed', Float32(data=0))
            node.feed('/mission/lane', lane)
            node.feed('/lane/target', Float32MultiArray([1, 0, 0, 0, -1, 0.092]))
            for _ in range(10):
                node.tick()
            assert node.mission.arrival_count == 1
        with patch('time.monotonic', return_value=11.4):
            node.feed('/encoder/speed', Float32(data=0))
            node.tick()
            assert node.mission.arrival_count == 0
        for t in (12.0, 12.05, 12.10):
            with patch('time.monotonic', return_value=t):
                node.feed('/mission/lane', lane)
                node.feed('/encoder/speed', Float32(data=0))
                node.feed('/lane/target', Float32MultiArray([1, 0, 0, 0, -1, 0.092]))
                node.tick()
        assert node.mission.state == 'HOLD' and node.pub.msgs[-1].drive.speed == 0
        with patch('time.monotonic', return_value=15.41):
            node.feed('/encoder/speed', Float32(data=0))
            node.tick()
            assert node.mission.state == 'PASS'
