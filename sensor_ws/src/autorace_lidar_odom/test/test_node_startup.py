"""노드가 파라미터 선언까지 죽지 않고 만들어지는지."""
import os

import pytest

rclpy = pytest.importorskip('rclpy')
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'lidar_odom.yaml')


def test_node_starts_with_config():
    from autorace_lidar_odom.node import LidarOdomNode
    rclpy.init(args=['--ros-args', '--params-file', CONFIG])
    try:
        LidarOdomNode().destroy_node()
    finally:
        rclpy.shutdown()
