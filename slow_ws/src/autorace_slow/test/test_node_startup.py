"""노드가 파라미터 선언까지 죽지 않고 만들어지는지."""
import os

import pytest

rclpy = pytest.importorskip('rclpy')
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'slow.yaml')


def test_node_starts_with_config():
    from autorace_slow.node import SlowNode
    rclpy.init(args=['--ros-args', '--params-file', CONFIG])
    try:
        SlowNode().destroy_node()
    finally:
        rclpy.shutdown()
