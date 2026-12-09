"""노드가 파라미터 선언까지 죽지 않고 만들어지는지 (12-09: cam_near_range 중복 선언으로 시작 4초 만에 죽은 채 주행)."""
import os

import pytest

rclpy = pytest.importorskip('rclpy')
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'objavoid.yaml')


def test_node_starts_with_config():
    pytest.importorskip('autorace_lane')
    from autorace_objavoid.node import ObjAvoidNode
    rclpy.init(args=['--ros-args', '--params-file', CONFIG])
    try:
        ObjAvoidNode().destroy_node()
    finally:
        rclpy.shutdown()
