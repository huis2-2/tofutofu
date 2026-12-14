"""노드가 파라미터 선언까지 죽지 않고 만들어지는지 (dry_run: PWM 출력 안 함)."""
import os

import pytest

rclpy = pytest.importorskip('rclpy')
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'drive.yaml')


def test_node_starts_with_config():
    from autorace_drive.node import DriveNode
    rclpy.init(args=['--ros-args', '--params-file', CONFIG, '-p', 'dry_run:=true', '-p', 'mux_pin:=0'])
    try:
        DriveNode().destroy_node()
    finally:
        rclpy.shutdown()
