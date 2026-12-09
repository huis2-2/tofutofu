"""LiDAR 스캔 매칭 속도 노드.

입력: /scan (LaserScan, 10 Hz)
출력: /lidar/speed       Float32  전진 m/s (믿을 만할 때만 발행. 스캔 시작 기준 0.1~0.15 s 지연)
      /lidar/odom_debug  Float32MultiArray [speed, yaw_rate, valid, inlier, rmse, fwd_info, compute_ms, encoder_speed]

아직 drive/미션에 연결하지 않음: 엔코더와 나란히 녹화해 비교하는 용도 (tools/compare_speed.py 와 같은 계산).
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray

from .core import LidarOdom, scan_to_points


class LidarOdomNode(Node):
    def __init__(self):
        super().__init__('lidar_odom_node')
        d = self.declare_parameter
        self.mount = dict(
            range_min=float(d('range_min', 0.15).value),
            range_max=float(d('range_max', 8.0).value),
            lidar_x=float(d('lidar_x', 0.26).value),
            lidar_yaw=float(d('lidar_yaw', 3.14159265).value),
            flip=bool(d('lidar_flip', False).value),
        )
        self.odom = LidarOdom(
            min_points=int(d('min_points', 80).value),
            max_dist=float(d('max_dist', 0.25).value),
            trim=float(d('trim', 0.8).value),
            iters=int(d('iters', 25).value),
            max_rmse=float(d('max_rmse', 0.03).value),
            min_inlier=float(d('min_inlier', 0.5).value),
            min_fwd_info=float(d('min_fwd_info', 0.08).value),
            max_speed=float(d('max_speed', 3.0).value),
            max_dt=float(d('max_dt', 0.3).value),
        )
        self.enc_speed = float('nan')
        self.pub_speed = self.create_publisher(Float32, '/lidar/speed', 10)
        self.pub_dbg = self.create_publisher(Float32MultiArray, '/lidar/odom_debug', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Float32, '/encoder/speed', self.on_enc, 10)
        self.get_logger().info('lidar_odom_node: /scan → /lidar/speed')

    def on_enc(self, msg):
        self.enc_speed = msg.data

    def on_scan(self, msg):
        c0 = time.perf_counter()
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pts = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment, **self.mount)
        res = self.odom.step(t, pts)
        if res is None:
            return
        ms = 1e3 * (time.perf_counter() - c0)
        if res['valid']:
            self.pub_speed.publish(Float32(data=float(res['speed'])))
        self.pub_dbg.publish(Float32MultiArray(data=[
            float(res['speed']), float(res['yaw_rate']), 1.0 if res['valid'] else 0.0,
            float(res['inlier']), float(res['rmse']), float(res['fwd_info']), ms, float(self.enc_speed)]))


def main(args=None):
    rclpy.init(args=args)
    node = LidarOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
