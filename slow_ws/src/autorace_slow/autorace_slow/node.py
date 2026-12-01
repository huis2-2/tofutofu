"""서행 구간 (교수님 규칙 2·4·9번) → /mission/slow/command_04.

입력: /lane/target (T_STOP 흰 선 거리, T_DIAMOND 마름모 거리), /lane/zigzag (UInt8),
      /yolo/slow_sign (Bool: 노면 '서행/천천히' 글씨 = slow 클래스), /mission/lane,
      /encoder/distance, /encoder/speed, /course/stage
출력: /mission/slow/command_04 (활성일 때만. lane 조향 그대로, 속도만), /slow/active (Bool)

지그재그 구간의 '직진 헤딩 유지'는 lane_node 가 지그재그 경계를 직선으로 피팅해서 처리한다.
"""

import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Float32MultiArray, Float64, Int8, UInt8

from .core import SLOW, SlowMission

T_STOP = 4
T_DIAMOND = 7


class SlowNode(Node):

    def __init__(self):
        super().__init__('slow_node')
        d = self.declare_parameter
        self.mission = SlowMission(
            ratio=float(d('ratio', 0.45).value), max_speed=float(d('max_speed', 0.45).value),
            min_speed=float(d('min_speed', 0.15).value),
            line_to_marker=float(d('line_to_marker', 0.10).value),
            match_window=float(d('match_window', 0.6).value),
            arm_distance=float(d('arm_distance', 2.5).value),
            until_line_min=float(d('until_line_min', 0.6).value),
            until_line_max=float(d('until_line_max', 3.0).value),
            handoff_max=float(d('handoff_max', 4.0).value))
        self.use_sign = bool(d('use_sign', True).value)
        self.use_zigzag = bool(d('use_zigzag', True).value)
        self.stages = [int(x) for x in d('stages', [1, 2, 3, 4, 7, 8, 9, 10]).value]
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.lane = None
        self.lane_t = 0.0
        self.s = 0.0
        self.v = 0.0
        self.stage = -1
        self.cue = False
        self.diamond = -1.0
        self.line = -1.0
        self.zigzag = 0
        self.active = False
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/slow/command_04', 10)
        self.active_pub = self.create_publisher(Bool, '/slow/active', 10)
        self.create_subscription(AckermannDriveStamped, '/mission/lane', self.on_lane, 10)
        self.create_subscription(Bool, '/yolo/slow_sign', self.on_sign, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(UInt8, '/lane/zigzag', lambda m: setattr(self, 'zigzag', m.data), 10)
        self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_subscription(Float32, '/encoder/speed', lambda m: setattr(self, 'v', m.data), 10)
        self.create_subscription(Int8, '/course/stage', lambda m: setattr(self, 'stage', m.data), 10)
        self.create_timer(1.0 / 30.0, self.tick)

    def on_lane(self, msg):
        self.lane = msg
        self.lane_t = time.monotonic()

    def on_sign(self, msg):
        if self.use_sign:
            self.cue = self.cue or msg.data  # tick 에서 소비

    def on_target(self, msg):
        if len(msg.data) > T_DIAMOND:
            self.line = msg.data[T_STOP]
            self.diamond = msg.data[T_DIAMOND]

    def tick(self):
        now = time.monotonic()
        lane_ok = self.lane is not None and now - self.lane_t < self.lane_timeout
        v_lane = self.lane.drive.speed if lane_ok else 0.0
        cue = self.cue or (self.use_zigzag and self.zigzag > 0)
        allowed = self.stage < 0 or self.stage in self.stages
        v = self.mission.step(self.s, v_lane, self.v, self.diamond, self.line, cue,
                              self.stage, allowed)
        self.cue = False
        active = v is not None and self.mission.state == SLOW
        if active != self.active:
            m = self.mission
            self.get_logger().info(
                f'서행 시작 ({m.reason}, 진입 {m.v_entry:.2f} → {m.target:.2f} m/s, {m.mode})'
                if active else '서행 종료')
            self.active = active
        self.active_pub.publish(Bool(data=active))
        if not active:
            return
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.drive.speed = float(v)
        m.drive.steering_angle = float(self.lane.drive.steering_angle) if lane_ok else 0.0
        self.pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SlowNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
