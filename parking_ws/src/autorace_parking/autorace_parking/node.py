"""T자 주차 미션 (교수님 규칙 11번, 윗줄 가운데 칸) → /mission/parking/command_03.

시작: 코스가 11번(신호등 통과)이 되면 자동 (P 표지판은 있으면 보조).
입력: /course/stage, /yolo/parking_sign (Bool), /lane/target (T_PARK 주차선 거리), /mission/lane,
      /encoder/distance
출력: /mission/parking/command_03 (ARMED 부터 계속 발행, PARKED 이후 속도 0 유지), /parking/state,
      /lane/offset (회전 전 차로 왼쪽으로 pre_shift 만큼 붙기)
"""

import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Float32MultiArray, Float64, Int8, String

from .core import Parking

T_VALID, T_LAT, T_STOP, T_PARK = 0, 1, 4, 6


class ParkingNode(Node):

    def __init__(self):
        super().__init__('parking_node')
        d = self.declare_parameter
        self.core = Parking(
            wheelbase=float(d('wheelbase', 0.26).value),
            slot_width=float(d('slot_width', 0.52).value),
            slot_index=float(d('slot_index', 1.5).value),
            turn_radius=float(d('turn_radius', 0.613).value),
            turn_offset=float(d('turn_offset', 0.0).value),
            turn_scale=float(d('turn_scale', 1.0).value),
            enter_distance=float(d('enter_distance', -1.0).value),
            approach_speed=float(d('approach_speed', 0.3).value),
            maneuver_speed=float(d('maneuver_speed', 0.25).value),
            max_steer=float(d('max_steer', 0.401).value),
            side=int(d('side', -1).value),
            arm_timeout_dist=float(d('arm_timeout_dist', 6.0).value),
            pre_shift=float(d('pre_shift', 0.12).value),
            lane_to_slot=float(d('lane_to_slot', 0.27).value),
            slot_depth=float(d('slot_depth', 0.58).value),
            car_front=float(d('car_front', 0.33).value),
            car_rear=float(d('car_rear', 0.08).value),
            ref_to_slot=float(d('ref_to_slot', 0.0).value),
            slot_lateral=float(d('slot_lateral', 0.0).value),
            line_min_after_arm=float(d('line_min_after_arm', 0.0).value),
            line_replace=bool(d('line_replace', True).value))
        # 가로선은 신호등 구간(정지 후 출발)에서 이미 지나갈 수 있어 ARMED 전부터 본다
        self.line_stages = [int(x) for x in d('line_stages', [11]).value]
        self.arm_stages = [int(x) for x in d('arm_stages', [11]).value]
        self.sign_stages = [int(x) for x in d('sign_stages', [10, 11]).value]
        self.stage = -1
        g = self.core.geo
        msg = (f'주차 기하: 회전 후 축 깊이 {g["turn_depth"]:.3f}, 직진 {self.core.enter_distance:.3f}, '
               f'앞 여유 {100 * g["front_margin"]:.1f} cm, 뒤 여유 {100 * g["rear_margin"]:.1f} cm')
        if g['ok']:
            self.get_logger().info(msg)
        else:
            self.get_logger().warning(msg + ' → 칸에 다 안 들어감! car_front/car_rear/pre_shift 확인')
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.lane = None
        self.lane_t = 0.0
        self.s = 0.0
        self.park_dist = -1.0
        self.stop_dist = -1.0
        self.lat = None
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/parking/command_03', 10)
        self.state_pub = self.create_publisher(String, '/parking/state', 10)
        self.offset_pub = self.create_publisher(Float32, '/lane/offset', 10)
        self.create_subscription(Int8, '/course/stage', self.on_stage, 10)
        self.create_subscription(AckermannDriveStamped, '/mission/lane', self.on_lane, 10)
        self.create_subscription(Bool, '/yolo/parking_sign', self.on_sign, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_timer(1.0 / 50.0, self.tick)
        self.last_state = None

    def on_lane(self, msg):
        self.lane = msg
        self.lane_t = time.monotonic()

    def on_stage(self, msg):
        self.stage = msg.data
        if self.stage in self.arm_stages:
            self.core.arm(self.s)

    def on_sign(self, msg):
        if msg.data and (self.stage < 0 or self.stage in self.sign_stages):
            self.core.arm(self.s)

    def on_target(self, msg):
        if len(msg.data) > T_PARK:
            self.park_dist = msg.data[T_PARK]
            self.stop_dist = msg.data[T_STOP]
            if self.stage in self.line_stages:
                self.core.observe_stop(self.s, float(self.stop_dist))
            self.lat = float(msg.data[T_LAT]) if msg.data[T_VALID] > 0.5 else None

    def tick(self):
        now = time.monotonic()
        lane_ok = self.lane is not None and now - self.lane_t < self.lane_timeout
        out = self.core.step(self.s, self.park_dist,
                             self.lane.drive.steering_angle if lane_ok else 0.0,
                             self.lane.drive.speed if lane_ok else 0.0)
        if self.core.state != self.last_state:
            c = self.core
            extra = ''
            if c.state == c.TURN:
                # /lane/offset 을 반영한 경로 기준 횡오차 → 0 에 가까우면 사전 이동(pre_shift)이 끝난 것
                lat = 'None' if self.lat is None else f'{self.lat:+.3f}'
                ref = (f'가로선 {c.line_s:.2f} + {c.ref_to_slot:.2f}' if c.ref_to_slot > 0 and c.line_s is not None
                       else f'주차선 grid_s {c.grid_s:.2f}')
                extra = (f' s={self.s:.2f} 칸 중심 {c.slot_center_s():.2f} ({ref}) turn_s={c.turn_s():.2f}, '
                         f'사전 이동 잔여 횡오차 {lat} m, {c.line_report()}')
            elif c.state in (c.ENTER, c.PARKED):
                extra = f' s={self.s:.2f} (직전 단계 시작부터 {self.s - c.mark_s:.2f} m)'
            elif c.state == c.APPROACH:
                extra = f' 칸 중심 {c.slot_center_s():.2f} (가로선 {c.line_s}, grid_s {c.grid_s}), {c.line_report()}'
            self.get_logger().info(f'parking: {self.last_state} → {self.core.state}{extra}')
            self.last_state = self.core.state
            self.state_pub.publish(String(data=self.core.state))
        if self.core.shifting() and self.core.pre_shift:
            self.offset_pub.publish(Float32(data=float(self.core.pre_shift)))
        if out is None:
            return
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.drive.speed = float(out[0])
        m.drive.steering_angle = float(out[1])
        self.pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ParkingNode()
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
