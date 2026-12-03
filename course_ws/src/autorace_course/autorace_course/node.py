"""코스 구간 추적 → /course/stage (Int8, 1~12, 10 Hz).

입력: /slow/active (Bool), /crosswalk/state, /signal/state, /parking/state (String),
      /objavoid/active, /cone/active (Bool), /yolo/LR_sign (Int8), /encoder/distance
      /course/set_stage (Int8) : 수동으로 구간 지정 (구간 하나만 시험할 때)
출력: /course/stage (Int8), /course/name (String, 바뀔 때)
"""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, Int8, String

from .core import NAMES, Course


class CourseNode(Node):

    def __init__(self):
        super().__init__('course_node')
        d = self.declare_parameter
        start = int(d('start_stage', 1).value)
        self.course = Course(start)
        self.s = 0.0
        self.prev = {}
        self.pub = self.create_publisher(Int8, '/course/stage', 10)
        self.name_pub = self.create_publisher(String, '/course/name', 10)
        self.create_subscription(Float64, '/encoder/distance', self.on_distance, 10)
        self.create_subscription(Int8, '/course/set_stage', self.on_set, 10)
        self.create_subscription(Bool, '/slow/active', lambda m: self.edge('slow', m.data), 10)
        self.create_subscription(Bool, '/objavoid/active', lambda m: self.edge('objavoid', m.data), 10)
        self.create_subscription(Bool, '/cone/active', lambda m: self.edge('cone', m.data), 10)
        self.create_subscription(Int8, '/yolo/LR_sign', lambda m: self.fire('fork_sign'), 10)
        self.create_subscription(Bool, '/yolo/no_speed_limit', self.on_free_sign, 10)
        self.create_subscription(String, '/crosswalk/state', lambda m: self.state('crosswalk', m.data), 10)
        self.create_subscription(String, '/signal/state', lambda m: self.state('signal', m.data), 10)
        self.create_subscription(String, '/parking/state', self.on_parking, 10)
        self.create_timer(0.1, self.tick)
        self.announce()

    def announce(self):
        c = self.course
        name = NAMES.get(c.stage, str(c.stage))
        self.get_logger().info(f'구간 → {name} (원인 {c.reason}, s={self.s:.2f} m)')
        self.name_pub.publish(String(data=name))

    def fire(self, event):
        if self.course.event(event, self.s):
            self.announce()

    def edge(self, key, value):
        if value and not self.prev.get(key, False):
            self.fire(f'{key}_on')
        if not value and self.prev.get(key, False):
            self.fire(f'{key}_off')
        self.prev[key] = value

    def state(self, key, value):
        if value in ('APPROACH', 'HOLD'):
            self.fire(f'{key}_on')
        elif value in ('PASS', 'DONE'):
            self.fire(f'{key}_done')

    def on_parking(self, msg):
        if msg.data == 'PARKED':
            self.fire('parked')

    def on_free_sign(self, msg):
        if msg.data:
            self.fire('free_sign')

    def on_set(self, msg):
        if self.course.set(int(msg.data), self.s, 'manual'):
            self.announce()

    def on_distance(self, msg):
        self.s = msg.data
        if self.course.update_distance(self.s):
            self.announce()

    def tick(self):
        self.pub.publish(Int8(data=int(self.course.stage)))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CourseNode()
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
