"""신호등 미션 (교수님 규칙 9·10번) → /mission/signal/command_02.

9번 서행 → 신호등 앞 정지선에서 항상 정지 → 초록 확인 후 출발.
입력: /yolo/signal (Int8 0 빨강 / 1 노랑 / 2 초록), /mission/lane, /lane/target (정지선/횡단보도 거리),
      /encoder/distance, /encoder/speed, /course/stage, /mission/slow/command_04 (서행 속도로 접근)
출력: /mission/signal/command_02 (활성일 때만. lane 조향 그대로, 속도만), /signal/state
"""

import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Float64, Int8, String

from .core import SignalMission, StopAtLine

T_CROSS = 5
T_STOP = 4


class SignalNode(Node):

    def __init__(self):
        super().__init__('signal_node')
        d = self.declare_parameter
        stop = StopAtLine(stop_before=float(d('stop_before', 0.02).value),
                          decel=float(d('decel', 1.5).value),
                          creep_speed=float(d('creep_speed', 0.12).value),
                          creep_dist=float(d('creep_dist', 0.10).value),
                          tolerance=float(d('tolerance', 0.01).value),
                          max_measure=float(d('max_measure', 1.2).value),
                          max_rise=float(d('max_rise', 0.03).value))
        self.stopline_gap = float(d('stopline_gap', 0.07).value)
        self.use_stop_line = bool(d('use_stop_line', True).value)
        self.mission = SignalMission(
            stop, approach_speed=float(d('approach_speed', 0.35).value),
            signal_timeout=float(d('signal_timeout', 1.0).value),
            green_confirm=int(d('green_confirm', 2).value),
            pass_distance=float(d('pass_distance', 1.0).value),
            max_count=int(d('max_count', 1).value),
            blind_stop_sec=float(d('blind_stop_sec', 4.0).value),
            always_stop=bool(d('always_stop', True).value),
            min_stop_sec=float(d('min_stop_sec', 0.5).value),
            trigger_dist=float(d('trigger_dist', 1.0).value),
            min_trigger=float(d('min_trigger', 0.15).value))
        self.stages = [int(x) for x in d('stages', [8, 9, 10]).value]
        self.line_stages = [int(x) for x in d('line_trigger_stages', [8, 9, 10]).value]
        self.stage = -1
        self.slow = None
        self.slow_t = 0.0
        self.cw_raw = -1.0
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.lane = None
        self.lane_t = 0.0
        self.dist = -1.0
        self.s = 0.0
        self.v = 0.0
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/signal/command_02', 10)
        self.state_pub = self.create_publisher(String, '/signal/state', 10)
        self.create_subscription(AckermannDriveStamped, '/mission/lane', self.on_lane, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_subscription(Float32, '/encoder/speed', lambda m: setattr(self, 'v', m.data), 10)
        self.create_subscription(
            Int8, '/yolo/signal', lambda m: self.mission.on_signal(m.data, time.monotonic()), 10)
        self.create_subscription(Int8, '/course/stage', lambda m: setattr(self, 'stage', m.data), 10)
        self.create_subscription(AckermannDriveStamped, '/mission/slow/command_04', self.on_slow, 10)
        self.create_timer(1.0 / 30.0, self.tick)
        # 상태는 바뀔 때 + 주기적으로도 발행 (늦게 구독한 노드도 현재 상태를 알게)
        self.create_timer(0.2, lambda: self.state_pub.publish(String(data=self.mission.state)))
        self.last_state = None
        self.cap = None   # 정지 접근을 시작할 때의 서행 속도 상한 (정지·대기 끝까지 유지)

    def on_lane(self, msg):
        self.lane = msg
        self.lane_t = time.monotonic()

    def on_slow(self, msg):
        self.slow = msg.drive.speed
        self.slow_t = time.monotonic()

    def on_target(self, msg):
        if len(msg.data) > T_CROSS:
            cw = self.cw_raw = msg.data[T_CROSS]
            stop = msg.data[T_STOP]
            # 기준 = 횡단보도 줄무늬 거리 - (정지선→줄무늬 간격). 정지선이 그 근처(±6 cm)에 보이면 정지선.
            # 줄무늬에 묶어 두면 구간 시작선 같은 다른 흰 선을 정지선으로 착각하지 않는다.
            ref = -1.0
            if cw >= 0:
                ref = cw - self.stopline_gap
                if self.use_stop_line and stop >= 0 and abs(stop - ref) < 0.06:
                    ref = stop
            self.dist = ref

    def tick(self):
        now = time.monotonic()
        lane_ok = self.lane is not None and now - self.lane_t < self.lane_timeout
        v_lane = self.lane.drive.speed if lane_ok else 0.0
        slow_ok = self.slow is not None and now - self.slow_t < self.lane_timeout
        if slow_ok:
            v_lane = min(v_lane, self.slow)   # 9번 서행 속도로 정지선까지
        allowed = self.stage < 0 or self.stage in self.stages
        # 코스를 알면: 신호등 횡단보도 줄무늬(정지선)가 trigger_dist 안에 오면 시작 (빨강을 먼저 봐도 기다림
        #   → 9번 서행이 구간 시작선에서 먼저 걸리고, 신호 미션은 그 서행 속도로 정지선까지 감)
        # 코스를 모르면: 예전처럼 빨강/노랑을 보면 시작
        known = self.stage >= 0
        line_trigger = known and self.stage in self.line_stages
        stopping = (self.mission.APPROACH, self.mission.HOLD)
        if self.mission.state in stopping and self.cap is not None:
            v_lane = min(v_lane, self.cap)   # 서행 입력이 끊겨도 정지·대기 끝까지 서행 상한 유지
        before = self.mission.state
        v = self.mission.step(now, self.s, self.v, self.dist, v_lane, allowed, line_trigger,
                              red_trigger=not known)
        if self.mission.state in stopping and before not in stopping:
            self.cap = self.slow if slow_ok else None
        elif self.mission.state not in stopping:
            self.cap = None
        if self.mission.state != self.last_state:
            st = self.mission.stop
            rem = st.remaining(self.s)
            self.get_logger().info(
                f'signal: {self.last_state} → {self.mission.state} (s={self.s:.2f}, v={self.v:.2f}, '
                f'target_s={st.target_s if st.target_s is None else round(st.target_s, 3)}, '
                f'남은 {rem if rem is None else round(rem, 3)} m, 상한 {self.cap}, 구간 {self.stage})')
            self.last_state = self.mission.state
            self.state_pub.publish(String(data=self.mission.state))
        if v is None:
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
        node = SignalNode()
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
