"""횡단보도 정지 (교수님 규칙 5번: 정지선 5 cm 이내 완전 정지 → 3초 후 출발) → /mission/crosswalk/command_01.

입력: /mission/lane, /lane/target (T_CROSS 횡단보도 / T_STOP 정지선 거리), /encoder/distance, /encoder/speed,
      /yolo/signal (신호등이 보이면 그 횡단보도는 signal 미션 담당이라 무시),
      /mission/slow/command_04 (4번 서행 중이면 그 속도로 다가감), /course/stage (stages 에서만 시작)
출력: /mission/crosswalk/command_01  (활성일 때만 발행. lane 조향 그대로, 속도만 바꿈)
      /crosswalk/state (std_msgs/String)
"""

import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Float64, Int8, String

from .core import CrosswalkMission, StopAtLine

T_CROSS = 5
T_STOP = 4


class CrosswalkNode(Node):

    def __init__(self):
        super().__init__('crosswalk_node')
        d = self.declare_parameter
        stop = StopAtLine(stop_before=float(d('stop_before', 0.02).value),
                          decel=float(d('decel', 1.5).value),
                          creep_speed=float(d('creep_speed', 0.12).value),
                          creep_dist=float(d('creep_dist', 0.10).value),
                          tolerance=float(d('tolerance', 0.01).value),
                          min_measure=float(d('min_measure', 0.03).value),
                          max_measure=float(d('max_measure', 1.2).value),
                          max_rise=float(d('max_rise', 0.03).value))
        self.stopline_gap = float(d('stopline_gap', 0.07).value)
        self.use_stop_line = bool(d('use_stop_line', True).value)
        self.mission = CrosswalkMission(
            stop, trigger_dist=float(d('trigger_dist', 1.0).value),
            hold_sec=float(d('hold_sec', 3.3).value),
            pass_distance=float(d('pass_distance', 0.8).value),
            max_count=int(d('max_count', 1).value),
            signal_ignore_sec=float(d('signal_ignore_sec', 4.0).value),
            min_trigger=float(d('min_trigger', 0.15).value),
            arrival_distance=float(d('arrival_distance', 0.05).value),
            arrival_frames=int(d('arrival_frames', 3).value),
            approach_entry_ratio=float(d('approach_entry_ratio', 0.9).value),
            target_lock_distance=float(d('target_lock_distance', 0.0).value),
            approach_exponent=float(d('approach_exponent', 0.5).value))
        self.stages = [int(x) for x in d('stages', [1, 2, 3, 4, 5]).value]
        self.stage = -1
        self.slow = None
        self.slow_t = 0.0
        self.slow_target = None
        self.target_t = -float('inf')
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.lane = None
        self.lane_t = 0.0
        self.dist = -1.0
        self.cw_raw = -1.0
        self.target_received = -float('inf')
        self.target_pending = False
        self.s = 0.0
        self.v = float('inf')
        self.speed_t = -float('inf')
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/crosswalk/command_01', 10)
        self.state_pub = self.create_publisher(String, '/crosswalk/state', 10)
        self.create_subscription(AckermannDriveStamped, '/mission/lane', self.on_lane, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_subscription(Float32, '/encoder/speed', self.on_speed, 10)
        self.create_subscription(Int8, '/yolo/signal', lambda m: self.mission.on_signal(time.monotonic()), 10)
        self.create_subscription(Int8, '/course/stage', lambda m: setattr(self, 'stage', m.data), 10)
        self.create_subscription(AckermannDriveStamped, '/mission/slow/command_04', self.on_slow, 10)
        self.create_subscription(Float32, '/slow/target_speed', self.on_slow_target, 10)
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

    def on_slow_target(self, msg):
        self.slow_target = msg.data if msg.data >= 0 else None
        self.target_t = time.monotonic()

    def on_speed(self, msg):
        self.v = msg.data
        self.speed_t = time.monotonic()

    def on_target(self, msg):
        self.target_received = time.monotonic()
        self.target_pending = True
        self.dist = self.cw_raw = -1.0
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
            v_lane = min(v_lane, self.slow)   # 서행 구간에서 정지선까지 서행 유지
        allowed = self.stage < 0 or self.stage in self.stages
        # 시작은 횡단보도 줄무늬가 보일 때만 (다른 흰 선에서 서지 않게). 시작 후에는 정지선 거리로
        target_fresh = now - self.target_received < self.lane_timeout
        dist = self.dist if target_fresh else -1.0
        observation_new = target_fresh and self.target_pending
        self.target_pending = False
        if self.mission.state == self.mission.WAIT and not (0 <= self.cw_raw <= self.mission.trigger_dist + 0.1):
            dist = -1.0
        stopping = (self.mission.APPROACH, self.mission.HOLD)
        if self.slow_target is not None and now - self.target_t < self.lane_timeout:
            self.cap = self.slow_target
        if self.cap is not None:
            v_lane = min(v_lane, self.cap)   # 서행 입력이 끊겨도 정지·대기 끝까지 서행 상한 유지
        # 코스상 횡단보도 구간이면 멀리 보이는 신호등(10번) 때문에 시작을 막지 않음
        measured = self.v if now - self.speed_t < self.lane_timeout else float('inf')
        v = self.mission.step(now, self.s, measured, dist, v_lane, allowed,
                              ignore_signal=self.stage >= 0, observation_new=observation_new)
        if self.mission.state not in stopping:
            self.cap = None
        if self.mission.state != self.last_state:
            st = self.mission.stop
            rem = st.remaining(self.s)
            self.get_logger().info(
                f'crosswalk: {self.last_state} → {self.mission.state} (s={self.s:.2f}, v={self.v:.2f}, '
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
        node = CrosswalkNode()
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
