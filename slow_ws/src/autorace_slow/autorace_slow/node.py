"""서행 구간 (교수님 규칙 2·4·9번) → /mission/slow/command_04.

입력: /lane/target (T_STOP 흰 선 거리, T_DIAMOND 마름모 거리), /lane/zigzag (UInt8),
      /yolo/slow_sign (Bool: 노면 '서행/천천히' 글씨 = slow 클래스), /yolo/slow_down (Bool: slow_down 표지판), /mission/lane,
      /encoder/distance, /encoder/speed, /course/stage,
      /crosswalk/state, /signal/state (String: PASS/DONE 이 되면 그 정지 미션 완료 → 4·9번 서행 끝),
      /mission/cone/command_06 (콘 구간과 겹치면 조향은 콘 경로를 따름)
출력: /mission/slow/command_04 (활성일 때만. 속도만 제한, 조향은 lane 또는 cone),
      /slow/active (Bool), /slow/target_speed (Float32, 비활성 -1), /slow/state (String, 진단: 시작/종료 이유)

지그재그 구간의 '직진 헤딩 유지'는 lane_node 가 지그재그 경계를 직선으로 피팅해서 처리한다.
"""

import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Float32MultiArray, Float64, Int8, String, UInt8

from .core import SLOW, SlowMission

T_STOP = 4
T_DIAMOND = 7


class SlowNode(Node):

    def __init__(self):
        super().__init__('slow_node')
        d = self.declare_parameter
        self.mission = SlowMission(
            ratio=float(d('ratio', 0.45).value), max_speed=float(d('max_speed', 0.45).value),
            speed_offset=float(d('speed_offset', 0.0).value),
            max_entry_ratio=float(d('max_entry_ratio', 0.0).value),
            floor_speed=float(d('floor_speed', 0.0).value),
            min_speed=float(d('min_speed', 0.15).value),
            line_to_marker=float(d('line_to_marker', 0.10).value),
            match_window=float(d('match_window', 0.6).value),
            arm_distance=float(d('arm_distance', 2.5).value),
            until_line_min=float(d('until_line_min', 0.6).value),
            handoff_max=float(d('handoff_max', 4.0).value),
            handoff_stop=float(d('handoff_stop', 0.0).value))
        self.use_sign = bool(d('use_sign', True).value)
        self.use_zigzag = bool(d('use_zigzag', True).value)
        self.zigzag_start = bool(d('zigzag_start', True).value)
        self.zigzag_frames = int(d('zigzag_frames', 3).value)
        self.zig_count = 0
        self.use_slow_down = bool(d('use_slow_down', True).value)
        self.stages = [int(x) for x in d('stages', [1, 2, 3, 4, 7, 8, 9, 10]).value]
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.lane = None
        self.lane_t = 0.0
        self.s = 0.0
        self.v = 0.0
        self.stage = -1
        self.cue = False
        self.free_sign_visible = False
        self.diamond = -1.0
        self.line = -1.0
        self.zigzag = 0
        self.active = False
        self.warn = ''
        self.cone = None
        self.cone_t = 0.0
        # 정지 미션이 PASS/DONE 으로 넘어간 누적 횟수 (서행 시작 때 값과 비교 → 지난 완료 재사용 X)
        self.done = {'crosswalk': 0, 'signal': 0}
        self.mission_state = {}
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/slow/command_04', 10)
        self.active_pub = self.create_publisher(Bool, '/slow/active', 10)
        self.target_pub = self.create_publisher(Float32, '/slow/target_speed', 10)
        self.create_subscription(Bool, '/slow/abort_handoff', self.on_abort, 10)
        self.state_pub = self.create_publisher(String, '/slow/state', 10)
        self.create_subscription(String, '/crosswalk/state', lambda m: self.on_mission('crosswalk', m.data), 10)
        self.create_subscription(String, '/signal/state', lambda m: self.on_mission('signal', m.data), 10)
        self.create_subscription(AckermannDriveStamped, '/mission/cone/command_06', self.on_cone, 10)
        self.create_subscription(AckermannDriveStamped, '/mission/lane', self.on_lane, 10)
        self.create_subscription(Bool, '/yolo/slow_sign', self.on_sign, 10)
        self.create_subscription(Bool, '/yolo/slow_down', self.on_slow_down, 10)
        self.create_subscription(Bool, '/yolo/no_speed_limit', self.on_free_sign, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(UInt8, '/lane/zigzag', lambda m: setattr(self, 'zigzag', m.data), 10)
        self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_subscription(Float32, '/encoder/speed', lambda m: setattr(self, 'v', m.data), 10)
        self.create_subscription(Int8, '/course/stage', lambda m: setattr(self, 'stage', m.data), 10)
        self.create_timer(1.0 / 30.0, self.tick)

    def on_lane(self, msg):
        self.lane = msg
        self.lane_t = time.monotonic()

    def on_abort(self, msg):
        if msg.data:
            self.mission.abort_handoff()

    def on_cone(self, msg):
        self.cone = msg
        self.cone_t = time.monotonic()

    def on_mission(self, name, state):
        if name == 'crosswalk' and state in ('APPROACH', 'HOLD'):
            self.mission.on_crosswalk(self.done)
        prev = self.mission_state.get(name)
        if state in ('PASS', 'DONE') and prev not in ('PASS', 'DONE'):
            self.done[name] += 1
        self.mission_state[name] = state

    def on_free_sign(self, msg):
        if msg.data and not self.free_sign_visible and self.stage in (-1, 1, 2, 3):
            self.mission.on_free_sign()
        self.free_sign_visible = msg.data

    def on_sign(self, msg):
        if self.use_sign:
            self.cue = self.cue or msg.data  # tick 에서 소비

    def on_slow_down(self, msg):
        if self.use_slow_down:
            self.cue = self.cue or msg.data  # slow_down 표지판도 서행 준비 신호 (tick 에서 소비)

    def on_target(self, msg):
        if len(msg.data) > T_DIAMOND:
            self.line = msg.data[T_STOP]
            self.diamond = msg.data[T_DIAMOND]

    def tick(self):
        now = time.monotonic()
        lane_ok = self.lane is not None and now - self.lane_t < self.lane_timeout
        v_lane = self.lane.drive.speed if lane_ok else 0.0
        cone_ok = self.cone is not None and now - self.cone_t < self.lane_timeout
        if cone_ok:
            v_lane = self.cone.drive.speed   # 콘 구간은 차선이 안 보여도 콘 경로 속도 기준
        cue = self.cue or (self.use_zigzag and self.zigzag > 0)
        # 지그재그가 연속 zigzag_frames 틱 보이면 흰 선 없이도 서행 시작 (한두 프레임 오검출 무시)
        self.zig_count = self.zig_count + 1 if self.zigzag > 0 else 0
        zig_start = self.use_zigzag and self.zigzag_start and self.zig_count >= self.zigzag_frames
        allowed = self.stage < 0 or self.stage in self.stages
        v = self.mission.step(self.s, v_lane, self.v, self.diamond, self.line, cue,
                              self.stage, allowed, self.done, zigzag=zig_start)
        self.cue = False
        m = self.mission
        active = v is not None and m.state == SLOW
        if active != self.active:
            if active:
                text = (f'start stage={m.trigger_stage} mode={m.mode} by={m.reason} '
                        f'entry={m.v_entry:.2f} target={m.target:.2f} wait={m.mission or "any"}')
                self.get_logger().info(
                    f'서행 시작 ({m.reason}, 진입 {m.v_entry:.2f} → {m.target:.2f} m/s, {m.mode}, '
                    f'구간 {m.trigger_stage}, 끝 조건 {m.mission or "아무 정지 미션"})')
            else:
                text = f'end reason={m.end_reason} run={m.run(self.s):.2f} stage={self.stage}'
                self.get_logger().info(
                    f'서행 종료 ({m.end_reason}, {m.run(self.s):.2f} m 주행, 구간 {self.stage})')
            self.state_pub.publish(String(data=text))
            self.active = active
            self.warn = ''
        if active and m.warn != self.warn:
            self.warn = m.warn
            self.get_logger().warning(
                f'서행 {m.run(self.s):.2f} m: 정지 미션({m.mission or "any"}) 완료를 못 봄 → '
                + ('제한 속도 유지' if m.warn == 'distance_limit' else '제어된 정지'))
            self.state_pub.publish(String(data=f'warn {m.warn} run={m.run(self.s):.2f} stage={self.stage}'))
        self.active_pub.publish(Bool(data=active))
        self.target_pub.publish(Float32(data=float(m.target) if active else -1.0))
        if not active:
            return
        # 콘 구간과 겹치면 조향은 콘 경로 (서행이 콘 자체 조향을 덮지 않게), 속도는 둘 중 작은 값
        steer = float(self.lane.drive.steering_angle) if lane_ok else 0.0
        if cone_ok:
            steer = float(self.cone.drive.steering_angle)
        cmd = AckermannDriveStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        cmd.drive.speed = float(v)
        cmd.drive.steering_angle = steer
        self.pub.publish(cmd)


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
