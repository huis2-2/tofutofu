"""차선 추종 제어: Pure Pursuit (lookahead ∝ 속도) + 곡률 기반 속도 → /mission/lane.

입력
  /lane/path            nav_msgs/Path
  /lane/target          std_msgs/Float32MultiArray (valid, heading 사용)
  /encoder/speed        std_msgs/Float32 (m/s) → lookahead
  /encoder/distance     std_msgs/Float64
  /yolo/no_speed_limit  std_msgs/Bool → boost_distance 동안 v_boost
                        (sign_boost_stages 구간에서만, 주행당 sign_boost_max 번. 코스 정보 없으면 무시)
  /course/stage         std_msgs/Int8 → boost_stages (3번 자유 속도 구간) 동안 v_boost
  /map/hint             std_msgs/Float32MultiArray (map:=true 일 때만 옴) → 지도 보조
                        (map_hint_timeout 안의 것만. 없으면 예전과 완전히 같음)
출력
  /mission/lane         ackermann_msgs/AckermannDriveStamped (speed m/s, steering_angle rad, + 왼쪽)
  /lane/control_debug   std_msgs/Float32MultiArray (진단, 코너 분석용. 차선이 유효할 때만)
                        [pp 조향, 곡률 바닥값 ff, 요청 want, 한계 적용 delta, 필터 후 steer,
                         적분 lat_i, 포화 비율 sat, 경로 곡률 kappa, 명령 속도 v]  (rad, 1/m, m/s)
"""

import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Float32MultiArray, Float64, Int8

from .control_core import ControlParams, LaneController, SignGate
from .lane_core import T_BIAS, T_HEADING, T_INNER, T_LAT, T_LEFT, T_RIGHT, T_VALID


class ControllerNode(Node):

    def __init__(self):
        super().__init__('controller_node')
        cp = ControlParams()
        for name in cp.__dataclass_fields__:
            setattr(cp, name, float(self.declare_parameter(name, getattr(cp, name)).value))
        self.ctrl = LaneController(cp)
        self.boost_distance = float(self.declare_parameter('boost_distance', 3.0).value)
        self.input_timeout = float(self.declare_parameter('input_timeout', 0.3).value)
        self.boost_stages = [int(x) for x in self.declare_parameter('boost_stages', [3]).value]
        self.free_lr_stages = [int(x) for x in self.declare_parameter('free_lr_stages', [0]).value]
        self.curve_previews = {
            3: float(self.declare_parameter('first_curve_preview', 0.0).value),
            6: float(self.declare_parameter('second_curve_preview', 0.0).value),
        }
        self.early_curve_ff_scale = float(self.declare_parameter('early_curve_ff_scale', 1.0).value)
        # 갈림길 뒤 콘 입구 직전 급우커브 (12-14 bag 182422 79~81 초: 곡률 -0.9~-2.0 인데 차가 커브 안쪽(경로 시작 +0.11~0.2)이라
        # ff 가 꺼지고 PP 가 왼쪽 +0.1 → 2 초 직진해 벽 쪽으로, 콘 입구 놓침). 7 구간 시작 cone_curve_after m 뒤부터만
        self.cone_curve_preview = float(self.declare_parameter('cone_curve_preview', 0.0).value)
        self.cone_curve_after = float(self.declare_parameter('cone_curve_after', 2.0).value)
        self.cone_curve_ff_scale = float(self.declare_parameter('cone_curve_ff_scale', 1.0).value)
        self.cone_curve_sharp_k = float(self.declare_parameter('cone_curve_sharp_k', 0.0).value)
        self.cone_curve_inside = float(self.declare_parameter('cone_curve_inside', 0.0).value)
        self.pre_parking_cruise_offset = float(self.declare_parameter('pre_parking_cruise_offset', 0.0).value)
        # head_floor_gain 을 쓰는 코스 구간 (12-08: 3번 자유 속도 끝 우커브). 빈 목록이 안 되게 [-9] = 어디서도 안 씀
        self.head_floor_stages = [int(x) for x in self.declare_parameter('head_floor_stages', [-9]).value]
        # 구간별 속도 상한 (12-08): stage_cap_stages 구간에서는 stage_cap_speed 이하로. 0 = 끔
        self.stage_cap_stages = [int(x) for x in self.declare_parameter('stage_cap_stages', [-9]).value]
        self.stage_cap_speed = float(self.declare_parameter('stage_cap_speed', 0.0).value)
        # 구간마다 다른 상한 (stage_cap_stages 와 같은 순서). 비었거나 길이가 다르면 stage_cap_speed 하나로
        caps = [float(x) for x in self.declare_parameter('stage_cap_speeds', [0.0]).value]
        self.stage_caps = (dict(zip(self.stage_cap_stages, caps)) if len(caps) == len(self.stage_cap_stages)
                           else {st: self.stage_cap_speed for st in self.stage_cap_stages})
        # lost_creep_dist(직진 재탐색)를 쓰는 구간 (12-08: 7번 갈림길 코너 뒤 정지). [-9] = 어디서도 안 씀
        self.lost_creep_stages = [int(x) for x in self.declare_parameter('lost_creep_stages', [-9]).value]
        self.stage = -1
        self.stage_start_distance = 0.0
        self.fork_side = 0
        self.fork_passed = False
        self.trusted = None
        self.map_hint_timeout = float(self.declare_parameter('map_hint_timeout', 0.5).value)
        self.map_hint = None
        self.map_hint_t = -1e9
        self.map_mode = None
        self.search_mode = 0
        d = self.declare_parameter
        self.sign_gate = SignGate(
            stages=[int(x) for x in d('sign_boost_stages', [2, 3]).value],
            max_uses=int(d('sign_boost_max', 1).value),
            require_course=bool(d('sign_boost_need_course', True).value))

        self.path = None
        self.speed = 0.0
        self.distance = 0.0
        self.boost_until = -1.0
        self.last_t = None
        self.last_input = 0.0

        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/lane', 10)
        self.debug_pub = self.create_publisher(Float32MultiArray, '/lane/control_debug', 10)
        self.create_subscription(Path, '/lane/path', self.on_path, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(Float32, '/encoder/speed', self.on_speed, 10)
        self.create_subscription(Float64, '/encoder/distance', self.on_distance, 10)
        self.create_subscription(Bool, '/yolo/no_speed_limit', self.on_boost, 10)
        self.create_subscription(Int8, '/course/stage', self.on_stage, 10)
        self.create_subscription(Int8, '/fork/side', self.on_fork_side, 10)
        self.create_subscription(Bool, '/cone/fork_passed', lambda m: setattr(self, 'fork_passed', m.data), 10)
        self.create_subscription(Float32MultiArray, '/map/hint', self.on_map_hint, 10)
        self.create_timer(0.05, self.watchdog)

    def on_speed(self, msg):
        self.speed = msg.data

    def on_fork_side(self, msg):
        self.fork_side = msg.data

    def on_stage(self, msg):
        if msg.data != self.stage:
            self.stage = msg.data
            self.stage_start_distance = self.distance

    def on_distance(self, msg):
        self.distance = msg.data

    def on_boost(self, msg):
        if not msg.data:
            return
        first = self.sign_gate.last_s is None or self.distance - self.sign_gate.last_s >= self.sign_gate.merge_distance
        if self.sign_gate.accept(self.stage, self.distance):
            if first:
                self.get_logger().info(f'no_speed_limit 표지 → {self.boost_distance:.1f} m 가속 (구간 {self.stage})')
            self.boost_until = self.distance + self.boost_distance
        elif first:
            self.get_logger().info(f'no_speed_limit 표지 무시 (구간 {self.stage}, 사용 {self.sign_gate.uses}회)',
                                   throttle_duration_sec=2.0)

    def on_map_hint(self, msg):
        h = msg.data
        if len(h) < 5 or h[0] < 0.5:      # 지도 신뢰 낮음 → 보조 안 함
            self.map_hint = None
        else:
            self.map_hint = {'speed_cap': float(h[1]), 'lost_steer': float(h[2]),
                             'lost_speed': float(h[3]), 'lost_dist': float(h[4])}
        self.map_hint_t = time.monotonic()

    def current_hint(self, now):
        return self.map_hint if now - self.map_hint_t < self.map_hint_timeout else None

    def on_path(self, msg):
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])

    def on_target(self, msg):
        now = time.monotonic()
        self.last_input = now
        valid = len(msg.data) > T_VALID and msg.data[T_VALID] > 0.5
        heading = msg.data[T_HEADING] if valid else 0.0
        lat = msg.data[T_LAT] if valid else None
        single = valid and len(msg.data) > T_RIGHT and (msg.data[T_LEFT] > 0.5) != (msg.data[T_RIGHT] > 0.5)
        only_line = (1 if msg.data[T_LEFT] > 0.5 else -1) if single else 0
        bias = int(round(msg.data[T_BIAS])) if valid and len(msg.data) > T_BIAS else 0
        inner = valid and len(msg.data) > T_INNER and msg.data[T_INNER] > 0.5
        self.publish(now, valid, heading, lat, single, only_line, bias, inner)

    def watchdog(self):
        now = time.monotonic()
        if now - self.last_input > self.input_timeout:
            self.publish(now, False, 0.0)  # 마스크가 끊기면 정지 쪽으로

    def publish(self, now, valid, heading, lat=None, single=False, only_line=0, bias=0, inner=False):
        dt = 0.033 if self.last_t is None else min(0.2, max(1e-3, now - self.last_t))
        self.last_t = now
        boost = self.distance < self.boost_until or self.stage in self.boost_stages
        hint = self.current_hint(now)
        preview = self.curve_previews.get(self.stage, 0.0)
        if self.stage == 6 and self.distance - self.stage_start_distance > 2.5:
            preview = 0.0
        ff_scale = self.early_curve_ff_scale
        overrides = None
        if (self.stage == 7 and self.cone_curve_preview > 0
                and self.distance - self.stage_start_distance >= self.cone_curve_after):
            preview, ff_scale, overrides = self.cone_curve_preview, self.cone_curve_ff_scale, {}
            if self.cone_curve_sharp_k > 0:
                overrides['curv_ff_sharp_k'] = self.cone_curve_sharp_k
            if self.cone_curve_inside > 0:
                overrides['curv_ff_inside_single'] = self.cone_curve_inside
        curve_preview = preview if preview > 0 else None
        v, steer, info = self.ctrl.step(now, dt, valid, self.path if valid else None,
                                        heading, self.speed, boost, lat, hint, self.distance, single,
                                        only_line=only_line, bias=bias, inner=inner,
                                        free_lr=self.stage in self.free_lr_stages,
                                        curve_preview=curve_preview,
                                        first_curve=self.stage == 3 and curve_preview is not None,
                                        curve_ff_scale=ff_scale if curve_preview is not None else 1.0,
                                        overrides=overrides,
                                        head_floor=self.stage in self.head_floor_stages,
                                        creep=self.stage in self.lost_creep_stages,
                                        fork_a=self.stage == 7 and self.fork_side == 1,
                                        fork_b=self.stage == 7 and self.fork_side == -1,
                                        fork_exit=self.stage == 7 and self.fork_passed and self.fork_side != 0)
        if (6 <= self.stage < 11 and valid and v > 0.0 and abs(steer) < 0.10
                and info.get('trusted', True) and self.pre_parking_cruise_offset > 0):
            v += self.pre_parking_cruise_offset
            if hint is not None:
                v = min(v, hint['speed_cap'])
        cap = self.stage_caps.get(self.stage, 0.0)
        if cap > 0 and v > cap:
            v = cap
        if self.stage == 7 and self.fork_side and not valid:
            v, steer = 0.0, 0.0
        search = info.get('lost_search', 0)
        if search != self.search_mode:
            if search:
                self.get_logger().warn(f'커브에서 차선 놓침 → {"왼쪽" if search > 0 else "오른쪽"}으로 꺾어 다시 찾는 중 '
                                       f'(최대 {self.ctrl.p.lost_search_dist:.1f} m)')
            elif self.search_mode and not valid:
                self.get_logger().warn('차선 다시 찾기 실패 → 정지')
            self.search_mode = search
        mode = 'lost' if info.get('map_lost_follow') else ('on' if hint is not None else None)
        if mode != self.map_mode:
            self.get_logger().info({'lost': '지도 보조: 차선 놓침 → 지도 곡률로 이어 감',
                                    'on': '지도 보조 사용 중', None: '지도 보조 없음'}[mode])
            self.map_mode = mode
        trusted = info.get('trusted')
        if trusted is not None and trusted != self.trusted:
            if trusted:
                self.get_logger().info('차선 안정 → 속도 제한 해제')
            else:
                self.get_logger().info(f'차선 {self.ctrl.distrust} → {self.ctrl.p.trust_speed:.2f} m/s 이하로 '
                                       f'(연속 {int(self.ctrl.p.trust_frames)} 프레임 안정될 때까지)')
            self.trusted = trusted
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.drive.speed = float(v)
        m.drive.steering_angle = float(steer)
        self.pub.publish(m)
        if 'pp' in info:
            self.debug_pub.publish(Float32MultiArray(data=[float(x) for x in (
                info['pp'], info['ff'], info['want'], info['delta'], steer, info['lat_i'], info['sat'],
                info['kappa'], v)]))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ControllerNode()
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
