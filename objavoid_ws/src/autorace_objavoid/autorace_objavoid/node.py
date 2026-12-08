"""고정장애물 회피 → /mission/objavoid/command_05 + /lane/change.

카메라(YOLO fixed_obstacle 박스 → 바닥 좌표)가 주, LiDAR 는 거리 보정·옆 사각·안전 정지 보조 (core.py 참고).
입력: /yolo/detections (Float32MultiArray), /scan (LaserScan, 없어도 동작), /yolo/fixed_obstacle (Bool),
      /lane/path (차로 판단 띠를 차선 따라 휘게),
      /lane/target (횡오차, 좌/우 경계 추적 여부·점선 비율), /mission/lane, /encoder/distance,
      /drive/cmd (실제 조향 → 물체 지도 자기 위치), /yolo/LR_sign (갈림길 방향), /course/stage,
      /cone/active (라바콘 미션이 시작되면 양보)
출력: /mission/objavoid/command_05 (활성일 때. 변경 원호 또는 차선 조향 + 감속), /lane/change (Int8), /objavoid/active,
      center_stages 에서는 3차선 가장자리 차로면 가운데로 옮김 (/lane/change, core.py 참고)
      /objavoid/state (String, 진단: 판단 이유·경계 상태·후보 탈락 이유, 바뀔 때)
카메라 설정은 lane.yaml 의 /** 블록을 같이 읽는다 (launch 에서 lane.yaml + objavoid.yaml).
"""

import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32MultiArray, Float64, Int8, String

from .core import ObjAvoid, ObstacleMap, boxes_to_footprints, scan_to_points

try:
    from autorace_yolo.classes import SIGN_NAMES
    OBSTACLE_IDX = SIGN_NAMES.index('fixed_obstacle')
except ImportError:  # yolo_ws 를 source 안 했을 때
    OBSTACLE_IDX = 8

T_VALID, T_LAT, T_HEADING = 0, 1, 2
T_LEFT, T_RIGHT, T_LEFT_DASHED, T_RIGHT_DASHED = 8, 9, 10, 11


def _fmt_lanes(lane_obs):
    """{차로: 거리} → '1:0.68 2:- 3:1.20' (- = 그 차로에 장애물 없음)."""
    if not lane_obs:
        return '-'
    return ' '.join(f'{k}:{"-" if g is None else f"{g:.2f}"}' for k, g in sorted(lane_obs.items(), key=lambda kv: str(kv[0])))


class ObjAvoidNode(Node):

    def __init__(self):
        super().__init__('objavoid_node')
        d = self.declare_parameter
        self.lidar = dict(range_min=float(d('range_min', 0.05).value),
                          range_max=float(d('range_max', 3.0).value),
                          lidar_x=float(d('lidar_x', 0.26).value),
                          lidar_yaw=float(d('lidar_yaw', 3.14159265).value),
                          flip=bool(d('lidar_flip', False).value))
        wheelbase = float(d('wheelbase', 0.26).value)
        self.core = ObjAvoid(
            lane_width=float(d('lane_width', 0.50).value), front=float(d('front', 0.26).value),
            check_dist=float(d('check_dist', 1.3).value),
            corridor_half=float(d('corridor_half', 0.17).value),
            min_points=int(d('min_points', 4).value),
            change_cooldown=float(d('change_cooldown', 0.6).value),
            exit_distance=float(d('exit_distance', 0.8).value),
            avoid_speed=float(d('avoid_speed', 0.5).value),
            require_dashed=bool(d('require_dashed', True).value),
            prefer=int(d('prefer', 1).value),
            active_timeout_dist=float(d('active_timeout_dist', 2.5).value),
            require_yolo=bool(d('require_yolo', True).value),
            fork_distance=float(d('fork_distance', 3.0).value),
            stop_gap=float(d('stop_gap', 0.25).value),
            side_near=float(d('side_near', 0.35).value),
            boundary_hold=float(d('boundary_hold', 0.8).value),
            settle_lat=float(d('settle_lat', 0.08).value),
            settle_frames=int(d('settle_frames', 5).value),
            turn_radius=float(d('turn_radius', 0.80).value),
            car_front=float(d('car_front', 0.33).value),
            car_rear=float(d('car_rear', 0.08).value),
            two_lane=bool(d('two_lane', True).value),
            never_stop=bool(d('never_stop', True).value),
            lane_frame=bool(d('lane_frame', True).value),
            no_path_creep_gap=float(d('no_path_creep_gap', 1.0).value),
            center_confirm=float(d('center_confirm', 0.3).value),
            center_max_bend=float(d('center_max_bend', 0.12).value),
            imminent_dist=float(d('imminent_dist', 0.35).value),
            lane_clear=float(d('lane_clear', 0.5).value),
            edge_margin=float(d('edge_margin', 0.15).value),
            lat_x_ref=float(d('lat_x_ref', 0.55).value),
            two_lane_gap=float(d('two_lane_gap', 1.0).value),
            fork_max_heading=float(d('fork_max_heading', 0.5).value),
            change_max_heading=float(d('change_max_heading', 0.8).value),
            wheelbase=wheelbase,
            lidar_fallback=bool(d('lidar_fallback', True).value),
            obstacle_map=ObstacleMap(wheelbase, assoc_dist=float(d('assoc_dist', 0.2).value),
                                     min_hits=int(d('min_hits', 2).value),
                                     box_depth=float(d('box_depth', 0.40).value)))
        self.stages = [int(x) for x in d('stages', [6, 7]).value]
        self.watch_speed = float(d('watch_speed', 0.4).value)   # 회피 전 내 구간 주행 상한 (장애물 찾는 중)
        self.fork_stages = [int(x) for x in d('fork_stages', [5, 6, 7]).value]
        # 이 구간에서는 LiDAR 를 안 씀 (카메라 박스만): 갈림길 섬·표지판 기둥을 장애물로 봐서 섰음
        # (12-08 3-B: bag 130929 58~90 초 no_path, 134415 50~67 초 lidar_safety)
        self.lidar_ignore_stages = [int(x) for x in d('lidar_ignore_stages', [7]).value]
        self.known_stages = [int(x) for x in d('course_known_stages', [6]).value]
        self.center_stages = [int(x) for x in d('center_stages', [6]).value]   # 가운데 차로 기본 구간 ([] = 끔)
        self.dashed_threshold = float(d('dashed_threshold', 0.3).value)
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.box_width = float(d('box_width', 0.30).value)   # 화면 끝에 잘린 박스를 이 폭까지 늘림 (0 = 끔)
        self.cam_conf = float(d('cam_min_conf', 0.3).value)
        self.cam_max_range = float(d('cam_max_range', 2.0).value)
        self.cam_timeout = float(d('cam_timeout', 0.3).value)
        self.obstacle_idx = int(d('obstacle_class', OBSTACLE_IDX).value)
        rate = float(d('rate', 30.0).value)

        # 카메라 → 지면 (lane_ws). lane.yaml 의 /** 블록과 같은 이름
        self.ground = None
        if bool(d('use_camera', True).value):
            try:
                from autorace_lane.ground import GroundModel
                self.ground = GroundModel(
                    int(d('image_width', 640).value), int(d('image_height', 480).value),
                    d('calib_file', '').value, float(d('cam_x', 0.33).value), 0.0,
                    float(d('cam_h', 0.115).value), float(d('pitch_deg', 40.0).value),
                    float(d('hfov_deg', 100.0).value))
            except ImportError:
                self.get_logger().error('autorace_lane 없음 (lane_ws source) → 카메라 장애물 사용 안 함, LiDAR 로만')

        self.stage = -1
        self.lane = None
        self.lane_t = 0.0
        self.s = 0.0
        self.steer = 0.0
        self.left_dashed = self.right_dashed = False
        self.left_tracked = self.right_tracked = False
        self.lat = None
        self.heading = None
        self.awaiting_lane = False
        self.cam_obs = np.zeros((0, 3))
        self.cam_t = -1e9
        self.pts = np.zeros((0, 2))
        self.pts_t = -1e9
        self.cone_active = False
        self.path = None
        self.path_t = -1e9
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/objavoid/command_05', 10)
        self.change_pub = self.create_publisher(Int8, '/lane/change', 10)
        self.active_pub = self.create_publisher(Bool, '/objavoid/active', 10)
        self.state_pub = self.create_publisher(String, '/objavoid/state', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Float32MultiArray, '/yolo/detections', self.on_dets, 10)
        self.create_subscription(AckermannDriveStamped, '/mission/lane', self.on_lane, 10)
        self.create_subscription(Bool, '/yolo/fixed_obstacle', self.on_yolo, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_subscription(Path, '/lane/path', self.on_path, 10)
        self.create_subscription(Float32MultiArray, '/lane/reacquired', self.on_reacquired, 10)
        # 거리: 엔코더가 주행마다 다르게 셈 (12-07 bag: 실제의 4.6~5.6 배, 12-04 는 1.6~3.6 배)
        # → 장애물 노드만 명령 속도 × 시간으로 거리를 셈. false 면 예전처럼 /encoder/distance
        self.odom_from_cmd = bool(self.declare_parameter('odom_from_cmd', True).value)
        self.cmd_scale = float(self.declare_parameter('cmd_scale', 0.9).value)   # 실제 속도 / 명령 속도 (작을수록 안전)
        self.cmd_tau = float(self.declare_parameter('cmd_tau', 0.3).value)       # 가감속 지연 (s)
        self.cmd_v = 0.0
        self.cmd_t = -1e9
        self.v_est = 0.0
        self.odo_t = None
        if not self.odom_from_cmd:
            self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_subscription(AckermannDriveStamped, '/drive/cmd', self.on_cmd, 10)
        # self.create_subscription(Int8, '/yolo/LR_sign', self.on_fork, 10)
        self.create_subscription(Int8, '/course/stage', lambda m: setattr(self, 'stage', m.data), 10)
        self.create_subscription(Bool, '/cone/active', lambda m: setattr(self, 'cone_active', m.data), 10)
        self.create_timer(1.0 / rate, self.tick)
        self.was_active = False
        self.last_diag = ''

    def on_cmd(self, msg):
        self.steer = msg.drive.steering_angle
        self.cmd_v = max(0.0, float(msg.drive.speed))
        self.cmd_t = time.monotonic()

    def update_odom(self, now):
        """명령 속도를 적분한 거리 (odom_from_cmd)."""
        if not self.odom_from_cmd:
            return
        dt = 0.0 if self.odo_t is None else min(0.1, max(0.0, now - self.odo_t))
        self.odo_t = now
        target = self.cmd_v * self.cmd_scale if now - self.cmd_t < 0.3 else 0.0
        self.v_est += (target - self.v_est) * min(1.0, dt / max(1e-3, self.cmd_tau))
        self.s += self.v_est * dt

    def on_lane(self, msg):
        self.lane = msg
        self.lane_t = time.monotonic()

    def on_yolo(self, msg):
        if msg.data:
            self.core.on_yolo(self.s)

    def on_fork(self, msg):
        if self.stage < 0 or self.stage in self.fork_stages:
            if self.core.fork_side != (1 if msg.data > 0 else -1):
                self.get_logger().info(f'갈림길 {"A(왼쪽)" if msg.data > 0 else "B(오른쪽)"} → 그쪽 바깥 차선으로')
            self.core.on_fork(msg.data, self.s)

    def on_target(self, msg):
        if self.awaiting_lane:
            return
        t = msg.data
        if len(t) > T_RIGHT_DASHED:
            self.left_tracked = t[T_LEFT] > 0.5
            self.right_tracked = t[T_RIGHT] > 0.5
            self.left_dashed = t[T_LEFT_DASHED] > self.dashed_threshold
            self.right_dashed = t[T_RIGHT_DASHED] > self.dashed_threshold
            self.lat = float(t[T_LAT]) if t[T_VALID] > 0.5 else None
            self.heading = float(t[T_HEADING]) if self.lat is not None else None

    def on_path(self, msg):
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses]).reshape(-1, 2)
        self.path_t = time.monotonic()

    def on_reacquired(self, msg):
        if self.awaiting_lane:
            self.awaiting_lane = False
            self.on_target(msg)

    def on_dets(self, msg):
        self.fork_vote(msg.data)
        if self.ground is None:
            return
        self.cam_obs = boxes_to_footprints(msg.data, self.obstacle_idx, self.ground.width,
                                           self.ground.height, self.ground, self.cam_conf,
                                           self.cam_max_range, box_width=self.box_width)
        self.cam_t = time.monotonic()

    def fork_vote(self, data):
        if not (self.stage < 0 or self.stage in self.fork_stages) or getattr(self, 'fork_locked', False):
            return
        best, best_h = 0, 0.0
        for c, conf, x1, y1, x2, y2 in np.asarray(data, np.float64).reshape(-1, 6):
            side = 1 if round(c) == 1 else (-1 if round(c) == 2 else 0)
            if side and (y2 - y1) * 480 > best_h:
                best, best_h = side, (y2 - y1) * 480
        if not best or best_h < 15:
            return
        self.votes = (getattr(self, 'votes', []) + [best])[-5:]
        for side in (1, -1):
            if self.votes.count(side) >= 4:
                if self.core.fork_side != side:
                    self.get_logger().info(f'갈림길 확정 {"A(왼쪽)" if side > 0 else "B(오른쪽)"} ({best_h:.0f} px)')
                self.core.on_fork(side, self.s)
                # 한 번 확정하면 바꾸지 않음 (12-08 3-C: bag 134415 42~44 초 A/B 가 번갈아 깜빡여 46~49 초 이탈)
                self.fork_locked = True

    def on_scan(self, msg):
        self.pts = scan_to_points(np.array(msg.ranges), msg.angle_min, msg.angle_increment, **self.lidar)
        self.pts_t = time.monotonic()

    def tick(self):
        now = time.monotonic()
        self.update_odom(now)
        lane_ok = self.lane is not None and now - self.lane_t < self.lane_timeout
        v_lane = self.lane.drive.speed if lane_ok else 0.0
        scan_fresh = now - self.pts_t < 0.2
        pts = self.pts if scan_fresh and self.stage not in self.lidar_ignore_stages else np.zeros((0, 2))
        if self.ground is None:
            cam = None
        else:
            cam = self.cam_obs if now - self.cam_t < self.cam_timeout else np.zeros((0, 3))
            self.cam_obs = np.zeros((0, 3))   # 같은 관측을 지도에 두 번 넣지 않게
        allowed = self.stage < 0 or self.stage in self.stages
        v, change = self.core.step(
            self.s, pts, self.left_dashed, self.right_dashed, v_lane, allowed,
            course_known=self.stage in self.known_stages, cam_obs=cam, lat=self.lat, heading=self.heading,
            lane_ok=lane_ok,
            steer=self.steer, cone_active=self.cone_active,
            left_tracked=self.left_tracked, right_tracked=self.right_tracked, now=now,
            scan_fresh=scan_fresh, center=self.stage in self.center_stages,
            lane_path=self.path if now - self.path_t < self.lane_timeout and len(self.path) else None)
        if change:
            self.get_logger().info(f'차선 변경 {"왼쪽" if change > 0 else "오른쪽"} {abs(change)}칸 ({self.core.reason})')
            self.change_pub.publish(Int8(data=change))
        active = v is not None
        if active != self.was_active:
            self.get_logger().info(f'objavoid {"시작" if active else "종료"} ({self.core.reason}, 구간 {self.stage})')
            self.was_active = active
        self.active_pub.publish(Bool(data=active))
        if active:
            self._diag(v, v_lane, lane_ok, now)
        if not active:
            if lane_ok and self.stage in self.stages and v_lane > self.watch_speed:
                v = self.watch_speed
            else:
                return
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.drive.speed = float(v)
        m.drive.steering_angle = float(self.lane.drive.steering_angle) if lane_ok else 0.0
        if self.core.planned_steer is not None:
            m.drive.steering_angle = self.core.planned_steer
        self.pub.publish(m)

    def _diag(self, v, v_lane, lane_ok, now):
        """판단이 바뀔 때만 로그 + /objavoid/state."""
        c, i = self.core, self.core.info
        blocked = i.get('blocked')
        text = (f'{c.state} {c.reason} | 차로 {i.get("lane_idx") or "?"} | 경계 L={i.get("left")} R={i.get("right")} | '
                f'카메라 물체 {i.get("obs", 0)} 앞막힘 {"-" if blocked is None else f"{blocked:.2f}"} | '
                f'장애물 차로 {_fmt_lanes(i.get("lane_obs"))} | 탈락 {i.get("rejected", {})} | v={v:.2f} lane={v_lane:.2f}'
                f'{" (서행 접근)" if i.get("creep") else ""}{"" if lane_ok else " (lane 명령 끊김)"}{" (lane 속도 0)" if i.get("lane_zero") else ""}')
        key = f'{c.state}{c.reason}{i.get("lane_idx")}{i.get("left")}{i.get("right")}{i.get("rejected")}{v == 0.0}'
        if key != self.last_diag:
            self.last_diag = key
            self.get_logger().info(text)
            self.state_pub.publish(String(data=text))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ObjAvoidNode()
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
