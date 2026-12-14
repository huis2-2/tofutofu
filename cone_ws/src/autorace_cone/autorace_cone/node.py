"""라바콘 미션 (교수님 규칙 8번, 차선 무시 S자) → /mission/cone/command_06 (자체 조향).

센서 퓨전: 카메라(YOLO cone 박스 바닥 → 지면 좌표)가 주. LiDAR 콘 군집은 카메라 콘 위치 보정과
          이미 지도에 있는 콘 추적에만 쓴다 (core.py 참고).
시작: 갈림길을 지난 뒤에만 (require_fork). 갈림길 표지(/yolo/LR_sign)를 마지막으로 본 곳에서
      fork_pass_distance 만큼 더 가야 "지났다"로 본다 (표지가 갈림길 바로 앞에 있어서 안 보이게 된 뒤 조금 더).
      표지 메시지를 못 받았어도 코스가 7번이 되면 그 지점을 표지 위치로 쓴다. 코스 8번이면 이미 지난 것.
      그다음 코스 8번이면 YOLO /yolo/cone 이벤트 없이도 카메라 콘으로 시작, 7번이면 YOLO cone 확인 필요.
      시작 못 하는 이유는 1초마다 로그.
입력: /yolo/detections (Float32MultiArray), /scan, /yolo/cone (Bool), /encoder/distance,
      /drive/cmd (실제 조향 → 자기 위치 적분), /course/stage, /yolo/LR_sign (Int8)
출력: /mission/cone/command_06, /cone/active (Bool)
카메라 설정은 lane.yaml 의 /** 블록을 같이 읽는다 (launch 에서 lane.yaml + cone.yaml).
"""

import json
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Float32MultiArray, Float64, Int8, String

from .core import (ConeCourse, ConeMap, boxes_to_pixels, clusters, debug_dict, drop_body, scan_to_points,
                   split_fuse)

try:
    from autorace_yolo.classes import SIGN_NAMES
    CONE_IDX = SIGN_NAMES.index('cone')
except ImportError:  # yolo_ws 를 source 안 했을 때
    CONE_IDX = 7


class ConeNode(Node):

    def __init__(self):
        super().__init__('cone_node')
        d = self.declare_parameter
        self.lidar = dict(range_min=float(d('range_min', 0.05).value),
                          range_max=float(d('range_max', 2.0).value),
                          lidar_x=float(d('lidar_x', 0.26).value),
                          lidar_yaw=float(d('lidar_yaw', 3.14159265).value),
                          flip=bool(d('lidar_flip', False).value))
        self.use_lidar = bool(d('use_lidar', True).value)
        # true: 카메라와 안 맞은 LiDAR 군집으로 지도에 있는 콘 위치 갱신 (새 콘은 카메라로만 만든다)
        self.use_lidar_only = bool(d('use_lidar_only', True).value)
        self.use_camera = bool(d('use_camera', True).value)
        # true: LiDAR 에 안 잡힌 카메라 콘도 카메라 위치로 새 콘 등록 (false = LiDAR 로 확인된 것만)
        self.cam_only = bool(d('cam_only_cones', True).value)
        self.cluster_gap = float(d('cluster_gap', 0.08).value)
        self.max_size = float(d('max_cone_size', 0.18).value)
        self.match_dist = float(d('match_dist', 0.15).value)
        self.cam_conf = float(d('cam_min_conf', 0.4).value)
        self.cam_max_range = float(d('cam_max_range', 2.0).value)
        self.cone_idx = int(d('cone_class', CONE_IDX).value)
        self.stages = [int(x) for x in d('stages', [6, 7, 8]).value]
        self.known_stages = [int(x) for x in d('course_known_stages', [8]).value]
        # 갈림길을 지나야 콘 시작 (갈림길 앞에서 콘을 보고 들어가 멈추던 것)
        self.require_fork = bool(d('require_fork', True).value)
        self.fork_pass_distance = float(d('fork_pass_distance', 1.0).value)
        self.fork_stages = [int(x) for x in d('fork_stages', [6, 7]).value]
        self.fork_entry_stage = int(d('fork_entry_stage', 7).value)
        self.passed_stages = [int(x) for x in d('fork_passed_stages', [8]).value]
        # 갈림길 표지를 못 본 채(코스가 6번에 머묾) 콘에 닿으면 이 구간에서도 시작 허용 (12-10 bag 002518)
        self.sign_fallback_stages = [int(x) for x in d('sign_fallback_stages', [-9]).value]
        wheelbase = float(d('wheelbase', 0.26).value)
        # 차 몸통 (뒷바퀴 원점): 이 안의 LiDAR 점·콘은 무시
        self.body = (float(d('body_x_min', -0.10).value), float(d('body_x_max', 0.34).value),
                     float(d('body_half_width', 0.12).value))
        self.core = ConeCourse(
            body=self.body,
            wheelbase=wheelbase,
            roi_x=(float(d('roi_x_min', -0.3).value), float(d('roi_x_max', 2.0).value)),
            roi_y=float(d('roi_y', 1.2).value), lookahead=float(d('lookahead', 0.5).value),
            half_gap=float(d('half_gap', 0.25).value), min_cones=int(d('min_cones', 1).value),
            exit_distance=float(d('exit_distance', 0.6).value), seen_x=float(d('seen_x', -0.05).value), speed=float(d('speed', 0.5).value),
            entry_speed=float(d('entry_speed', 0.0).value),
            entry_speed_distance=float(d('entry_speed_distance', 0.0).value),
            entry_straight=float(d('entry_straight', 0.0).value),
            max_steer=float(d('max_steer', 0.349).value),
            max_steer_left=float(d('max_steer_left', 0.349).value),
            steer_filter=float(d('steer_filter', 0.5).value),
            steer_gain=float(d('steer_gain', 1.0).value),
            max_steer_step=float(d('max_steer_step', 0.0).value),
            lock_sides=bool(d('lock_sides', False).value),
            start_dist=float(d('start_dist', 0.8).value),
            start_max_y=float(d('start_max_y', 0.6).value),
            entry_left_dist=float(d('entry_left_dist', 0.0).value),
            min_target_x=float(d('min_target_x', 0.0).value),
            min_row_sep=float(d('min_row_sep', 0.0).value),
            row_tol=float(d('row_tol', 0.12).value),
            pair_max=float(d('pair_max', 0.0).value),
            lidar_create=bool(d('lidar_create', False).value),
            lidar_create_max_x=float(d('lidar_create_max_x', 1.2).value),
            lidar_create_max_y=float(d('lidar_create_max_y', 0.0).value),
            entry_left_max_y=float(d('entry_left_max_y', 0.0).value),
            seen_max_y=float(d('seen_max_y', 0.0).value),
            blind_exit_distance=float(d('blind_exit_distance', 0.0).value),
            collision_horizon=float(d('collision_horizon', 0.0).value),
            collision_stop_horizon=float(d('collision_stop_horizon', 0.0).value),
            collision_crawl_speed=float(d('collision_crawl_speed', 0.10).value),
            cone_clearance=float(d('cone_clearance', 0.06).value),
            require_entry_target=bool(d('require_entry_target', False).value),
            arm_distance=float(d('arm_distance', 3.0).value),
            require_yolo=bool(d('require_yolo', True).value),
            link_max=float(d('link_max', 0.7).value),
            max_turn_deg=float(d('max_turn_deg', 75.0).value),
            min_cam_cones=int(d('min_cam_cones', 1).value),
            blind_speed=float(d('blind_speed', 0.25).value),
            cone_map=ConeMap(wheelbase, assoc_dist=float(d('assoc_dist', 0.12).value),
                             min_hits=int(d('min_hits', 2).value),
                             side_lock_votes=int(d('side_lock_votes', 3).value)))

        # 카메라 → 지면 (lane_ws). lane.yaml 의 /** 블록과 같은 이름
        self.ground = None
        if self.use_camera:
            try:
                from autorace_lane.ground import GroundModel
                self.ground = GroundModel(
                    int(d('image_width', 640).value), int(d('image_height', 480).value),
                    d('calib_file', '').value, float(d('cam_x', 0.33).value), 0.0,
                    float(d('cam_h', 0.115).value), float(d('pitch_deg', 40.0).value),
                    float(d('hfov_deg', 100.0).value), float(d('pitch_trim_deg', 0.0).value))
            except ImportError:
                self.get_logger().error('autorace_lane 없음 (lane_ws source) → 카메라 콘 사용 안 함')

        self.s = 0.0
        self.stage = -1
        self.steer_cmd = None
        self.cam_cones = np.zeros((0, 2))
        self.cam_t = 0.0
        self.lidar_cones = np.zeros((0, 2))
        self.lidar_t = 0.0
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/cone/command_06', 10)
        self.active_pub = self.create_publisher(Bool, '/cone/active', 10)
        # 콘 입구 전 미리 감속: 갈림길 지난 뒤 YOLO 가 콘을 보면(arm_distance 안) 콘 주행 시작 전부터 mux 최종 속도를 approach_speed 로.
        # 12-10 bag 135651 70.6~76.1 초: YOLO 는 5.5 초 전부터 콘을 봤는데 바닥 좌표 콘이 없어 대기, 그동안 objavoid watch_speed
        # 0.5 m/s 로 와서 B 길 입구 첫 콘(오른쪽 35°, 0.82 m)을 최대 조향으로도 못 돌아 충돌. 0 = 끔
        self.approach_speed = float(self.declare_parameter('approach_speed', 0.0).value)
        self.cap_pub = self.create_publisher(Float32, '/mux/speed_cap', 10)
        self.fork_passed_pub = self.create_publisher(Bool, '/cone/fork_passed', 10)
        self.cone_done = False      # 콘 주행을 한 번 마치면 다시 상한 걸지 않음
        # 콘 구간 동안 판단 진단 (JSON): 왼/오 줄, 경로, 목표점, 조향, 입력 콘 (로스백 분석용)
        self.debug_pub = self.create_publisher(String, '/cone/debug', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        # lane_node 가 추정한 카메라 각도 보정 (transient local: 늦게 떠도 마지막 값을 받음)
        self.create_subscription(Float32, '/camera/pitch_trim', self.on_pitch_trim, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Float32MultiArray, '/yolo/detections', self.on_dets, 10)
        self.create_subscription(Bool, '/yolo/cone', self.on_yolo, 10)
        self.create_subscription(Float64, '/encoder/distance', lambda m: setattr(self, 's', m.data), 10)
        self.create_subscription(Int8, '/course/stage', self.on_stage, 10)
        self.create_subscription(Int8, '/yolo/LR_sign', self.on_fork_sign, 10)
        self.create_subscription(Int8, '/fork/side', self.on_fork_side, 10)
        self.create_subscription(AckermannDriveStamped, '/drive/cmd',
                                 lambda m: setattr(self, 'steer_cmd', m.drive.steering_angle), 10)
        self.create_timer(1.0 / 30.0, self.tick)
        self.was_active = False
        self.yolo_seen = False
        self.last_reason_t = 0.0
        self.fork_sign_s = None     # 갈림길 표지를 마지막으로 본 거리
        self.fork_passed = False    # 한 번 지나면 고정
        self.fork_side = 0

    def on_stage(self, msg):
        st = int(msg.data)
        if st == self.fork_entry_stage and self.stage != st and self.fork_sign_s is None:
            self.fork_sign_s = self.s   # 표지 메시지를 놓쳤어도 7번 진입 지점을 표지 위치로
        self.stage = st

    def on_fork_sign(self, msg):
        if self.fork_passed:
            return
        if self.stage < 0 or self.stage in self.fork_stages:
            self.fork_sign_s = self.s   # 표지가 계속 보이는 동안 갱신 → 마지막으로 본 곳 기준

    def on_fork_side(self, msg):
        self.fork_side = int(msg.data)

    def fork_ok(self):
        if not self.require_fork or self.fork_passed or self.stage < 0:
            return True   # stage -1 = 코스 노드 없이 콘만 단독 시험
        if self.stage in self.passed_stages:
            self.fork_passed = True
        elif self.stage in self.sign_fallback_stages and self.fork_sign_s is None:
            return True
        elif self.fork_sign_s is not None and self.s - self.fork_sign_s >= self.fork_pass_distance:
            self.fork_passed = True
            self.get_logger().info(f'갈림길 통과 (표지 뒤 {self.s - self.fork_sign_s:.2f} m) → 콘 시작 허용')
        return self.fork_passed

    def on_yolo(self, msg):
        if msg.data:
            self.core.on_yolo(self.s)
            self.yolo_seen = True

    def on_dets(self, msg):
        if self.ground is None:
            return
        uv = boxes_to_pixels(msg.data, self.cone_idx, self.ground.width, self.ground.height,
                             self.cam_conf)
        if len(uv):
            xy = self.ground.image_to_ground(uv)
            ok = np.isfinite(xy).all(axis=1) & (np.hypot(xy[:, 0], xy[:, 1]) < self.cam_max_range)
            xy = xy[ok]
        else:
            xy = np.zeros((0, 2))
        self.cam_cones = xy
        self.cam_t = time.monotonic()

    def on_scan(self, msg):
        if not self.use_lidar:
            return
        pts = drop_body(scan_to_points(np.array(msg.ranges), msg.angle_min, msg.angle_increment, **self.lidar),
                        self.body)
        self.lidar_cones = clusters(pts, self.cluster_gap, self.max_size)
        self.lidar_t = time.monotonic()

    def on_pitch_trim(self, msg):
        if self.ground is not None and hasattr(self.ground, 'trimmed_H') and \
                abs(float(msg.data) - self.ground.pitch_trim_deg) >= 0.01:
            self.get_logger().info(f'카메라 각도 보정 {self.ground.pitch_trim_deg:+.2f}° → {msg.data:+.2f}°')
            self.ground.H = self.ground.trimmed_H(float(msg.data))
            self.ground.pitch_trim_deg = float(msg.data)

    def tick(self):
        now = time.monotonic()
        cam = self.cam_cones if now - self.cam_t < 0.2 else np.zeros((0, 2))
        lid = self.lidar_cones if now - self.lidar_t < 0.12 else np.zeros((0, 2))
        n_cam = len(cam)
        if self.ground is None:
            n_cam = None   # 카메라 없이 시험할 때만 LiDAR 로 (경고는 시작할 때 한 번)
            cones, extra = lid, np.zeros((0, 2))
        else:
            cones, extra = split_fuse(cam, lid, self.match_dist, self.cam_only)
            if not self.use_lidar_only:
                extra = np.zeros((0, 2))
        self.cam_cones = np.zeros((0, 2))   # 같은 관측을 지도에 두 번 넣지 않게
        allowed = self.stage < 0 or self.stage in self.stages
        # 시작: 카메라 콘 필수 (기둥 같은 작은 LiDAR 물체로 시작하지 않게).
        # 코스 8번이면 YOLO cone 이벤트 없이도, 6·7번이면 YOLO cone 확인이 있어야
        known = self.stage in self.known_stages
        fork_ok = self.fork_ok()
        self.fork_passed_pub.publish(Bool(data=self.fork_passed))
        out = self.core.step(self.s, cones, self.steer_cmd, allowed, course_known=known,
                             cam_count=n_cam if n_cam is not None else 0, lidar_only=extra,
                             fork_ok=fork_ok, allow_entry_left=self.fork_side != 1)
        active = out is not None
        just_ended = self.was_active and not active
        if just_ended:
            self.cone_done = True
        if allowed and self.core.entry_blocked:
            self.cap_pub.publish(Float32(data=0.0))
        elif self.approach_speed > 0 and allowed and not self.cone_done and (
                self.core.active or (self.s < self.core.armed_until and fork_ok)):
            self.cap_pub.publish(Float32(data=self.approach_speed))
        if active != self.was_active:
            self.get_logger().info(
                f'cone {"시작" if active else "종료"} ({self.core.reason}, 구간 {self.stage}, '
                f'카메라 콘 {n_cam}, LiDAR 군집 {len(lid)})')
            self.was_active = active
        elif not active and allowed and (len(cam) or len(lid)) and now - self.last_reason_t > 1.0:
            self.last_reason_t = now
            fork = ('통과' if self.fork_passed else '표지 못 봄' if self.fork_sign_s is None
                    else f'표지 뒤 {self.s - self.fork_sign_s:.2f}/{self.fork_pass_distance:.2f} m')
            self.get_logger().info(
                f'cone 대기: {self.core.reason} (구간 {self.stage}, 갈림길 {fork}, 카메라 콘 {n_cam}, '
                f'LiDAR 군집 {len(lid)}, YOLO cone {"봄" if self.yolo_seen else "못 봄"})')
        self.active_pub.publish(Bool(data=active))
        if self.core.active or just_ended:
            self.debug_pub.publish(String(data=json.dumps(
                debug_dict(self.core, self.s, out[0] if active else None, cam, lid), ensure_ascii=False)))
        if not active:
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
        node = ConeNode()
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
