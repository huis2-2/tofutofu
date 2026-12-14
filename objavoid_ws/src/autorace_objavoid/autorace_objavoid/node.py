"""고정장애물 회피 → /mission/objavoid/command_05 + /lane/change.

카메라(YOLO fixed_obstacle 박스 → 바닥 좌표)로 앞·옆 차로의 장애물을 확인한다.
입력: /yolo/detections (Float32MultiArray), /yolo/fixed_obstacle (Bool),
      /lane/path (차로 판단 띠를 차선 따라 휘게),
      /lane/target (횡오차, 좌/우 경계 추적 여부·점선 비율), /mission/lane, /encoder/distance,
      /drive/cmd (실제 조향 → 물체 지도 자기 위치), /yolo/LR_sign (갈림길 방향), /course/stage,
      /cone/active (라바콘 미션이 시작되면 양보)
출력: /mission/objavoid/command_05 (활성일 때. 차선 조향 및 주행 속도), /lane/change (Int8), /objavoid/active,
      /fork/side (Int8, 갈림길 A/B 확정 → lane_node bias), /mux/speed_cap (표지 확정 전 감속),
      center_stages 에서는 3차선 가장자리 차로면 가운데로 옮김 (/lane/change, core.py 참고)
      /objavoid/state (String, 진단: 판단 이유·경계 상태·후보 탈락 이유, 바뀔 때)
카메라 설정은 lane.yaml 의 /** 블록을 같이 읽는다 (launch 에서 lane.yaml + objavoid.yaml).
"""

import time

import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Float32MultiArray, Float64, Int8, String

from .core import (ForkVote, ObjAvoid, ObstacleMap, boxes_to_footprints, change_steer, filter_far,
                   fork_sign_steer, fork_sign_turn, lidar_refine,
                   scan_to_points, seen_cap, sees_obstacle)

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
        wheelbase = float(d('wheelbase', 0.26).value)
        # cam_near_range 보다 먼 박스는 조향이 far_max_steer 이하(직진 중)일 때만 받음. 커브를 도는 중에는 먼 박스 위치가
        # 옆으로 1~3 m 씩 튐 (bag 133146 60.8~61.1 초). 장애물 지도의 '두 번 봐야 씀' 기준(far_x)과 같은 값. 0 = 끔
        self.cam_near_range = float(d('cam_near_range', 0.0).value)
        self.far_max_steer = float(d('far_max_steer', 0.2).value)
        self.core = ObjAvoid(
            lane_width=float(d('lane_width', 0.50).value), front=float(d('front', 0.26).value),
            check_dist=float(d('check_dist', 1.3).value),
            merge_trigger_gap=float(d('merge_trigger_gap', 0.0).value),
            lidar_box_range=float(d('lidar_box_range', 0.0).value),
            change_target_gap=float(d('change_target_gap', 0.0).value),
            fork_finish_change=bool(d('fork_finish_change', False).value),
            merge_extra=float(d('merge_extra', 0.0).value),
            lidar_veto_gap=float(d('lidar_veto_gap', 0.0).value),
            lidar_clear_range=float(d('lidar_clear_range', 0.0).value),
            lidar_escape_speed=float(d('lidar_escape_speed', 0.0).value),
            lidar_escape_side_gap=float(d('lidar_escape_side_gap', 0.0).value),
            fork_detour=bool(d('fork_detour', False).value),
            lidar_x=float(d('lidar_x', 0.26).value),
            corridor_half=float(d('corridor_half', 0.17).value),
            change_cooldown=float(d('change_cooldown', 0.6).value),
            exit_distance=float(d('exit_distance', 0.8).value),
            avoid_speed=float(d('avoid_speed', 0.5).value),
            require_dashed=bool(d('require_dashed', True).value),
            prefer=int(d('prefer', 1).value),
            active_timeout_dist=float(d('active_timeout_dist', 2.5).value),
            require_yolo=bool(d('require_yolo', True).value),
            fork_distance=float(d('fork_distance', 3.0).value),
            stop_gap=float(d('stop_gap', 0.25).value),
            change_stop_gap=float(d('change_stop_gap', 0.18).value),
            change_front_stop_gap=float(d('change_front_stop_gap', 0.10).value),
            side_near=float(d('side_near', 0.35).value),
            boundary_hold=float(d('boundary_hold', 0.8).value),
            settle_lat=float(d('settle_lat', 0.08).value),
            settle_frames=int(d('settle_frames', 5).value),
            lat_x_ref=float(d('lat_x_ref', 0.55).value),
            car_rear=float(d('car_rear', 0.08).value),
            lane_frame=bool(d('lane_frame', True).value),
            center_confirm=float(d('center_confirm', 0.3).value),
            center_max_bend=float(d('center_max_bend', 0.12).value),
            advance_max_bend=float(d('advance_max_bend', 0.25).value),
            align_bend=float(d('align_bend', 0.0).value),
            align_max_gap=float(d('align_max_gap', 0.0).value),
            blocked_approach_speed=float(d('blocked_approach_speed', 0.20).value),
            blocked_approach_gap=float(d('blocked_approach_gap', 0.50).value),
            creep_decide_gap=float(d('creep_decide_gap', 0.50).value),
            prior_fix_frames=int(d('prior_fix_frames', 0).value),
            change_clearance=float(d('change_clearance', 1.0).value),
            lane_recovery_speed=float(d('lane_recovery_speed', 0.20).value),
            lane_recovery_distance=float(d('lane_recovery_distance', 0.35).value),
            lane_recovery_timeout=float(d('lane_recovery_timeout', 2.5).value),
            heading_recovery_min=float(d('heading_recovery_min', 0.0).value),
            heading_recovery_gain=float(d('heading_recovery_gain', 1.5).value),
            heading_recovery_distance=float(d('heading_recovery_distance', 0.6).value),
            max_left=float(d('recovery_max_left', 0.349).value),
            max_right=float(d('recovery_max_right', 0.447).value),
            stale_clear_sec=float(d('stale_clear_sec', 2.0).value),
            stale_keep_x=float(d('stale_keep_x', 0.0).value),
            side_box_margin=float(d('side_box_margin', 0.5).value),
            two_lane_gap=float(d('two_lane_gap', 1.0).value),
            two_lane_side_gap=float(d('two_lane_side_gap', 1.6).value),
            solid_confirm=int(d('solid_confirm', 3).value),
            entry_lane_idx=int(d('entry_lane_idx', 0).value),
            stuck_sec=float(d('stuck_sec', 1.0).value),
            idx_confirm_frames=int(d('idx_confirm_frames', 0).value),
            wait_lane_idx=bool(d('wait_lane_idx', False).value),
            fork_wait_speed=float(d('fork_wait_speed', 0.0).value),
            change_block_sec=float(d('change_block_sec', 0.0).value),
            recover_block_gap=(lambda g: None if g < 0 else g)(float(d('recover_block_gap', -1.0).value)),
            change_stall_sec=float(d('change_stall_sec', 0.0).value),
            recover_wait_sec=float(d('recover_wait_sec', 0.0).value),
            fork_block_sec=float(d('fork_block_sec', 0.0).value),
            change_review_sec=float(d('change_review_sec', 0.0).value),
            side_occupancy_hold_sec=float(d('side_occupancy_hold_sec', 0.0).value),
            best_effort_margin=float(d('best_effort_margin', 0.0).value),
            wall_x2_gap=float(d('wall_x2_gap', 0.0).value), wall_tol=float(d('wall_tol', 0.3).value),
            lidar_lane_fix=float(d('lidar_lane_fix', 0.0).value), lidar_fix_hold=float(d('lidar_fix_hold', 1.0).value),
            lidar_fix_frames=int(d('lidar_fix_frames', 3).value),
            wheelbase=wheelbase,
            obstacle_map=ObstacleMap(wheelbase, assoc_dist=float(d('assoc_dist', 0.2).value),
                                     min_hits=int(d('min_hits', 2).value),
                                     box_depth=float(d('box_depth', 0.40).value),
                                     far_x=self.cam_near_range))
        self.stages = [int(x) for x in d('stages', [6, 7]).value]
        self.slow_speed = float(d('max_speed', 0.45).value)
        # 장애물을 찾는 중(비활성) 고정 속도 구간 전진 속도. 회피 중에는 max_speed 그대로. 0 이하 = max_speed
        self.search_speed = float(d('search_speed', 0.0).value)
        # (12-09) 고정 속도 구간에서 박스(거리 무관)를 보면 seen_hold_sec 동안 seen_slow_speed 이하. 0 = 끔
        self.seen_slow_speed = float(d('seen_slow_speed', 0.0).value)
        self.seen_hold_sec = float(d('seen_hold_sec', 1.5).value)
        self.seen_t = float('-inf')
        # LiDAR 가 카메라보다 먼저 앞 통로에서 물체를 보면 lidar_slow_sec 동안 lidar_slow_speed 이하 (12-14 bag 142921:
        # 커브 출구 박스를 카메라는 0.98 m 에서야 봄 → 판단 대기 동안 덜 다가가게). 0 = 끔
        self.lidar_slow_speed = float(d('lidar_slow_speed', 0.0).value)
        self.lidar_slow_range = float(d('lidar_slow_range', 1.6).value)
        self.lidar_slow_half_width = float(d('lidar_slow_half_width', 0.5).value)
        self.lidar_slow_points = int(d('lidar_slow_points', 4).value)
        self.lidar_slow_sec = float(d('lidar_slow_sec', 0.5).value)
        self.lidar_near_t = float('-inf')
        self.fixed_speed_stages = [int(x) for x in d('fixed_speed_stages', [6]).value]
        self.watch_speed = float(d('watch_speed', 0.4).value)   # 회피 전 내 구간 주행 상한 (장애물 찾는 중)
        self.fork_stages = [int(x) for x in d('fork_stages', [5, 6, 7]).value]
        # 갈림길 A/B 확정 (core.ForkVote). 확정 방향은 /fork/side 로 내보내 lane_node bias 도 같은 판단을 씀
        self.fork_vote_obj = ForkVote(float(d('fork_min_h', 20.0).value), int(d('fork_vote_window', 8).value),
                                      int(d('fork_vote_need', 7).value),
                                      int(d('fork_vote_unanimous', 0).value))
        # 표지는 봤는데 아직 확정 전이면 이 속도 상한 (/mux/speed_cap). 가까이서 확정할 시간을 범. 0 = 끔
        self.fork_undecided_speed = float(d('fork_undecided_speed', 0.0).value)
        self.fork_seen_t = float('-inf')
        # 차선 변경(회피·갈림길) 중 목표 쪽 최대 조향 (core.change_steer). max_yaw 0 = 끔 (Pure Pursuit 그대로)
        self.change_max_yaw = float(d('change_max_yaw', 0.0).value)
        self.change_max_lat = float(d('change_max_lat', 0.0).value)       # m/칸. 이보다 큰 횡오차는 차선 오인식으로 보고 최대 조향 안 씀. 0 = 끔
        self.change_steer_taper = float(d('change_steer_taper', 0.0).value)  # rad. 진입각이 max_yaw 에 이만큼 가까우면 최대 조향을 서서히 풀음. 0 = 끔
        self.change_min_lat = float(d('change_min_lat', 0.15).value)
        self.steer_max_left = float(self.get_parameter('recovery_max_left').value)    # core 생성 때 선언됨
        self.steer_max_right = float(self.get_parameter('recovery_max_right').value)
        self.full_lock = False
        self.known_stages = [int(x) for x in d('course_known_stages', [6]).value]
        self.center_stages = [int(x) for x in d('center_stages', [6]).value]   # 가운데 차로 기본 구간 ([] = 끔)
        self.change_confirm_sec = float(d('change_confirm_sec', 0.0).value)
        self.fork_commit_stages = [int(x) for x in d('fork_commit_stages', [7]).value]
        self.lane_recovery_stages = [int(x) for x in d('lane_recovery_stages', [7]).value]
        self.dashed_threshold = float(d('dashed_threshold', 0.3).value)
        self.lane_timeout = float(d('lane_timeout', 0.3).value)
        self.box_width = float(d('box_width', 0.30).value)
        self.merge_ratio = float(d('merge_ratio', 0.0).value)   # 화면 끝에 잘린 박스를 이 폭까지 늘림 (0 = 끔)
        self.cam_conf = float(d('cam_min_conf', 0.3).value)
        self.cam_max_range = float(d('cam_max_range', 2.0).value)
        self.cam_timeout = float(d('cam_timeout', 0.3).value)
        self.obstacle_idx = int(d('obstacle_class', OBSTACLE_IDX).value)
        # LiDAR 로 카메라 박스 거리 보정 (core.lidar_refine). 카메라는 방향은 정확하지만 거리는 멀수록 틀림.
        # LiDAR 장착값은 cone.yaml 과 같게 (12-14 부터 바뀐 위치)
        self.use_lidar = bool(d('use_lidar', False).value)
        self.lidar_cfg = dict(lidar_x=float(self.get_parameter('lidar_x').value), lidar_yaw=float(d('lidar_yaw', 3.14159265).value),
                              flip=bool(d('lidar_flip', False).value), range_min=float(d('lidar_range_min', 0.05).value),
                              range_max=float(d('lidar_range_max', 3.0).value),
                              body=(float(d('body_x_min', -0.10).value), float(d('body_x_max', 0.34).value),
                                    float(d('body_half_width', 0.12).value)))
        self.lidar_refine_cfg = dict(gap=float(d('lidar_gap', 0.08).value),
                                     min_points=int(d('lidar_min_points', 3).value),
                                     bearing_margin=float(d('lidar_bearing_margin', 0.04).value),
                                     min_ratio=float(d('lidar_min_ratio', 0.35).value),
                                     max_ratio=float(d('lidar_max_ratio', 1.3).value))
        self.lidar_timeout = float(d('lidar_timeout', 0.25).value)
        self.lidar_pts = np.zeros((0, 2))
        self.lidar_t = float('-inf')
        self.lidar_stats = [0, 0]   # 카메라 박스 수, LiDAR 로 거리 맞춘 수 (로그용)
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
                    float(d('hfov_deg', 100.0).value), float(d('pitch_trim_deg', 0.0).value))
            except ImportError:
                self.get_logger().error('autorace_lane 없음 (lane_ws source) → 장애물 구간 카메라 위치를 계산할 수 없음')

        self.stage = -1
        self.lane = None
        self.lane_t = 0.0
        self.s = 0.0
        self.steer = 0.0
        self.left_dashed = self.right_dashed = False
        self.left_tracked = self.right_tracked = False
        self.target_t = float('-inf')
        self.last_target_t = float('-inf')
        self.change_t = float('-inf')
        self.lat = None
        self.heading = None
        # 차선 변경 중 lane 이 한두 프레임씩 놓치면(valid 0) 마지막 횡오차를 이 시간(s) 동안 유지.
        # (12-14 bag 141201 42.8~46 초: valid 가 0/1 을 번갈아 → 변경 중 v=0 과 0.2 를 0.1 초마다 오가며 거의 못 감) 0 = 끔
        self.lat_hold_sec = float(self.declare_parameter('lat_hold_sec', 0.0).value)
        self.lat_t = float('-inf')
        self.awaiting_lane = False
        self.cam_obs = np.zeros((0, 3))
        self.latest_cam_obs = self.cam_obs
        self.lidar_obs = np.zeros((0, 3))   # 이번 카메라 프레임 박스 중 LiDAR 로 맞춘 것
        self.lidar_obs_t = float('-inf')
        self.cam_t = -1e9
        self.camera_box_visible = False
        self.fork_sign_x = None
        self.fork_sign_t = float('-inf')
        self.fork_sign_s = 0.0
        self.fork_sign_start = None
        self.fork_frame = None
        self.cone_active = False
        self.path = None
        self.path_t = -1e9
        self.pub = self.create_publisher(AckermannDriveStamped, '/mission/objavoid/command_05', 10)
        self.change_pub = self.create_publisher(Int8, '/lane/change', 10)
        self.active_pub = self.create_publisher(Bool, '/objavoid/active', 10)
        self.state_pub = self.create_publisher(String, '/objavoid/state', 10)
        # lane_node 가 추정한 카메라 각도 보정 (transient local: 늦게 떠도 마지막 값을 받음)
        self.create_subscription(Float32, '/camera/pitch_trim', self.on_pitch_trim, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.fork_pub = self.create_publisher(Int8, '/fork/side', 10)
        self.cap_pub = self.create_publisher(Float32, '/mux/speed_cap', 10)
        self.create_subscription(Float32MultiArray, '/yolo/detections', self.on_dets, 10)
        if self.use_lidar:
            self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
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
            self.target_t = time.monotonic()
            valid = t[T_VALID] > 0.5
            self.left_tracked = valid and t[T_LEFT] > 0.5
            self.right_tracked = valid and t[T_RIGHT] > 0.5
            self.left_dashed = t[T_LEFT_DASHED] > self.dashed_threshold
            self.right_dashed = t[T_RIGHT_DASHED] > self.dashed_threshold
            now = time.monotonic()
            if t[T_VALID] > 0.5:
                self.lat, self.heading, self.lat_t = float(t[T_LAT]), float(t[T_HEADING]), now
            elif now - self.lat_t > self.lat_hold_sec:
                self.lat = self.heading = None

    def on_path(self, msg):
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses]).reshape(-1, 2)
        self.path_t = time.monotonic()

    def on_reacquired(self, msg):
        if self.awaiting_lane:
            self.awaiting_lane = False
            self.on_target(msg)

    def on_scan(self, msg):
        if self.stage >= 0 and self.stage not in self.stages:
            return
        self.lidar_pts = scan_to_points(np.array(msg.ranges), msg.angle_min, msg.angle_increment, **self.lidar_cfg)
        self.lidar_t = time.monotonic()
        if self.lidar_slow_speed > 0 and len(self.lidar_pts):
            x, y = self.lidar_pts[:, 0], self.lidar_pts[:, 1]
            near = (x > self.lidar_cfg["body"][1]) & (x < self.lidar_slow_range) & (np.abs(y) <= self.lidar_slow_half_width)
            if int(near.sum()) >= self.lidar_slow_points:
                self.lidar_near_t = self.lidar_t

    def on_dets(self, msg):
        self.fork_vote(msg.data)
        self.camera_box_visible = sees_obstacle(msg.data, self.obstacle_idx, self.cam_conf)
        if self.camera_box_visible:
            self.seen_t = time.monotonic()
        if self.ground is None:
            return
        lidar_ok = self.use_lidar and time.monotonic() - self.lidar_t < self.lidar_timeout
        # LiDAR 로 보정할 땐 카메라 거리 제한을 늦게 건다 (카메라가 멀게 잡은 박스도 LiDAR 거리로 다시 잼)
        fp = boxes_to_footprints(msg.data, self.obstacle_idx, self.ground.width,
                                 self.ground.height, self.ground, self.cam_conf,
                                 self.cam_max_range * (2.0 if lidar_ok else 1.0), box_width=self.box_width,
                                 merge_ratio=self.merge_ratio)
        if lidar_ok and len(fp):
            cam_d = fp[:, 0].copy()
            fp, matched = lidar_refine(fp, self.lidar_pts, cam_x=float(self.get_parameter('cam_x').value),
                                       **self.lidar_refine_cfg)
            self.lidar_stats[0] += len(fp)
            self.lidar_stats[1] += int(matched.sum())
            if matched.any():
                self.get_logger().info(
                    f'LiDAR 거리 보정 (누적 {self.lidar_stats[1]}/{self.lidar_stats[0]}): ' + ' '.join(
                        f'{c:.2f}→{x:.2f}' for c, x, k in zip(cam_d, fp[:, 0], matched) if k),
                    throttle_duration_sec=1.0)
            mid = 0.5 * (fp[:, 1] + fp[:, 2])
            keep = np.hypot(fp[:, 0], mid) < self.cam_max_range
            fp, matched = fp[keep], matched[keep]
            self.lidar_obs = fp[matched]
            self.lidar_obs_t = self.lidar_t
        else:
            self.lidar_obs = np.zeros((0, 3))
        self.cam_obs = filter_far(fp, self.cam_near_range, self.far_max_steer, self.steer)
        self.latest_cam_obs = self.cam_obs
        self.cam_t = time.monotonic()
        self.fork_frame = None
        if self.stage in self.fork_commit_stages and self.core.fork_side == -1 and self.core.fork_override:
            # 확인용 프레임은 거리·조향 필터에 가려진 검출도 점유 검사에 사용한다.
            raw = np.asarray(msg.data).reshape(-1, 6)
            obstacle_count = np.count_nonzero((np.round(raw[:, 0]) == self.obstacle_idx)
                                              & (raw[:, 1] >= self.cam_conf))
            all_boxes = boxes_to_footprints(raw, self.obstacle_idx, self.ground.width, self.ground.height,
                                            self.ground, self.cam_conf, np.inf, box_width=self.box_width)
            if len(all_boxes) == obstacle_count:
                self.fork_frame = self.cam_t, all_boxes

    def fork_corridor_visible(self, points):
        ground = self.ground
        uv = ground.ground_to_image(points)
        if not np.isfinite(uv).all():
            return False
        if ground.K is not None:
            normalized = cv2.undistortPoints(uv.reshape(-1, 1, 2), ground.K, None)
            if ground.fisheye:
                uv = cv2.fisheye.distortPoints(normalized, ground.K, ground.D[:4]).reshape(-1, 2)
            else:
                rays = np.column_stack([normalized.reshape(-1, 2), np.ones(len(uv))])
                uv = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), ground.K, ground.D)[0].reshape(-1, 2)
        edge = 12
        return bool(np.all((uv > edge) & (uv < np.array([ground.width, ground.height]) - edge))
                    and np.allclose(ground.image_to_ground(uv), points, atol=0.03, rtol=0))

    def fork_vote(self, data):
        if not (self.stage < 0 or self.stage in self.fork_stages):
            return
        best, best_h, best_x = 0, 0.0, None
        for c, conf, x1, y1, x2, y2 in np.asarray(data, np.float64).reshape(-1, 6):
            side = 1 if round(c) == 1 else (-1 if round(c) == 2 else 0)
            if self.fork_vote_obj.side and side != self.fork_vote_obj.side:
                continue
            if side and (y2 - y1) * 480 > best_h:
                best, best_h, best_x = side, (y2 - y1) * 480, (x1 + x2) * 0.5
        if not best:
            return
        self.fork_seen_t = time.monotonic()
        side = self.fork_vote_obj.add(best, best_h)
        if side:
            # 한 번 확정하면 바꾸지 않음 (12-08 3-C: bag 134415 42~44 초 A/B 가 번갈아 깜빡여 46~49 초 이탈)
            self.get_logger().info(f'갈림길 확정 {"A(왼쪽)" if side > 0 else "B(오른쪽)"} ({best_h:.0f} px, '
                                   f'최근 {self.fork_vote_obj.votes})')
            self.core.on_fork(side, self.s)
            self.fork_pub.publish(Int8(data=side))
        if best == self.fork_vote_obj.side and best_h >= self.fork_vote_obj.min_h:
            self.fork_sign_x = best_x
            self.fork_sign_t = self.fork_seen_t
            self.fork_sign_s = self.s

    def on_pitch_trim(self, msg):
        if self.ground is not None and hasattr(self.ground, 'trimmed_H') and \
                abs(float(msg.data) - self.ground.pitch_trim_deg) >= 0.01:
            self.get_logger().info(f'카메라 각도 보정 {self.ground.pitch_trim_deg:+.2f}° → {msg.data:+.2f}°')
            self.ground.H = self.ground.trimmed_H(float(msg.data))
            self.ground.pitch_trim_deg = float(msg.data)

    def tick(self):
        now = time.monotonic()
        self.update_odom(now)
        if (self.fork_undecided_speed > 0 and not self.fork_vote_obj.side and now - self.fork_seen_t < 1.0
                and (self.stage < 0 or self.stage in self.fork_stages)):
            self.cap_pub.publish(Float32(data=self.fork_undecided_speed))
        lane_ok = not self.awaiting_lane and self.lane is not None and now - self.lane_t < self.lane_timeout
        v_lane = self.lane.drive.speed if lane_ok else 0.0
        camera_fresh = now - self.cam_t < self.cam_timeout
        lidar_fresh = self.use_lidar and now - self.lidar_t < self.lidar_timeout
        if self.ground is None:
            cam = None
        else:
            cam = self.cam_obs if camera_fresh else np.zeros((0, 3))
            self.cam_obs = np.zeros((0, 3))   # 같은 관측을 지도에 두 번 넣지 않게
        lidar_obs = self.lidar_obs if camera_fresh and now - self.lidar_obs_t < self.lidar_timeout else None
        allowed = self.stage < 0 or self.stage in self.stages
        target_fresh = now - self.target_t < self.lane_timeout and self.target_t > self.change_t
        target_new = target_fresh and self.target_t != self.last_target_t
        self.last_target_t = self.target_t
        path_fresh = self.path_t > self.change_t and now - self.path_t < self.lane_timeout and len(self.path) > 0
        v, change = self.core.step(
            self.s, self.left_dashed, self.right_dashed, v_lane, allowed,
            course_known=self.stage in self.known_stages, cam_obs=cam,
            lat=self.lat if target_fresh else None, heading=self.heading if target_fresh else None,
            lane_ok=lane_ok,
            steer=self.steer, cone_active=self.cone_active,
            left_tracked=target_fresh and self.left_tracked,
            right_tracked=target_fresh and self.right_tracked,
            center=self.stage in self.center_stages,
            lane_path=self.path if path_fresh else None, camera_fresh=camera_fresh, target_new=target_new,
            allow_lane_recovery=self.stage in self.lane_recovery_stages, now=now,
            change_confirm_sec=self.change_confirm_sec if self.stage in self.center_stages else 0.0,
            fork_zone=self.stage in self.fork_commit_stages,
            fork_frame=self.fork_frame if camera_fresh and path_fresh else None,
            fork_visible=self.fork_corridor_visible, lidar_obs=lidar_obs,
            scan_points=self.lidar_pts if lidar_fresh else None,
            lane_steer=self.lane.drive.steering_angle if lane_ok else 0.0,
            merge_yaw=self.change_max_yaw,
            fresh_box_footprints=self.latest_cam_obs if camera_fresh else None)
        if self.core.info.get('reset_lane'):
            self.change_t = now
            self.lat_t = float('-inf')   # 변경 전 차로의 횡오차는 유지하지 않음
            self.awaiting_lane = True
            self.get_logger().info('갈림길 바깥 차로 확인 → 이전 차선 변경 취소, 현재 차선 재획득')
            self.change_pub.publish(Int8(data=0))
        elif change:
            self.change_t = now
            self.lat_t = float('-inf')   # 변경 전 차로의 횡오차는 유지하지 않음
            self.get_logger().info(f'차선 변경 {"왼쪽" if change > 0 else "오른쪽"} {abs(change)}칸 ({self.core.reason})')
            self.change_pub.publish(Int8(data=change))
        active = v is not None
        recovering = self.core.info.get('lane_recovery', False)
        if active and self.core.state == self.core.CHANGING and not recovering and (
                change or not target_fresh or not path_fresh or self.lane_t <= self.change_t or self.lat is None):
            v = 0.0
        sign_visible = now - self.fork_sign_t <= 0.35 and self.s - self.fork_sign_s <= 0.12
        path_missing = not path_fresh or v_lane <= 0.0
        if (self.stage in self.fork_commit_stages and not self.cone_active and not change
                and not self.core.info.get('reset_lane') and 'merge_steer' not in self.core.info
                and camera_fresh and lidar_fresh
                and not self.camera_box_visible and self.core.reason != 'obstacle_close'
                and sign_visible and self.core.fork_side
                and (self.fork_sign_start is None or self.s - self.fork_sign_start < (0.65 if path_missing else 1.0))):
            side = self.core.fork_side
            lane_steer = self.lane.drive.steering_angle if lane_ok else 0.0
            turn = fork_sign_turn(side, self.fork_sign_x)
            if path_missing or (turn != 0.0 and (turn - lane_steer) * side > 0.0):
                steer = fork_sign_steer(side, self.fork_sign_x, self.lidar_pts, self.core.map.L,
                                        self.core.front, self.core.car_rear, self.core.corridor_half)
                sign_speed = 0.18
                if steer is None:
                    # Keep the immediate collision check while advancing in shorter steps.
                    steer = fork_sign_steer(side, self.fork_sign_x, self.lidar_pts, self.core.map.L,
                                            self.core.front, self.core.car_rear, self.core.corridor_half,
                                            horizon=0.12)
                    sign_speed = 0.12
                active = True
                if steer is None:
                    v = 0.0
                    self.core.reason = 'fork_sign_blocked'
                else:
                    if self.fork_sign_start is None:
                        self.fork_sign_start = self.s
                    v, recovering = min(v_lane, sign_speed) if v_lane > 0.0 else sign_speed, True
                    self.core.reason = 'fork_sign_follow'
                    self.core.info['recover_steer'] = steer
        fixed_speed = self.stage in self.stages and self.stage in self.fixed_speed_stages
        # 고정 속도라도 lane 의 커브 감속(turn_speed·a_lat_max)보다 빠르게는 안 감 (12-09 bag 183059: 횡단보도 뒤 우커브를
        # 고정 0.85 로 → 실제 0.90 m/s, 풀조향인데 바깥으로 0.74 m 밀림. 0.67 m/s 일 땐 0.39 m)
        if fixed_speed and active and v > 0.0 and not self.core.info.get('creep'):
            v = min(self.slow_speed, v_lane) if v_lane > 0.0 else self.slow_speed
        elif fixed_speed and not active and lane_ok and v_lane > 0.0 and not self.cone_active:
            v = min(self.search_speed if self.search_speed > 0.0 else self.slow_speed, v_lane)
        if fixed_speed:
            v = seen_cap(v, now, self.seen_t, self.seen_hold_sec, self.seen_slow_speed)
            if self.use_lidar:
                v = seen_cap(v, now, self.lidar_near_t, self.lidar_slow_sec, self.lidar_slow_speed)
        if active != self.was_active:
            self.get_logger().info(f'objavoid {"시작" if active else "종료"} ({self.core.reason}, 구간 {self.stage})')
            self.was_active = active
        self.active_pub.publish(Bool(data=active))
        if active:
            self._diag(v, v_lane, lane_ok, now)
        if v is None:
            if not fixed_speed and lane_ok and self.stage in self.stages and v_lane > self.watch_speed:
                v = self.watch_speed
            else:
                return
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.drive.speed = float(v)
        if 'merge_steer' in self.core.info:
            m.drive.steering_angle = float(self.core.info['merge_steer'])
        elif recovering:
            m.drive.steering_angle = float(self.core.info.get('recover_steer', 0.0))
        else:
            m.drive.steering_angle = float(self.lane.drive.steering_angle) if lane_ok else 0.0
            full = False
            if self.change_max_yaw > 0 and active and lane_ok and v > 0.0 and self.core.state == self.core.CHANGING:
                fresh = now - self.target_t < self.lane_timeout
                single_lane = abs(self.core.change_side) == 1
                st, full = change_steer(self.core.change_side, self.lat if fresh else None,
                                        self.heading if fresh else None, m.drive.steering_angle,
                                        self.steer_max_left, self.steer_max_right,
                                        self.change_min_lat, self.change_max_yaw if single_lane else 0.60,
                                        align=self.stage in self.center_stages,
                                        entry_clear=self.core.change_entry_clear,
                                        max_lat=self.change_max_lat, taper=self.change_steer_taper)
                m.drive.steering_angle = float(st)
            if full != self.full_lock:
                self.get_logger().info('차선 변경 최대 조향 ' + ('시작' if full else f'끝 (횡오차 {self.lat}, 방향 {self.heading})'))
                self.full_lock = full
        self.pub.publish(m)

    def _diag(self, v, v_lane, lane_ok, now):
        """판단이 바뀔 때만 로그 + /objavoid/state."""
        c, i = self.core, self.core.info
        blocked = i.get('blocked')
        camera_front = i.get('camera_front')
        lidar_gap = i.get('lidar_merge_gap')
        text = (f'{c.state} {c.reason} | 차로 {i.get("lane_idx") or "?"} | 경계 L={i.get("left")} R={i.get("right")} | '
                f'카메라 물체 {i.get("obs", 0)} 앞막힘 {"-" if blocked is None else f"{blocked:.2f}"} | '
                f'{f"정면 {camera_front:.2f} | " if camera_front is not None else ""}'
                f'장애물 차로 {_fmt_lanes(i.get("lane_obs"))} | 탈락 {i.get("rejected", {})} | '
                f'{f"LiDAR 진입 여유 {lidar_gap:.2f} m | " if lidar_gap is not None else ""}'
                f'v={v:.2f} lane={v_lane:.2f}'
                f'{" (서행 접근)" if i.get("creep") else ""}{" (안 보이는 장애물 기억 삭제)" if i.get("stale_clear") else ""}{"" if lane_ok else " (lane 명령 끊김)"}{" (lane 속도 0)" if i.get("lane_zero") else ""}')
        key = (f'{c.state}{c.reason}{i.get("lane_idx")}{i.get("left")}{i.get("right")}{i.get("rejected")}{v == 0.0}'
               f'{c.stale_clears}')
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
