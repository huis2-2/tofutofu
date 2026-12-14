#!/usr/bin/env python3
"""주행 rosbag 으로 objavoid 판단을 오프라인 재생한다 (open-loop). 설정을 바꾸면 결정이 어떻게 달라지는지 확인용.

  source /opt/ros/jazzy/setup.bash && source source_all_ws.bash
  python3 tools/replay_objavoid.py datasets/bags/run_20261209_133146 61.0 62.0
  python3 tools/replay_objavoid.py <bag> 61.0 62.0 cam_max_range=2.6 check_dist=2.3   # 설정 덮어쓰기
  DEBUG=1 python3 tools/replay_objavoid.py <bag> 61.4 62.0                             # 차로 기준선·장애물 지도도 출력

- 시각은 bag 시작 기준 초 (check_bag / bag_to_images 와 같은 기준).
- objavoid_node.tick 을 30 Hz 로 흉내 낸다: 입력은 /yolo/detections, /lane/target, /lane/path, /mission/lane,
  /drive/cmd, /course/stage. 주행 거리는 node 와 같이 명령 속도 적분 (odom_from_cmd).
- open-loop 이라 재생 판단이 실제 주행과 달라지면 그 뒤 입력은 맞지 않는다. 그래서 첫 차선 변경에서 멈춘다.
  실제 주행이 /lane/change 를 보낸 뒤의 시각도 lane 노드 입력이 이미 바뀌어 있어 믿을 수 없다.
"""

import os
import sys

import numpy as np
import rosbag2_py
import yaml
from autorace_lane.ground import GroundModel
from autorace_lane.lane_core import (T_HEADING, T_LAT, T_LEFT, T_LEFT_DASHED, T_RIGHT, T_RIGHT_DASHED,
                                     T_VALID)
from autorace_objavoid.core import ObjAvoid, ObstacleMap, boxes_to_footprints, filter_far, lidar_refine, scan_to_points
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBJAVOID_YAML = os.path.join(ROOT, 'objavoid_ws/src/autorace_objavoid/config/objavoid.yaml')
LANE_YAML = os.path.join(ROOT, 'lane_ws/src/autorace_lane/config/lane.yaml')
TOPICS = ['/yolo/detections', '/lane/target', '/lane/path', '/mission/lane', '/drive/cmd', '/course/stage',
          '/camera/pitch_trim', '/fork/side', '/yolo/fixed_obstacle', '/scan']
OBSTACLE_IDX = 8   # yolo classes.SIGN_NAMES 의 fixed_obstacle
RATE = 30.0


def load_params(overrides):
    params = yaml.safe_load(open(OBJAVOID_YAML))['objavoid_node']['ros__parameters']
    for kv in overrides:
        k, v = kv.split('=', 1)
        params[k] = yaml.safe_load(v)
    return params


def make_core(P):
    p = P.get
    wb = p('wheelbase', 0.26)
    return ObjAvoid(
        lane_width=p('lane_width', 0.5), front=p('front', 0.26), check_dist=p('check_dist', 1.3),
        corridor_half=p('corridor_half', 0.17), change_cooldown=p('change_cooldown', 0.6),
        exit_distance=p('exit_distance', 0.8), avoid_speed=p('avoid_speed', 0.5),
        require_dashed=p('require_dashed', True), prefer=p('prefer', 1),
        active_timeout_dist=p('active_timeout_dist', 2.5), require_yolo=p('require_yolo', True),
        fork_distance=p('fork_distance', 3.0), stop_gap=p('stop_gap', 0.25),
        change_stop_gap=p('change_stop_gap', 0.18), change_front_stop_gap=p('change_front_stop_gap', 0.10),
        side_near=p('side_near', 0.35), boundary_hold=p('boundary_hold', 0.8),
        settle_lat=p('settle_lat', 0.08), settle_frames=p('settle_frames', 5), lat_x_ref=p('lat_x_ref', 0.55),
        car_rear=p('car_rear', 0.08), lane_frame=p('lane_frame', True), center_confirm=p('center_confirm', 0.3),
        center_max_bend=p('center_max_bend', 0.12),
        advance_max_bend=p('advance_max_bend', 0.25),
        align_bend=p('align_bend', 0.0),
        blocked_approach_speed=p('blocked_approach_speed', 0.20),
        blocked_approach_gap=p('blocked_approach_gap', 0.50), creep_decide_gap=p('creep_decide_gap', 0.50), prior_fix_frames=p('prior_fix_frames', 0),
        change_clearance=p('change_clearance', 1.0),
        change_review_sec=p('change_review_sec', 0.0),
        side_occupancy_hold_sec=p('side_occupancy_hold_sec', 0.0), best_effort_margin=p('best_effort_margin', 0.0),
        change_block_sec=p('change_block_sec', 0.0), fork_block_sec=p('fork_block_sec', 0.0),
        wall_x2_gap=p('wall_x2_gap', 0.0), wall_tol=p('wall_tol', 0.3),
        lidar_lane_fix=p('lidar_lane_fix', 0.0), lidar_fix_hold=p('lidar_fix_hold', 1.0), lidar_fix_frames=p('lidar_fix_frames', 3),
        lane_recovery_speed=p('lane_recovery_speed', 0.20),
        lane_recovery_distance=p('lane_recovery_distance', 0.35),
        lane_recovery_timeout=p('lane_recovery_timeout', 2.5), stale_clear_sec=p('stale_clear_sec', 2.0), stale_keep_x=p('stale_keep_x', 0.0),
        side_box_margin=p('side_box_margin', 0.5), two_lane_gap=p('two_lane_gap', 1.0),
        two_lane_side_gap=p('two_lane_side_gap', 1.6), solid_confirm=p('solid_confirm', 3),
        entry_lane_idx=p('entry_lane_idx', 0), stuck_sec=p('stuck_sec', 0.0), idx_confirm_frames=p('idx_confirm_frames', 0), wait_lane_idx=p('wait_lane_idx', False), fork_wait_speed=p('fork_wait_speed', 0.0), wheelbase=wb,
        obstacle_map=ObstacleMap(wb, assoc_dist=p('assoc_dist', 0.2), min_hits=p('min_hits', 2),
                                 box_depth=p('box_depth', 0.40), far_x=p('cam_near_range', 0.0)))


class Replay:

    def __init__(self, P, ground, debug=False):
        self.P, self.g, self.debug = P, ground, debug
        self.core = make_core(P)
        self.stage = -1
        self.lane, self.lane_t = None, -1e9
        self.target, self.target_t, self.last_target_t = None, -1e9, -1e9
        self.path, self.path_t = None, -1e9
        self.cam, self.cam_t = np.zeros((0, 3)), -1e9
        self.steer, self.cmd_v, self.s, self.v_est = 0.0, 0.0, 0.0, 0.0
        self.change_t = -1e9
        self.last_line = None
        self.scan, self.scan_t = np.zeros((0, 2)), -1e9
        self.lidar_obs = np.zeros((0, 3))

    def on_msg(self, topic, m, now):
        P = self.P
        if topic == '/course/stage':
            self.stage = m.data
        elif topic == '/camera/pitch_trim':
            self.g.H = self.g.trimmed_H(m.data)
            self.g.pitch_trim_deg = m.data
        elif topic == '/fork/side' and m.data:
            self.core.on_fork(m.data, self.s)
        elif topic == '/yolo/fixed_obstacle' and m.data:
            self.core.on_yolo(self.s)
        elif topic == '/mission/lane':
            self.lane, self.lane_t = (m.drive.speed, m.drive.steering_angle), now
        elif topic == '/drive/cmd':
            self.steer, self.cmd_v = m.drive.steering_angle, max(0.0, m.drive.speed)
        elif topic == '/lane/target':
            self.target, self.target_t = m.data, now
        elif topic == '/lane/path':
            self.path = np.array([[q.pose.position.x, q.pose.position.y] for q in m.poses]).reshape(-1, 2)
            self.path_t = now
        elif topic == '/scan':
            if P.get('use_lidar', False):
                self.scan = scan_to_points(
                    np.array(m.ranges), m.angle_min, m.angle_increment, P.get('lidar_x', 0.26),
                    P.get('lidar_yaw', np.pi), P.get('lidar_flip', False), P.get('lidar_range_min', 0.05),
                    P.get('lidar_range_max', 3.0),
                    (P.get('body_x_min', -0.10), P.get('body_x_max', 0.34), P.get('body_half_width', 0.12)))
                self.scan_t = now
        elif topic == '/yolo/detections':
            lidar_ok = P.get('use_lidar', False) and now - self.scan_t < P.get('lidar_timeout', 0.25)
            max_range = P.get('cam_max_range', 2.0)
            fp = boxes_to_footprints(m.data, P.get('obstacle_class', OBSTACLE_IDX), self.g.width, self.g.height,
                                     self.g, P.get('cam_min_conf', 0.3), max_range * (2.0 if lidar_ok else 1.0),
                                     box_width=P.get('box_width', 0.30),
                                     merge_ratio=P.get('merge_ratio', 0.0))
            if lidar_ok and len(fp):
                fp, matched = lidar_refine(fp, self.scan, cam_x=0.33, gap=P.get('lidar_gap', 0.08),
                                     min_points=P.get('lidar_min_points', 3),
                                     bearing_margin=P.get('lidar_bearing_margin', 0.04),
                                     min_ratio=P.get('lidar_min_ratio', 0.35), max_ratio=P.get('lidar_max_ratio', 1.3))
                keep = np.hypot(fp[:, 0], 0.5 * (fp[:, 1] + fp[:, 2])) < max_range
                fp, matched = fp[keep], matched[keep]
                self.lidar_obs = fp[matched]
            else:
                self.lidar_obs = np.zeros((0, 3))
            self.cam = filter_far(fp, P.get('cam_near_range', 0.0), P.get('far_max_steer', 0.2), self.steer)
            self.cam_t = now

    def tick(self, now, show):
        P, core = self.P, self.core
        dt = 1.0 / RATE
        self.v_est += (self.cmd_v * P.get('cmd_scale', 0.9) - self.v_est) * min(1.0, dt / 0.3)
        self.s += self.v_est * dt
        timeout = P.get('lane_timeout', 0.5)
        lane_ok = self.lane is not None and now - self.lane_t < timeout
        cam_fresh = now - self.cam_t < P.get('cam_timeout', 0.3)
        cam = self.cam if cam_fresh else np.zeros((0, 3))
        self.cam = np.zeros((0, 3))
        t_fresh = now - self.target_t < timeout and self.target_t > self.change_t
        t_new = t_fresh and self.target_t != self.last_target_t
        self.last_target_t = self.target_t
        T = self.target
        valid = T is not None and T[T_VALID] > 0.5
        lat = float(T[T_LAT]) if t_fresh and valid else None
        heading = float(T[T_HEADING]) if lat is not None else None
        p_fresh = (self.path is not None and len(self.path) and self.path_t > self.change_t
                   and now - self.path_t < timeout)
        th = P.get('dashed_threshold', 0.3)
        v, change = core.step(
            self.s, T is not None and T[T_LEFT_DASHED] > th, T is not None and T[T_RIGHT_DASHED] > th,
            self.lane[0] if lane_ok else 0.0, self.stage < 0 or self.stage in P.get('stages', [6, 7]),
            course_known=self.stage in P.get('course_known_stages', [6]), cam_obs=cam, lat=lat, heading=heading,
            lane_ok=lane_ok, steer=self.steer,
            left_tracked=t_fresh and valid and T[T_LEFT] > 0.5, right_tracked=t_fresh and valid and T[T_RIGHT] > 0.5,
            center=self.stage in P.get('center_stages', [6]), lane_path=self.path if p_fresh else None,
            camera_fresh=cam_fresh, target_new=t_new, now=now,
            change_confirm_sec=(P.get('change_confirm_sec', 0.0)
                                if self.stage in P.get('center_stages', [6]) else 0.0),
            fork_zone=self.stage in P.get('fork_commit_stages', [7]), lidar_obs=self.lidar_obs if cam_fresh else None)
        i = core.info
        line = (core.state, core.reason, i.get('lane_idx'), i.get('left'), i.get('right'), str(i.get('rejected')))
        if show and (line != self.last_line or change):
            blocked = i.get('blocked')
            lanes = {k: round(g, 2) if g is not None else None for k, g in (i.get('lane_obs') or {}).items()}
            print(f'{now:6.2f} {core.state:8s} {core.reason:20s} 차로={i.get("lane_idx")} '
                  f'L={i.get("left")} R={i.get("right")} 앞막힘={None if blocked is None else round(blocked, 2)} '
                  f'차로별={lanes} 탈락={i.get("rejected")} v={v} change={change}')
            if self.debug:
                if core.lane_ref is not None:
                    xs = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
                    print('       차로 기준선 y@x', dict(zip(xs.tolist(), np.round(np.interp(xs, *core.lane_ref), 2).tolist())))
                print('       장애물 [xmin,xmax,ymin,ymax]', np.round(core.map.bounds(), 2).tolist())
        self.last_line = line
        if change:
            self.change_t = now
        return change


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    bag, t_from, t_to = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    P = load_params(sys.argv[4:])
    L = yaml.safe_load(open(LANE_YAML))['/**']['ros__parameters']
    ground = GroundModel(int(L.get('image_width', 640)), int(L.get('image_height', 480)), L.get('calib_file', ''),
                         float(L.get('cam_x', 0.33)), 0.0, float(L.get('cam_h', 0.115)),
                         float(L.get('pitch_deg', 40.0)), float(L.get('hfov_deg', 100.0)),
                         float(L.get('pitch_trim_deg', 0.0)))
    rp = Replay(P, ground, debug=os.environ.get('DEBUG') == '1')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in TOPICS if t in types]))
    t0 = reader.get_metadata().starting_time.nanoseconds
    next_tick = None
    while reader.has_next():
        topic, data, t = reader.read_next()
        now = (t - t0) / 1e9
        if now > t_to:
            break
        rp.on_msg(topic, deserialize_message(data, get_message(types[topic])), now)
        next_tick = now if next_tick is None else next_tick
        while now >= next_tick:
            # 시작 전에도 step 을 돌려 상태(경계·차로 번호·장애물 지도)를 쌓고, 출력만 t_from 부터
            if rp.tick(next_tick, show=next_tick >= t_from) and next_tick >= t_from:
                print('첫 차선 변경 → 재생 끝 (이후는 open-loop 이라 실제와 다름)')
                return
            next_tick += 1.0 / RATE


if __name__ == '__main__':
    main()
