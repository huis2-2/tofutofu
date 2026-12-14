"""장애물 회피 미션 코어 (ROS 무관). 상태 IDLE → RUN → DONE.

IDLE: 카메라가 trigger_dist 안에서 fixed_obstacle 을 보면 (armed 일 때) 그 순간 도로 좌표를 고정하고 RUN.
RUN : 스캔마다 LiDAR+카메라 퓨전으로 박스를 추적 → 필요할 때만 재계획 → PD 로 추종. 안전 정지 조건은 속도 0 을 계속 낸다.
DONE: 지나간 뒤 앞에 박스가 없고 차로 중심에 정렬되면 명령 발행을 멈춘다 (차선 노드가 이어받음).
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .controller import Controller
from .planner import PlanParams, Planner, body_gaps
from .pose import Pose, wrap
from .road import Road
from .tracker import ObstacleTracker

IDLE, RUN, DONE = 'IDLE', 'RUN', 'DONE'


@dataclass
class Result:
    speed: float = None          # None = 명령 안 냄 (차선 노드가 주행)
    steer: float = 0.0
    state: str = IDLE
    reason: str = ''
    info: dict = field(default_factory=dict)


class AvoidV3:
    def __init__(self, wheelbase=0.26, v_max=0.30, v_min=0.12, curve_slow=0.5, accel=0.5, decel=0.8,
                 trigger_dist=1.8, entry_lane_idx=2, lane_width=0.62, half_width=0.93,
                 car_front=0.26, car_half=0.11, emergency_x0=0.34, emergency_extra=0.06, emergency_t=0.35,
                 emergency_points=3, emergency_known_margin=0.08, scan_timeout=0.4, replan_dev=0.12, replan_min_remaining=1.2,
                 replan_interval=0.3, refresh_interval=1.0, exit_distance=0.8, align_lat=0.06, align_psi=0.12,
                 verified_margin=0.12, slow_gap=0.06, ctrl=None, plan_params=None, tracker=None, pose=None):
        self.L = wheelbase
        self.v_max, self.v_min, self.curve_slow = v_max, v_min, curve_slow
        self.accel, self.decel = accel, decel
        self.trigger_dist = trigger_dist
        self.entry_lane_idx = entry_lane_idx
        self.lane_width, self.half_width = lane_width, half_width
        self.car_front, self.car_half = car_front, car_half
        self.emergency_x0, self.emergency_extra, self.emergency_t = emergency_x0, emergency_extra, emergency_t
        self.emergency_points = emergency_points
        self.emergency_known_margin = emergency_known_margin
        self.scan_timeout = scan_timeout
        self.replan_dev, self.replan_min_remaining = replan_dev, replan_min_remaining
        self.replan_interval, self.refresh_interval = replan_interval, refresh_interval
        self.exit_distance, self.align_lat, self.align_psi = exit_distance, align_lat, align_psi
        self.verified_margin = verified_margin
        self.slow_gap = slow_gap
        pp = plan_params or PlanParams(car_front=car_front, car_half=car_half, half_width=half_width,
                                       lane_width=lane_width)
        self.planner = Planner(pp)
        # 엄격한 계획이 없을 때만 쓰는 완화판 (간격·방향·곡률 한계를 조금 풀고 서행). 그래도 없으면 정지.
        self.relaxed_planner = Planner(replace(pp, margin=0.012, comfort=0.06, heading_max=1.1,
                                               kappa_max=min(2.2, pp.kappa_max * 1.35)))
        self.ctrl = ctrl or Controller(wheelbase)
        self.tracker = tracker or ObstacleTracker(road_half=half_width, car_front=car_front)
        self.pose = pose or Pose(wheelbase)
        self.reset()

    def reset(self):
        self.state = IDLE
        self.road = None
        self.plan = None
        self.tracker.reset()
        self.ctrl.reset(0.0)
        self.v_cmd = 0.0
        self.last_plan_t = -1e9
        self.last_version = -1
        self.last_t = None
        self.last_scan_t = -1e9
        self.last_box_s = None
        self.start_s = 0.0
        self.aligned_since = None
        self.done_s = None
        self.reason = ''
        self.replans = 0
        self.stops = 0
        self.relaxed = False

    # ----- 외부 -----
    def release(self):
        """구간 밖 / 라바콘 양보 등으로 미션을 끝낸다."""
        self.state = IDLE
        self.road = None
        self.plan = None
        self.reason = ''

    def _armed_trigger(self, cam_foot):
        if cam_foot is None or not len(cam_foot):
            return False
        cf = np.asarray(cam_foot, np.float64).reshape(-1, 3)
        return bool(np.any((cf[:, 0] - self.car_front < self.trigger_dist) & (cf[:, 0] > 0.0)))

    def _activate(self, now, lane, steer_cmd):
        idx = lane.get('lane_idx') or self.entry_lane_idx
        self.road = Road(self.pose_xyz, idx, lane.get('lat') or 0.0, lane.get('heading') or 0.0,
                         self.lane_width, self.half_width)
        self.tracker.reset()
        self.plan = None
        self.ctrl.reset(steer_cmd)
        self.v_cmd = max(0.0, self.pose.v)
        self.last_version = -1
        self.last_plan_t = -1e9
        self.last_box_s = None
        self.start_s = 0.0
        self.aligned_since = None
        self.state = RUN
        self.reason = 'start'

    # ----- 메인 -----
    def step(self, now, pts_v, scan_t, cam_foot, armed, lane, steer_cmd, allowed=True, yield_to_others=False):
        """pts_v: 차량 좌표 LiDAR 점 (N,2) (가장 최근 스캔), scan_t: 그 스캔을 받은 시각.
        cam_foot: 카메라 바닥 자국 (M,3) 또는 None(카메라 끊김). lane: {'lane_idx','lat','heading'} (없으면 None 값).
        반환 Result."""
        self.pose_xyz = (self.pose.x, self.pose.y, self.pose.yaw)
        dt = 0.03 if self.last_t is None else min(0.2, max(1e-3, now - self.last_t))
        self.last_t = now
        if not allowed or yield_to_others:
            if self.state != IDLE:
                self.release()
            return Result(None, 0.0, IDLE, 'stage' if not allowed else 'yield')
        if self.state == DONE:
            if self.road is not None and self.road.car_state(self.pose_xyz)[0] - self.done_s > 2.0:
                self.release()
            return Result(None, 0.0, DONE, 'done')
        if self.state == IDLE:
            if armed and self._armed_trigger(cam_foot):
                self._activate(now, lane, steer_cmd)
            else:
                return Result(None, 0.0, IDLE, 'watch')
        return self._run(now, dt, pts_v, scan_t, cam_foot, lane)

    def _emergency(self, pts_v):
        v = max(0.0, self.pose.v)
        pts = np.asarray(pts_v, np.float64).reshape(-1, 2)
        if not len(pts):
            return False
        x0 = self.emergency_x0
        m = ((pts[:, 0] > x0) & (pts[:, 0] < x0 + self.emergency_extra + self.emergency_t * v)
             & (np.abs(pts[:, 1]) < self.car_half + 0.01))
        if int(m.sum()) < self.emergency_points:
            return False
        # 이미 추적 중인 박스의 점은 계획기가 간격을 책임진다 (옆을 스치며 지나갈 때 비상정지로 굳지 않게).
        # 비상정지는 추적에 없는 (새로·갑자기 나타난) 물체용 마지막 방어선.
        if self.road is not None and self.tracker.tracks:
            r = self.road.vehicle_to_road(pts[m], self.pose_xyz)
            known = np.zeros(len(r), bool)
            k = self.emergency_known_margin
            for t in self.tracker.tracks:
                known |= ((r[:, 0] > t.s0 - k) & (r[:, 0] < t.s1 + k) & (r[:, 1] > t.d0 - k) & (r[:, 1] < t.d1 + k))
            return int((~known).sum()) >= self.emergency_points
        return True

    def _run(self, now, dt, pts_v, scan_t, cam_foot, lane):
        road, tr = self.road, self.tracker
        scan_fresh = now - scan_t < self.scan_timeout
        new_scan = scan_t > self.last_scan_t
        if new_scan:
            self.last_scan_t = scan_t
        tr.update(now, pts_v, self.pose_xyz, road, cam_foot if cam_foot is not None else None,
                  scan_fresh=scan_fresh and new_scan)
        car_s, car_d, car_psi = road.car_state(self.pose_xyz)
        boxes = tr.boxes()
        info = {'s': car_s, 'd': car_d, 'psi': car_psi, 'boxes': len(boxes), 'passed': tr.passed_count}
        if boxes:
            self.last_box_s = max(b[1] for b in boxes)
        elif tr.passed_count and self.last_box_s is None:
            self.last_box_s = car_s
        # 안전 정지
        if not scan_fresh:
            return self._stop('scan_stale', info)
        if self._emergency(pts_v):
            self.stops += 1
            return self._stop('emergency', info)
        # 재계획 판단
        need = None
        plan = self.plan
        if plan is None:
            need = 'no_path'
        elif not self.planner.path_ok(plan, car_s, boxes):
            need = 'blocked'
        else:
            i = self.ctrl.nearest(plan, car_s, car_d)
            if abs(car_d - float(plan.d[i])) > self.replan_dev:
                need = 'deviation'
            elif plan.s_end - car_s < self.replan_min_remaining:
                need = 'extend'
            elif tr.version != self.last_version:
                need = 'new_obstacle'
            elif now - self.last_plan_t > self.refresh_interval and not plan.complete:
                need = 'incomplete'
        hard = need in ('no_path', 'blocked', 'deviation')
        if need and (hard or now - self.last_plan_t >= self.replan_interval):
            # 시작 곡률은 마지막 조향 명령에서 (yaw_rate / 속도는 저속에서 잡음이 커서 계획이 깨진다)
            # 서 있을 때(v<0.05)는 0: 조향을 꺾은 채 멈춰 있으면 그 곡률로 계획이 깨져 못 움직이는 교착이 생긴다
            kappa0 = 0.0
            if self.pose.v >= 0.05:
                kappa0 = float(np.clip(math.tan(self.ctrl.prev) / self.L, -1.6, 1.6))
            new = self.planner.plan(car_s, car_d, car_psi, kappa0, boxes, None if hard else plan)
            relaxed = False
            if new is None and boxes:
                new = self.relaxed_planner.plan(car_s, car_d, car_psi, kappa0, boxes, None)
                relaxed = new is not None
            self.relaxed = relaxed
            self.last_plan_t = now
            self.last_version = tr.version
            self.replans += 1
            self.plan = new
            plan = new
            info['replan'] = need
            if new is None:
                return self._stop('no_path', info)
        if plan is None:
            return self._stop('no_path', info)
        v_pose = max(0.0, self.pose.v)
        steer = self.ctrl.steer(plan, car_s, car_d, car_psi, v_pose, dt)
        speed = self._speed(plan, car_s, boxes, dt)
        info.update(self.ctrl.info)
        info['plan_end'] = plan.s_end
        info['complete'] = plan.complete
        info['relaxed'] = self.relaxed
        # DONE 판정
        done = self._check_done(car_s, car_d, car_psi, boxes, now)
        if done:
            self.state = DONE
            self.done_s = car_s
            self.reason = 'done'
            return Result(None, steer, DONE, 'done', info)
        self.reason = ('run' if plan.complete else 'partial') + ('+relaxed' if self.relaxed else '')
        return Result(speed, steer, RUN, self.reason, info)

    def _stop(self, reason, info):
        self.v_cmd = 0.0
        self.reason = reason
        return Result(0.0, self.ctrl.prev, RUN, reason, info)

    def _speed(self, plan, car_s, boxes, dt):
        v = self.v_max
        i0 = int(np.searchsorted(plan.s, car_s))
        window = plan.kappa[i0:i0 + int(0.5 / 0.05) + 1]
        if len(window):
            k = float(np.abs(window).max())
            v *= 1.0 - self.curve_slow * min(1.0, k / 1.6)
        remaining = plan.s_end - car_s
        if self.relaxed:
            v = min(v, self.v_min)
        if not plan.complete:
            v = min(v, math.sqrt(max(0.0, 2.0 * self.decel * (remaining - self.verified_margin))))
        if boxes:                       # 앞 0.6 m 경로에서 차체가 박스에 이만큼 가까우면 서행
            m = (plan.s >= car_s) & (plan.s <= car_s + 0.6)
            if m.any():
                gaps = body_gaps(plan.s[m], plan.d[m], plan.psi[m], boxes, self.planner.p)
                if gaps.size and float(gaps.min()) < self.slow_gap:
                    v = min(v, self.v_min)
        v = max(0.0, v)
        if plan.complete or v > 0:
            v = max(v, min(self.v_min, self.v_max)) if remaining > 0.3 else v
        step = (self.accel if v > self.v_cmd else self.decel) * dt
        self.v_cmd = float(np.clip(v, self.v_cmd - step, self.v_cmd + step))
        return self.v_cmd

    def _check_done(self, car_s, car_d, car_psi, boxes, now):
        if boxes:
            self.aligned_since = None
            return False
        if self.last_box_s is None:     # 박스를 한 번도 확정 못 함: 트리거 거리 + exit 만큼 가도 없으면 끝
            if car_s - self.start_s < self.trigger_dist + self.exit_distance:
                return False
        elif car_s - self.last_box_s < self.exit_distance:
            return False
        nearest = min((-self.lane_width, 0.0, self.lane_width), key=lambda c: abs(car_d - c))
        if abs(car_d - nearest) < self.align_lat and abs(car_psi) < self.align_psi:
            if self.aligned_since is None:
                self.aligned_since = now
            return now - self.aligned_since > 0.3
        self.aligned_since = None
        return False
