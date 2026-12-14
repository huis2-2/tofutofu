"""T자 주차 (교수님 규칙 11번). ROS 무관.

트랙: 마지막 직선(가운데 줄 차로, 동쪽으로 진행) 오른쪽에 주차 구역 2줄 x 3칸 (도면 칸 500 x 600).
목표 = '주차' 글씨가 있는 **윗줄 가운데 칸**. 그 칸의 왼쪽·오른쪽 칸과 바로 아래 칸에는
투명 박스(parking_obstacle)가 있다 → 3면이 막힌 칸에 전면으로 들어가 선을 밟지 않고 선다.

차로를 따라가며 오른쪽에 처음 보이는 주차선 = 구역 시작 가장자리 (grid_s).
가운데 칸 중심 = grid_s + slot_index * slot_width.

기하 (차로 중앙 기준 깊이 = 오른쪽으로 들어간 거리):
  - 오른쪽 최대 조향 원호(반지름 R)로 90도 돌면 뒷바퀴 축이 R - pre_shift 만큼 깊어진다.
  - 그래서 회전 전에 차로 왼쪽으로 pre_shift 만큼 붙는다 (/lane/offset).
  - 칸 깊이 안에 차 전체(뒷바퀴 축 - car_rear ~ + car_front)가 들어가야 한다.
    R = 0.613, pre_shift 0.12, car_front 0.33 이면 앞 끝 깊이 0.82 < 칸 끝 0.85 (여유 3 cm).
    → car_front / car_rear 실측 필수. 여유가 없으면 후면 주차(후진)가 필요하다 (geometry() 경고).

동작 (엔코더 거리 s, 뒷바퀴 원점):
  ARMED   : 신호등 통과(코스 11번) 또는 P 표지 → approach_speed 로 lane 추종 + 왼쪽으로 pre_shift,
            주차선 거리로 grid_s 추정
  APPROACH: 뒷바퀴가 turn_s = 칸중심 - R + turn_offset 에 오면
  TURN    : 오른쪽 최대 조향으로 원호 (R * pi/2 * turn_scale) 전진 → 90도 회전
  ENTER   : 직진 enter_distance (음수 설정이면 기하로 자동 계산, 0 이하면 생략)
  PARKED  : 정지 유지 (주행 끝)

가로선 기준 (12-09 실측, ref_to_slot > 0 이면 우선 사용):
  주차 구역 옆 가로선(HORIZONTAL, /lane/target T_STOP)에서 칸 중심 = 앞으로 ref_to_slot(1.15 m),
  차로 중앙에서 오른쪽으로 slot_lateral(0.60 m). 가로선을 못 보면 위의 주차선(grid_s) 방식으로.
"""

import math


class Parking:
    IDLE, ARMED, APPROACH, TURN, ENTER, PARKED = 'IDLE', 'ARMED', 'APPROACH', 'TURN', 'ENTER', 'PARKED'

    def __init__(self, wheelbase=0.26, slot_width=0.52, slot_index=1.5, turn_radius=0.613,
                 turn_offset=0.0, turn_scale=1.0, enter_distance=-1.0, approach_speed=0.3,
                 maneuver_speed=0.25, max_steer=0.401, side=-1, min_measure=0.05, max_measure=1.2,
                 arm_timeout_dist=6.0, pre_shift=0.12, lane_to_slot=0.27, slot_depth=0.58,
                 car_front=0.33, car_rear=0.08, depth_margin=0.02,
                 ref_to_slot=0.0, slot_lateral=0.0, line_min_after_arm=0.0, line_replace=True):
        self.L = wheelbase
        self.slot_width = slot_width
        self.slot_index = slot_index
        self.R = turn_radius
        self.turn_offset = turn_offset
        self.turn_scale = turn_scale
        self.approach_speed = approach_speed
        self.maneuver_speed = maneuver_speed
        self.max_steer = max_steer
        self.side = side  # -1 오른쪽 주차
        self.min_measure = min_measure
        self.max_measure = max_measure
        self.arm_timeout_dist = arm_timeout_dist
        self.pre_shift = pre_shift
        self.lane_to_slot = lane_to_slot
        self.slot_depth = slot_depth
        self.car_front = car_front
        self.car_rear = car_rear
        self.depth_margin = depth_margin
        self.ref_to_slot = ref_to_slot     # 가로선 → 칸 중심 (앞으로, m). 0 = 안 씀
        self.slot_lateral = slot_lateral   # 차로 중앙 → 칸 중심 (오른쪽으로, m). 0 = lane_to_slot + slot_depth/2
        self.line_s = None                 # 가로선 위치 s (뒷바퀴 기준)
        # 시작(ARMED) 지점에서 이 거리 안의 가로선은 무시: 신호등 횡단보도 끝 선 (12-09 bag 234818: 시작 0.66 m 뒤 선을
        # 주차 옆 가로선으로 잡아 2 m 일찍 회전. 진짜 선은 시작 2.7 m 뒤)
        self.line_min_after_arm = line_min_after_arm
        self.line_replace = line_replace
        self.geo = self.geometry()
        self.enter_distance = self.geo['enter_auto'] if enter_distance < 0 else enter_distance
        self.state = self.IDLE
        self.grid_s = None   # 구역 시작 가장자리의 s (뒷바퀴 기준)
        self.mark_s = None
        self.arm_s = None
        self.lines = []      # 진단: 지금까지 본 주차선 위치 s (뒷바퀴 기준, 가까운 것끼리 묶음)

    def geometry(self):
        """차로 중앙 기준 깊이 계산 (m). ok=False 면 칸 안에 못 들어감 → 실측/후진 주차 검토."""
        d_turn = self.R - self.pre_shift                       # 회전 후 뒷바퀴 축 깊이
        if self.slot_lateral > 0:
            slot_near = self.slot_lateral - 0.5 * self.slot_depth
            slot_far = self.slot_lateral + 0.5 * self.slot_depth
        else:
            slot_near = self.lane_to_slot
            slot_far = self.lane_to_slot + self.slot_depth
        center = 0.5 * (slot_near + slot_far)
        want = center - 0.5 * (self.car_front - self.car_rear)  # 차 중심이 칸 중심에 오는 축 깊이
        enter = max(0.0, want - d_turn)
        axle = d_turn + enter
        front, rear = axle + self.car_front, axle - self.car_rear
        ok = front <= slot_far - self.depth_margin and rear >= slot_near + self.depth_margin
        return {'turn_depth': d_turn, 'enter_auto': enter, 'front': front, 'rear': rear,
                'slot_near': slot_near, 'slot_far': slot_far,
                'front_margin': slot_far - front, 'rear_margin': rear - slot_near, 'ok': ok}

    def arm(self, s):
        if self.state == self.IDLE:
            self.state = self.ARMED
            self.arm_s = s

    on_sign = arm

    def shifting(self):
        """지금 /lane/offset 으로 왼쪽에 붙어야 하는지."""
        return self.state in (self.ARMED, self.APPROACH)

    def observe(self, s, parking_dist):
        """parking_dist: 앞바퀴→주차선(오른쪽) 가장 가까운 거리."""
        if parking_dist is None or not (self.min_measure <= parking_dist <= self.max_measure):
            return
        est = s + parking_dist + self.L  # 뒷바퀴 기준 위치로
        self._record_line(est)
        if self.grid_s is None:
            self.grid_s = est
        else:
            # 가장 가까운 선이 구역 시작이므로, 더 앞쪽 값(다음 칸 선)으로 끌려가지 않게 작은 쪽 우선
            self.grid_s = min(self.grid_s, est) if est < self.grid_s + 0.1 else self.grid_s

    def observe_stop(self, s, stop_dist):
        """stop_dist: 앞바퀴 → 가로선 거리 (lane T_STOP, 없으면 음수). ARMED(신호등 통과 뒤)부터만 씀.
        앞쪽에 새 가로선이 보이면(지금 기억과 0.3 m 넘게 다르고 더 앞) 그것으로 바꾼다 → 마지막으로 본 가로선.
        회전 시작 뒤에는 고정."""
        if self.ref_to_slot <= 0 or self.state in (self.IDLE, self.TURN, self.ENTER, self.PARKED):
            return   # ARMED 전(신호등 앞)에 본 선은 안 씀: bag 234303 9번 서행 시작선을 기준으로 잡아 신호등 앞에서 바로 회전
        if stop_dist is None or not (self.min_measure <= stop_dist <= self.max_measure):
            return
        est = s + stop_dist + self.L
        if self.arm_s is not None and est < self.arm_s + self.line_min_after_arm:
            return
        if self.line_s is None or (self.line_replace and est > self.line_s + 0.3):
            # 12-10 bag 003359: 앞의 다른 가로선(주차칸 선 등)으로 두 번 바뀌어 회전점이 2.5 m 밀림 → 라인 지나쳐 주차.
            # 신호 뒤 line_min_after_arm 안의 선은 이미 버리므로 처음 잡은 선을 고정 (line_replace false)
            self.line_s = est
        elif abs(est - self.line_s) <= 0.3:
            self.line_s += 0.3 * (est - self.line_s)

    def slot_center_s(self):
        """칸 중심 s (뒷바퀴 기준). 가로선 기준이 있으면 그것, 없으면 주차선 기준, 둘 다 없으면 None."""
        if self.ref_to_slot > 0 and self.line_s is not None:
            return self.line_s + self.ref_to_slot
        if self.grid_s is not None:
            return self.grid_s + self.slot_index * self.slot_width
        return None

    def _record_line(self, est, merge=0.08):
        for i, ls in enumerate(self.lines):
            if abs(est - ls) < merge:
                self.lines[i] += 0.3 * (est - ls)
                return
        self.lines.append(est)
        self.lines.sort()

    def line_report(self):
        """진단 문자열: 본 선들의 위치와 간격. 간격이 slot_width 의 2배쯤이면 선 하나를 놓친 것."""
        if not self.lines:
            return '주차선 못 봄'
        gaps = [b - a for a, b in zip(self.lines, self.lines[1:])]
        g = ', '.join(f'{x:.2f}' for x in gaps)
        return (f'주차선 {len(self.lines)}개 (첫 선 {self.lines[0]:.2f}, 간격 [{g}], '
                f'칸 폭 {self.slot_width:.2f})')

    def turn_s(self):
        return self.slot_center_s() - self.R + self.turn_offset

    def step(self, s, parking_dist, lane_steer, v_lane):
        """반환: (speed, steer) 또는 None (비활성 → lane)."""
        if self.state == self.IDLE:
            return None
        if self.state == self.ARMED:
            self.observe(s, parking_dist)
            if self.slot_center_s() is not None:
                self.state = self.APPROACH
            elif s - self.arm_s > self.arm_timeout_dist:
                self.state = self.IDLE  # 오검출
                return None
            else:
                return min(v_lane, self.approach_speed), lane_steer
        if self.state == self.APPROACH:
            if self.grid_s is not None and s < self.grid_s - 0.3:
                self.observe(s, parking_dist)
            if s >= self.turn_s():
                self.state = self.TURN
                self.mark_s = s
            else:
                return min(v_lane, self.approach_speed), lane_steer
        if self.state == self.TURN:
            arc = self.R * math.pi / 2.0 * self.turn_scale
            if s - self.mark_s >= arc:
                self.state = self.ENTER
                self.mark_s = s
            else:
                return self.maneuver_speed, self.side * self.max_steer
        if self.state == self.ENTER:
            if s - self.mark_s >= self.enter_distance:
                self.state = self.PARKED
            else:
                return self.maneuver_speed, 0.0
        return 0.0, 0.0  # PARKED: 계속 정지
