"""서행 구간 상태기계 (ROS 무관). 교수님 규칙 2·4·9번.

규칙: "라인(흰 선) 진입 시부터 3초 내에 진입 속도 대비 50% 로 감속".
→ 선을 넘기 전에 미리 줄이면 심사위원이 감속을 못 본다. **앞바퀴가 흰 선을 넘는 순간** 그때 속도를
  기억(v_entry)하고 바로 v_entry * ratio 로 줄인다.

IDLE ─(마름모/서행 글씨/표지/지그재그 보임)→ ARMED ─(앞바퀴가 흰 선 통과)→ SLOW ─(끝 조건)→ IDLE
지그재그 선이 (몇 프레임 연속) 보이면 흰 선을 못 봐도 바로 SLOW. 앞에 흰 선이 잡혀 있으면 그 선을 넘을 때 시작

- 흰 선 위치: lane_node 의 horizontal_line 거리를 엔코더 거리 s 로 기억 (가까우면 카메라에서 사라지므로)
- 마름모는 선 바로 뒤(도면 약 10 cm)에 있다 → 마름모 앞 match_window 안의 선만 서행 시작선으로 인정.
  선을 끝내 못 보면 '마름모 위치 - line_to_marker' 에서 시작
- 끝 조건
    'line'    (2번): 다음 흰 선(3번 자유 속도 시작선)을 넘으면 끝
    'handoff' (4·9번): 정지 미션(5번 횡단보도 / 10번 신호등)이 끝날 때까지 서행 유지
                       → 그 미션이 정지·대기를 마치고 PASS 가 된 것을 확인해야 끝
                         (12-03 진단: stage 숫자나 장애물 검출, 거리 초과만으로 풀리면 횡단보도 앞에서 다시 빨라짐)
                       - 거리(handoff_max)를 넘어도 제한 유지 + 경고만.
                         handoff_stop 을 넘도록 정지 미션을 못 만나면 그 자리에 정지(제어된 정지)
                       - 수동 복구 시에만 abort_handoff()로 대기를 취소한다.
"""

IDLE, ARMED, SLOW = 'IDLE', 'ARMED', 'SLOW'


def handoff_end_stage(trigger_stage):
    """서행 시작 때의 stage → 정지 미션이 끝나면 들어가는 stage (None = 모름)."""
    if 3 <= trigger_stage <= 5:
        return 6     # 4번 서행 → 5번 횡단보도 출발 후
    if 7 <= trigger_stage <= 10:
        return 11    # 9번 서행 → 10번 신호등 출발 후
    return None


def handoff_mission(end_stage):
    """서행을 끝낼 정지 미션 이름. None = 코스를 몰라서 어느 쪽이든."""
    return {6: 'crosswalk', 11: 'signal'}.get(end_stage)


class SlowMission:

    def __init__(self, ratio=0.45, max_speed=0.45, min_speed=0.15, line_to_marker=0.10,
                 match_window=0.6, arm_distance=2.5, until_line_min=0.6, until_line_max=3.0,
                 handoff_max=4.0, handoff_stop=0.0, min_measure=0.03, max_measure=1.2,
                 speed_offset=0.0, max_entry_ratio=0.0, floor_speed=0.0):
        self.ratio = ratio
        # 서행 목표 상한 = 진입 속도 × 이 값 (0 = 끔). speed_offset·min_speed 로 올린 목표가 진입 속도보다 커지면
        # 감속이 안 보인다 (12-09 bag 131343 17.94 초: 진입 0.42 → 목표 0.49). 규칙 50% 를 넘지 않게 마지막에 자름
        self.max_entry_ratio = max_entry_ratio
        # max_entry_ratio 로 자른 뒤에도 지킬 최저 목표 (0 = 끔). 진입이 0.33 m/s 면 50% = 0.17 → 가다 서다 반복
        # (12-09 bag 133146 4번 서행: 0.07~0.32 m/s, 2번 서행 4.8 m 에 16 초)
        self.floor_speed = floor_speed
        self.speed_offset = speed_offset
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.line_to_marker = line_to_marker
        self.match_window = match_window
        self.arm_distance = arm_distance
        self.until_line_min = until_line_min
        self.until_line_max = until_line_max
        self.free_pending = False   # NO SPEED LIMIT 표지를 봤다 → 다음 흰 선을 넘을 때 서행 끝 (표지가 선보다 멀리서 먼저 보임)
        self.handoff_max = handoff_max
        self.handoff_stop = handoff_stop
        self.min_measure = min_measure
        self.max_measure = max_measure
        self.state = IDLE
        self.zone_count = 0
        self.next_line = None      # 앞에 있는 가장 가까운 흰 선의 s
        self.crossed = None        # 이번 step 에서 넘은 선의 s
        self.marker_s = None
        self.arm_s = None
        self.trigger_s = None
        self.mode = None
        self.end_stage = None
        self.target = 0.0
        self.v_entry = 0.0
        self.reason = ''
        self.trigger_stage = -1
        self.mission = None        # 기다리는 정지 미션 ('crosswalk' / 'signal' / None = 아무거나)
        self.done_base = {}        # 서행 시작 때의 정지 미션 완료 횟수 (지난 완료를 다시 쓰지 않게)
        self.end_reason = ''       # 마지막 종료 이유 (진단용)
        self.warn = ''             # 서행 중 경고 (distance_limit / controlled_stop)

    # ----- 관측 -----
    def _observe_line(self, s, line_dist):
        self.crossed = None
        if self.next_line is not None and s >= self.next_line:
            self.crossed = self.next_line
            self.next_line = None
        if line_dist is None or not (self.min_measure <= line_dist <= self.max_measure):
            return
        est = s + line_dist
        if self.next_line is None:
            self.next_line = est
        elif abs(est - self.next_line) < 0.15:
            self.next_line += 0.4 * (est - self.next_line)
        elif est < self.next_line:
            self.next_line = est   # 더 가까운 선

    def _observe_marker(self, s, marker_dist):
        if marker_dist is None or not (0.0 <= marker_dist <= self.max_measure):
            return False
        est = s + marker_dist
        if self.marker_s is None or abs(est - self.marker_s) > 0.5:
            self.marker_s = est
        else:
            self.marker_s += 0.4 * (est - self.marker_s)
        return True

    def _start(self, s, v_lane, v_meas, stage, reason, done):
        self.state = SLOW
        self.free_pending = False
        self.trigger_s = s
        self.trigger_stage = stage
        self.v_entry = v_meas if v_meas > 0.05 else v_lane
        self.target = max(self.min_speed, min(self.v_entry * self.ratio + self.speed_offset, self.max_speed))
        if self.max_entry_ratio > 0 and self.v_entry > 0:
            self.target = min(self.target, self.v_entry * self.max_entry_ratio)
        self.target = max(self.target, self.floor_speed)
        if stage >= 0:
            self.mode = 'line' if stage <= 2 else 'handoff'
        else:
            self.mode = 'line' if self.zone_count == 0 else 'handoff'
        self.end_stage = handoff_end_stage(stage) if self.mode == 'handoff' else None
        self.mission = handoff_mission(self.end_stage)
        self.done_base = dict(done or {})
        self.reason = reason
        self.end_reason = ''
        self.warn = ''

    def _end(self, why):
        self.state = IDLE
        self.zone_count += 1
        self.marker_s = None
        self.arm_s = None
        self.end_reason = why

    def _mission_done(self, done):
        """서행 시작 뒤에 기다리던 정지 미션이 PASS 까지 갔는지."""
        done = done or {}
        names = (self.mission,) if self.mission else tuple(done)
        return any(done.get(n, 0) > self.done_base.get(n, 0) for n in names)

    def abort_handoff(self):
        if self.state == SLOW and self.mode == 'handoff':
            self._end('operator_abort')

    def on_free_sign(self):
        """확인된 no_speed_limit 표지는 첫 서행만 해제한다."""
        if self.state in (ARMED, SLOW) and self.zone_count == 0:
            if self.state == ARMED:
                self._end('free_sign')
            elif self.mode == 'line':
                self.free_pending = True   # 표지는 선보다 먼저 보인다. 선을 넘을 때까지 서행 유지

    def on_crosswalk(self, done):
        """첫 서행 해제 단서를 놓쳤으면 횡단보도 완료를 새 종료 조건으로 쓴다."""
        if self.state == SLOW and self.mode == 'line':
            self.mode = 'handoff'
            self.end_stage = 6
            self.mission = 'crosswalk'
            self.done_base = dict(done)

    def run(self, s):
        return 0.0 if self.trigger_s is None else s - self.trigger_s

    # ----- 메인 -----
    def step(self, s, v_lane, v_meas=0.0, marker_dist=-1.0, line_dist=-1.0, cue=False,
             stage=-1, arm_allowed=True, done=None, zigzag=False):
        """marker_dist: 마름모 거리 (앞바퀴 기준, 없으면 <0). cue: 서행 글씨/표지/지그재그 보임.
        zigzag: 지그재그 선이 확실히 보임 → 앞에 잡힌 흰 선이 없으면 흰 선 없이 바로 서행 시작.
        done: {'crosswalk': n, 'signal': m} 정지 미션이 정지·대기를 마치고 PASS 로 간 누적 횟수.
        반환: 명령 속도 (None = 비활성)."""
        self._observe_line(s, line_dist)
        seen = self._observe_marker(s, marker_dist)

        if self.state == IDLE:
            if arm_allowed and (seen or cue or zigzag):
                self.state = ARMED
                self.arm_s = s
            else:
                return None

        if self.state == ARMED:
            if seen or cue or zigzag:
                self.arm_s = s
            if not arm_allowed or s - self.arm_s > self.arm_distance:
                self.state = IDLE
                self.marker_s = None
                return None
            c = self.crossed
            if c is not None and (self.marker_s is None or
                                  self.marker_s - self.match_window <= c <= self.marker_s + 0.05):
                self._start(s, v_lane, v_meas, stage, 'line', done)
            elif self.marker_s is not None and s >= self.marker_s - self.line_to_marker:
                self._start(s, v_lane, v_meas, stage, 'marker', done)   # 선을 못 봄
            elif zigzag and self.next_line is None:
                self._start(s, v_lane, v_meas, stage, 'zigzag', done)   # 흰 선 없이 지그재그만
            else:
                return None

        # SLOW
        run = s - self.trigger_s
        if self.mode == 'line':
            if self.crossed is not None and (run >= self.until_line_min or self.free_pending):
                self._end('next_line')
                return None
            if self.free_pending and run >= self.until_line_max:
                self._end('free_sign')   # 선을 끝내 못 봤어도 표지를 봤고 충분히 왔으면 끝
                return None
        else:
            if self._mission_done(done):
                self._end('mission_complete')
                return None
            if run > self.handoff_max and not self.warn:
                self.warn = 'distance_limit'  # 제한은 유지, 경고만
            if self.handoff_stop > 0 and run > self.handoff_stop:
                self.warn = 'controlled_stop'
                return 0.0
        if v_lane <= 0.0:
            return 0.0
        return min(self.target, v_lane)
