"""서행 구간 상태기계 (ROS 무관). 교수님 규칙 2·4·9번.

규칙: "라인(흰 선) 진입 시부터 3초 내에 진입 속도 대비 50% 로 감속".
→ 선을 넘기 전에 미리 줄이면 심사위원이 감속을 못 본다. **앞바퀴가 흰 선을 넘는 순간** 그때 속도를
  기억(v_entry)하고 바로 v_entry * ratio 로 줄인다.

IDLE ─(마름모/서행 글씨/표지/지그재그 보임)→ ARMED ─(앞바퀴가 흰 선 통과)→ SLOW ─(끝 조건)→ IDLE

- 흰 선 위치: lane_node 의 horizontal_line 거리를 엔코더 거리 s 로 기억 (가까우면 카메라에서 사라지므로)
- 마름모는 선 바로 뒤(도면 약 10 cm)에 있다 → 마름모 앞 match_window 안의 선만 서행 시작선으로 인정.
  선을 끝내 못 보면 '마름모 위치 - line_to_marker' 에서 시작
- 끝 조건
    'line'    (2번): 다음 흰 선(3번 자유 속도 시작선)을 넘으면 끝
    'handoff' (4·9번): 정지 미션(5번 횡단보도 / 10번 신호등)이 끝날 때까지 서행 유지
                       → /course/stage 가 end_stage 이상이 되면 끝. 코스 정보가 없으면 거리로.
"""

IDLE, ARMED, SLOW = 'IDLE', 'ARMED', 'SLOW'


def handoff_end_stage(trigger_stage):
    """서행 시작 때의 stage → 서행을 끝낼 stage (None = 거리로만)."""
    if 3 <= trigger_stage <= 5:
        return 6     # 4번 서행 → 5번 횡단보도 출발 후
    if 7 <= trigger_stage <= 10:
        return 11    # 9번 서행 → 10번 신호등 출발 후
    return None


class SlowMission:

    def __init__(self, ratio=0.45, max_speed=0.45, min_speed=0.15, line_to_marker=0.10,
                 match_window=0.6, arm_distance=2.5, until_line_min=0.6, until_line_max=3.0,
                 handoff_max=4.0, min_measure=0.03, max_measure=1.2):
        self.ratio = ratio
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.line_to_marker = line_to_marker
        self.match_window = match_window
        self.arm_distance = arm_distance
        self.until_line_min = until_line_min
        self.until_line_max = until_line_max
        self.handoff_max = handoff_max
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

    def _start(self, s, v_lane, v_meas, stage, reason):
        self.state = SLOW
        self.trigger_s = s
        self.v_entry = v_meas if v_meas > 0.05 else v_lane
        self.target = max(self.min_speed, min(self.v_entry * self.ratio, self.max_speed))
        if stage >= 0:
            self.mode = 'line' if stage <= 2 else 'handoff'
        else:
            self.mode = 'line' if self.zone_count == 0 else 'handoff'
        self.end_stage = handoff_end_stage(stage) if self.mode == 'handoff' else None
        self.reason = reason

    def _end(self):
        self.state = IDLE
        self.zone_count += 1
        self.marker_s = None
        self.arm_s = None

    # ----- 메인 -----
    def step(self, s, v_lane, v_meas=0.0, marker_dist=-1.0, line_dist=-1.0, cue=False,
             stage=-1, arm_allowed=True):
        """marker_dist: 마름모 거리 (앞바퀴 기준, 없으면 <0). cue: 서행 글씨/표지/지그재그 보임.
        반환: 명령 속도 (None = 비활성)."""
        self._observe_line(s, line_dist)
        seen = self._observe_marker(s, marker_dist)

        if self.state == IDLE:
            if arm_allowed and (seen or cue):
                self.state = ARMED
                self.arm_s = s
            else:
                return None

        if self.state == ARMED:
            if seen or cue:
                self.arm_s = s
            if not arm_allowed or s - self.arm_s > self.arm_distance:
                self.state = IDLE
                self.marker_s = None
                return None
            c = self.crossed
            if c is not None and (self.marker_s is None or
                                  self.marker_s - self.match_window <= c <= self.marker_s + 0.05):
                self._start(s, v_lane, v_meas, stage, 'line')
            elif self.marker_s is not None and s >= self.marker_s - self.line_to_marker:
                self._start(s, v_lane, v_meas, stage, 'marker')   # 선을 못 봄
            else:
                return None

        # SLOW
        run = s - self.trigger_s
        if self.mode == 'line':
            if (self.crossed is not None and run >= self.until_line_min) or run > self.until_line_max:
                self._end()
                return None
        else:
            if (self.end_stage is not None and stage >= self.end_stage) or run > self.handoff_max:
                self._end()
                return None
        if v_lane <= 0.0:
            return 0.0
        return min(self.target, v_lane)
