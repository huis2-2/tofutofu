"""횡단보도 정지 상태기계 (ROS 무관).

WAIT ─(횡단보도 거리 측정됨)→ APPROACH ─(목표 위치 도달 & 정지)→ HOLD ─(hold_sec)→ PASS ─(통과)→ DONE/WAIT

정지 위치: 엔코더 누적거리 s 로 '앞바퀴가 정지선(횡단보도 앞 가장자리 - stop_before)에 오는 s' 를 잡고
감속 곡선 v = sqrt(2 a d) 로 다가간다. 카메라가 가까이에서 선을 못 봐도 엔코더로 마무리한다.
"""

import math


class StopAtLine:
    """앞바퀴를 선 앞 stop_before 위치에 세우는 속도 프로파일."""

    def __init__(self, stop_before=0.05, decel=1.5, creep_speed=0.12, creep_dist=0.10,
                 tolerance=0.01, min_measure=0.03, max_measure=1.2, blend=0.4, max_rise=0.03):
        self.stop_before = stop_before
        self.decel = decel
        self.creep_speed = creep_speed
        self.creep_dist = creep_dist
        self.tolerance = tolerance
        self.min_measure = min_measure
        self.max_measure = max_measure
        self.blend = blend
        # 감속 중 목표 위치가 앞으로 갱신돼도 속도가 확 오르지 않게: 한 번 호출에 이만큼만 올림 (m/s, 0 = 제한 없음)
        self.max_rise = max_rise
        self.target_s = None
        self.v_last = None

    def reset(self):
        self.target_s = None
        self.v_last = None

    def observe(self, line_dist, s_now):
        """line_dist: 앞바퀴→선 거리 (m, 없으면 <0)."""
        if line_dist is None or not (self.min_measure <= line_dist <= self.max_measure):
            return
        est = s_now + line_dist - self.stop_before
        if self.target_s is None:
            self.target_s = est
        else:
            self.target_s += self.blend * (est - self.target_s)

    def remaining(self, s_now):
        return None if self.target_s is None else self.target_s - s_now

    def speed(self, s_now, v_lane):
        rem = self.remaining(s_now)
        if rem is None:
            return v_lane
        if rem <= self.tolerance:
            return 0.0
        v = math.sqrt(2.0 * self.decel * rem)
        if rem < self.creep_dist:
            v = max(v, self.creep_speed)
        v = min(v_lane, v)
        if self.max_rise > 0 and self.v_last is not None and v > self.v_last + self.max_rise:
            v = self.v_last + self.max_rise
        self.v_last = v
        return v


class CrosswalkMission:
    WAIT, APPROACH, HOLD, PASS, DONE = 'WAIT', 'APPROACH', 'HOLD', 'PASS', 'DONE'

    def __init__(self, stop: StopAtLine, trigger_dist=1.0, hold_sec=3.5, stop_speed=0.02,
                 pass_distance=0.8, max_count=1, signal_ignore_sec=4.0, min_trigger=0.15,
                 arrival_distance=0.05, arrival_frames=3, approach_entry_ratio=0.9,
                 target_lock_distance=0.0, approach_exponent=0.5):
        self.stop = stop
        self.trigger_dist = trigger_dist
        self.min_trigger = min_trigger
        self.hold_sec = hold_sec
        self.stop_speed = stop_speed
        self.pass_distance = pass_distance
        self.max_count = max_count
        self.signal_ignore_sec = signal_ignore_sec
        self.state = self.WAIT
        self.count = 0
        self.stopped_at = None
        self.pass_until = None
        self.last_signal_t = -1e9
        self.arrival_distance = arrival_distance
        self.arrival_frames = max(1, arrival_frames)
        self.arrival_count = 0
        self.approach_entry_ratio = max(0.0, min(1.0, approach_entry_ratio))
        self.approach_exponent = max(0.01, approach_exponent)
        self.approach_start_speed = None
        self.approach_start_distance = None
        self.target_lock_distance = target_lock_distance
        self.target_locked = False

    def _approach_speed(self, s, v_lane):
        remaining = self.stop.remaining(s)
        if remaining is not None and remaining > self.stop.tolerance and v_lane > 0.0:
            if self.approach_start_speed is None:
                self.approach_start_speed = self.approach_entry_ratio * v_lane
                self.approach_start_distance = remaining
            fraction = min(1.0, remaining / self.approach_start_distance)
            v_lane = min(v_lane, self.approach_start_speed * fraction ** self.approach_exponent)
        return self.stop.speed(s, v_lane)

    def on_signal(self, t):
        self.last_signal_t = t

    def step(self, t, s, v_meas, crosswalk_dist, v_lane, allowed=True, ignore_signal=False,
             observation_new=True):
        """v_lane: 기준 속도 (서행 중이면 서행 속도). allowed: 코스 구간상 시작 가능.
        ignore_signal: 코스상 5번 횡단보도 구간이라 신호등 검출로 시작을 막지 않음.
        반환: 명령 속도 (None = 이 미션 비활성, lane 에 맡김)."""
        if self.state == self.WAIT:
            near_signal = not ignore_signal and t - self.last_signal_t < self.signal_ignore_sec
            if allowed and (self.count < self.max_count or self.max_count <= 0) and not near_signal \
                    and self.min_trigger <= crosswalk_dist <= self.trigger_dist:
                self.state = self.APPROACH
                self.stop.reset()
                self.approach_start_speed = None
                self.approach_start_distance = None
                self.target_locked = False
            else:
                return None
        if self.state == self.APPROACH:
            remaining = self.stop.remaining(s)
            if (remaining is not None and self.target_lock_distance > 0
                    and remaining <= self.target_lock_distance):
                self.target_locked = True
            if observation_new and not self.target_locked:
                self.stop.observe(crosswalk_dist, s)
            v = self._approach_speed(s, v_lane)
            remaining = self.stop.remaining(s)
            if (remaining is not None and self.target_lock_distance > 0
                    and remaining <= self.target_lock_distance):
                self.target_locked = True
            at_target = (remaining is not None and remaining <= self.stop.tolerance
                         and (self.target_locked or remaining >= -self.stop.tolerance))
            stopped = math.isfinite(v_meas) and abs(v_meas) < self.stop_speed
            # 가까운 선은 감속 목표 갱신의 min_measure보다 작아도 도착 확인에 쓴다.
            # 타이머 재호출로 같은 영상 한 장을 여러 관측으로 세지 않는다.
            if self.target_locked or not stopped or not 0.0 <= crosswalk_dist <= self.arrival_distance:
                self.arrival_count = 0
            elif observation_new:
                self.arrival_count += 1
            camera_arrived = self.arrival_count >= self.arrival_frames
            if stopped and (at_target or camera_arrived):
                if camera_arrived:
                    self.stop.target_s = s  # 확인된 정차 위치를 기준으로 대기 중 밀림 감시
                self.state = self.HOLD
                self.stopped_at = t  # 완전 정지 확인 시점부터 3초 카운트
                self.arrival_count = 0
                return 0.0
            return v
        if self.state == self.HOLD:
            if self.stop.remaining(s) > self.stop.tolerance:
                self.state = self.APPROACH
                return self._approach_speed(s, v_lane)
            if not math.isfinite(v_meas) or abs(v_meas) >= self.stop_speed:
                self.stopped_at = t  # 아직 밀리는 중이면 다시 셈
            if t - self.stopped_at >= self.hold_sec:
                self.state = self.PASS
                self.count += 1
                self.pass_until = s + self.pass_distance
                return None
            return 0.0
        if self.state == self.PASS:
            if s >= self.pass_until:
                self.state = self.DONE if 0 < self.max_count <= self.count else self.WAIT
            return None
        return None  # DONE
