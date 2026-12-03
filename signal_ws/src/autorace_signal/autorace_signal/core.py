"""신호등 미션 상태기계 (ROS 무관).

WAIT ─(빨강/노랑 확인)→ APPROACH(정지선까지 감속, 초록이면 취소) → HOLD(초록 기다림) ─(초록)→ PASS → DONE
정지선이 아직 안 보이면 approach_speed 로 다가간다. 정지선은 lane_node 의 횡단보도/정지선 거리.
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


class SignalMission:
    """교수님 규칙 9·10번: 9번 서행 → 신호등 앞 정지선 5 cm 이내 **항상** 정지 → 초록이면 출발 (5초 이내).

    WAIT ─(정지선 접근 line_trigger, 또는 빨강/노랑 확인)→ APPROACH(정지선까지 감속)
         → HOLD(완전 정지, 초록 기다림) ─(초록 & min_stop_sec 정지)→ PASS → DONE
    always_stop=False 면 예전처럼 다가가는 중 초록이면 그냥 통과.
    """
    WAIT, APPROACH, HOLD, PASS, DONE = 'WAIT', 'APPROACH', 'HOLD', 'PASS', 'DONE'
    RED, YELLOW, GREEN = 0, 1, 2

    def __init__(self, stop: StopAtLine, approach_speed=0.35, signal_timeout=1.0,
                 green_confirm=2, pass_distance=1.0, stop_speed=0.02, max_count=1,
                 blind_stop_sec=4.0, always_stop=True, min_stop_sec=0.5, trigger_dist=1.0,
                 min_trigger=0.15):
        self.stop = stop
        self.approach_speed = approach_speed
        self.signal_timeout = signal_timeout
        self.green_confirm = green_confirm
        self.pass_distance = pass_distance
        self.stop_speed = stop_speed
        self.max_count = max_count
        self.blind_stop_sec = blind_stop_sec
        self.always_stop = always_stop
        self.min_stop_sec = min_stop_sec
        self.trigger_dist = trigger_dist
        self.min_trigger = min_trigger
        self.state = self.WAIT
        self.count = 0
        self.signal = None
        self.signal_t = -1e9
        self.green_n = 0
        self.pass_until = None
        self.approach_t = None
        self.stopped_at = None

    def on_signal(self, code, t):
        self.signal = code
        self.signal_t = t
        self.green_n = self.green_n + 1 if code == self.GREEN else 0

    def green(self, t):
        return t - self.signal_t < self.signal_timeout and self.green_n >= self.green_confirm

    def step(self, t, s, v_meas, line_dist, v_lane, allowed=True, line_trigger=False,
             red_trigger=True):
        """line_trigger: 정지선이 trigger_dist 안에 보이면 시작 (코스상 신호등 구간).
        red_trigger: 빨강/노랑을 보면 정지선이 멀어도 시작 (코스 정보 없을 때).
        반환: 명령 속도 (None = 비활성)."""
        fresh = t - self.signal_t < self.signal_timeout
        if self.state == self.WAIT:
            can = allowed and (self.max_count <= 0 or self.count < self.max_count)
            red = red_trigger and fresh and self.signal in (self.RED, self.YELLOW)
            near = line_trigger and self.min_trigger <= line_dist <= self.trigger_dist
            if can and (red or near):
                self.state = self.APPROACH
                self.stop.reset()
                self.approach_t = t
            else:
                return None
        if self.state == self.APPROACH:
            if not self.always_stop and self.green(t):
                self.state = self.WAIT  # 다가가는 중 초록 → 그냥 통과
                return None
            self.stop.observe(line_dist, s)
            if self.stop.target_s is None:
                # 정지선을 아직 못 봄: 천천히 접근, 너무 오래 못 보면 그 자리 정지
                if self.blind_stop_sec > 0 and t - self.approach_t > self.blind_stop_sec:
                    v = 0.0
                else:
                    return min(v_lane, self.approach_speed)
            else:
                v = self.stop.speed(s, v_lane)
            if v == 0.0 and abs(v_meas) < self.stop_speed:
                self.state = self.HOLD
                self.stopped_at = t
            return v
        if self.state == self.HOLD:
            if abs(v_meas) >= self.stop_speed:
                self.stopped_at = t   # 아직 밀리는 중
            if self.green(t) and t - self.stopped_at >= self.min_stop_sec:
                self.state = self.PASS
                self.count += 1
                self.pass_until = s + self.pass_distance
                return None
            return 0.0
        if self.state == self.PASS:
            if s >= self.pass_until:
                self.state = self.DONE if 0 < self.max_count <= self.count else self.WAIT
            return None
        return None
