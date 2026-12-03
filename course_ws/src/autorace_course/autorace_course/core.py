"""코스 구간 추적 (ROS 무관).

교수님 규칙의 구간 번호를 그대로 stage 로 쓴다 (트랙은 출발 → 주차 한 방향, 순서 고정).

   1 출발          2 서행(마름모)     3 자유 속도       4 서행(지그재그)   5 횡단보도(3초 정지)
   6 장애물(박스)   7 갈림길 A/B       8 라바콘          9 서행(마름모)     10 신호등 정지·출발
  11 주차          12 완료

미션 노드가 내는 이벤트로 다음 구간으로 넘어간다 (앞으로만). 이벤트를 놓쳐도 멈추지 않게
몇몇 이벤트는 한두 구간 건너뛰기를 허용하고, 구간마다 최대 주행 거리(fallback)를 둔다.
단 4·5번(서행 → 횡단보도 정지)은 건너뛰지 않는다: 다음 구간 장애물이 먼저 보여도
횡단보도 정지·대기(crosswalk_done) 전에는 6번으로 확정하지 않는다 (12-03 진단 2절).
횡단보도를 끝내 못 찾으면 거리 fallback 으로만 넘어간다 (서행 제한은 slow_ws 가 따로 유지).
각 미션은 /course/stage 를 보고 자기 구간에서만 동작한다 → 출발선 체커를 횡단보도로 보거나,
5번/10번 횡단보도를 헷갈리거나, 장애물 박스를 콘으로 보는 오작동을 막는다.
"""

START, SLOW_A, FREE, SLOW_B, CROSSWALK, OBSTACLE, FORK, CONE, SLOW_C, SIGNAL, PARKING, DONE = \
    range(1, 13)

NAMES = {
    START: '1 출발', SLOW_A: '2 서행', FREE: '3 자유속도', SLOW_B: '4 서행', CROSSWALK: '5 횡단보도',
    OBSTACLE: '6 장애물', FORK: '7 갈림길', CONE: '8 라바콘', SLOW_C: '9 서행', SIGNAL: '10 신호등',
    PARKING: '11 주차', DONE: '12 완료',
}

# (이벤트, 허용되는 현재 stage 들, 다음 stage)
TRANSITIONS = (
    ('slow_on', (START, SLOW_A), SLOW_A),
    ('slow_off', (SLOW_A,), FREE),
    ('slow_on', (FREE, SLOW_B), SLOW_B),
    ('crosswalk_on', (FREE, SLOW_B, CROSSWALK), CROSSWALK),
    ('crosswalk_done', (CROSSWALK,), OBSTACLE),
    ('objavoid_on', (OBSTACLE,), OBSTACLE),
    ('fork_sign', (OBSTACLE, FORK), FORK),
    ('cone_on', (OBSTACLE, FORK, CONE), CONE),
    ('slow_on', (CONE, SLOW_C), SLOW_C),   # 갈림길(7)에서 바로 9로 건너뛰지 않음 (12-03 190733)
    ('signal_on', (CONE, SLOW_C, SIGNAL), SIGNAL),
    ('signal_done', (SIGNAL,), PARKING),
    ('parked', (SIGNAL, PARKING), DONE),
)


class Course:

    def __init__(self, start_stage=START, max_dist=None):
        """max_dist: {stage: m} 그 stage 에서 이 거리를 넘게 달리면 다음 stage 로 (0/없음 = 무제한)."""
        self.stage = start_stage
        self.max_dist = dict(max_dist or {})
        self.enter_s = None
        self.reason = 'start'

    def set(self, stage, s=None, reason='manual'):
        changed = stage != self.stage
        self.stage = stage
        self.enter_s = s
        self.reason = reason
        return changed

    def event(self, name, s=None):
        """반환: stage 가 바뀌었으면 True."""
        for ev, allowed, nxt in TRANSITIONS:
            if ev == name and self.stage in allowed and nxt >= self.stage:
                if nxt == self.stage:
                    return False
                return self.set(nxt, s, name)
        return False

    def update_distance(self, s):
        """거리 fallback. 반환: stage 가 바뀌었으면 True."""
        if self.enter_s is None:
            self.enter_s = s
            return False
        limit = self.max_dist.get(self.stage, 0.0)
        if limit and s - self.enter_s > limit and self.stage < DONE:
            return self.set(self.stage + 1, s, f'fallback {limit:.1f} m')
        return False


def stage_allowed(stage, allowed):
    """미션 노드 공용: stage 를 모르면(코스 노드 없음, -1) 항상 허용 → 미션 단독 시험 가능."""
    return stage < 0 or not allowed or stage in allowed
