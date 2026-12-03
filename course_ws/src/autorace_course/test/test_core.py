from autorace_course.core import (CONE, CROSSWALK, DONE, FORK, FREE, OBSTACLE, PARKING,
                                  SIGNAL, SLOW_A, SLOW_B, SLOW_C, START, Course, stage_allowed)


def test_full_lap_in_order():
    c = Course()
    assert c.stage == START
    for ev, want in [('slow_on', SLOW_A), ('slow_off', FREE), ('slow_on', SLOW_B),
                     ('crosswalk_on', CROSSWALK), ('crosswalk_done', OBSTACLE),
                     ('objavoid_on', OBSTACLE), ('fork_sign', FORK), ('cone_on', CONE),
                     ('slow_on', SLOW_C), ('signal_on', SIGNAL), ('signal_done', PARKING),
                     ('parked', DONE)]:
        c.event(ev, 0.0)
        assert c.stage == want, ev


def test_out_of_order_events_ignored():
    c = Course()
    assert not c.event('signal_done')
    assert not c.event('cone_on')
    assert c.stage == START
    c.set(OBSTACLE)
    assert not c.event('slow_on')      # 장애물 구간에서 서행 이벤트는 무시
    assert c.stage == OBSTACLE


def test_obstacle_does_not_skip_crosswalk():
    c = Course()
    c.set(SLOW_B)
    assert not c.event('objavoid_on')   # 장애물이 먼저 보여도 횡단보도 정지 전에는 6번 확정 X
    assert c.stage == SLOW_B
    c.set(CROSSWALK)
    assert not c.event('objavoid_on')
    assert not c.event('fork_sign')
    assert c.stage == CROSSWALK
    c.event('crosswalk_done')
    assert c.stage == OBSTACLE


def test_crosswalk_requires_completion_even_after_distance_jump():
    c = Course(max_dist={CROSSWALK: 3.0})
    c.set(CROSSWALK, 0.0)
    assert not c.update_distance(300.0)
    assert c.stage == CROSSWALK
    assert c.event('crosswalk_done')
    assert c.stage == OBSTACLE


def test_start_waits_for_recognition_even_with_legacy_distance_limit():
    c = Course(max_dist={START: 3.0})
    c.update_distance(0.0)
    assert not c.update_distance(2.0)
    assert not c.update_distance(300.0)
    assert c.stage == START
    assert c.event('free_sign')
    assert c.stage == FREE


def test_crosswalk_can_recover_missed_early_slow_cues():
    for stage in (START, SLOW_A, FREE, SLOW_B):
        c = Course(start_stage=stage)
        assert c.event('crosswalk_on')
        assert c.stage == CROSSWALK
        assert not c.event('free_sign')
        assert not c.event('fork_sign')
        assert not c.event('cone_on')


def test_stage_allowed():
    assert stage_allowed(-1, [5])
    assert stage_allowed(5, [5, 6])
    assert not stage_allowed(4, [5, 6])
