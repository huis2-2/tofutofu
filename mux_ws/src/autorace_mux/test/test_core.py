from autorace_mux.core import Arbiter


def test_priority_and_timeout():
    a = Arbiter(timeout=0.25)
    a.receive('lane', 1.0, 0.1, 0.0)
    a.receive('slow', 0.4, 0.1, 0.0)
    assert a.select(0.1)[0] == 'slow'
    a.receive('lane', 1.0, 0.1, 0.3)
    assert a.select(0.4) == ('lane', 1.0, 0.1)
    a.receive('crosswalk', 0.0, 0.1, 0.4)
    assert a.select(0.45)[0:2] == ('crosswalk', 0.0)
    assert a.select(0.45, disabled={'crosswalk'})[0] == 'lane'
    assert a.select(1.0)[0] == 'none'


def test_speed_cap_limits_any_source_and_expires():
    a = Arbiter(timeout=0.25)
    a.receive('objavoid', 0.5, 0.1, 0.0)
    a.set_cap(0.25, 0.0)
    assert a.select(0.1)[1] == 0.25          # 운전 소스와 상관없이 상한
    a.receive('objavoid', 0.5, 0.1, 0.4)
    assert a.select(0.4)[1] == 0.5           # 상한 메시지가 끊기면 해제
    a.set_cap(0.25, 0.4)
    a.receive('objavoid', 0.1, 0.1, 0.4)
    assert a.select(0.4)[1] == 0.1           # 낮은 명령은 그대로
    a.set_cap(-1.0, 0.4)
    a.receive('objavoid', 0.5, 0.1, 0.4)
    assert a.select(0.4)[1] == 0.5
