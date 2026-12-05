"""차선 컨트롤러 회귀 테스트 (ROS 없이).

1) 폐루프: lane_sim 으로 R0.625 커브 트랙을 한 바퀴 (실제 카메라 시야·LaneEstimator·지연·언더스티어)
2) bag 재생: 12-04 실제 주행 조각(fixtures/*.npz, lane_replay.py --save 로 자름)에서 새 코드가 내는 조향

  python3 -m pytest -q tools/sim/test_lane_regression.py
"""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIX = os.path.join(HERE, 'fixtures')

pytest.importorskip('cv2')       # lane_sim 은 어안 캘리브레이션에 opencv 필요


def _sim(argv, seed):
    import lane_sim
    a = lane_sim.make_args(argv)
    cc, lp, cp = lane_sim.setup(a)
    return lane_sim.run_once(a, cc, lp, cp, seed=seed)


@pytest.mark.parametrize('argv,seed,max_over_cm,max_lat_cm', [
    (['--radius', '0.625', '--v-max', '1.0', '--understeer', '0.02'], 0, 1.0, 9.0),
    (['--radius', '0.625', '--v-max', '1.5', '--understeer', '0.02'], 1, 1.0, 9.0),
    (['--radius', '0.75', '--v-max', '1.5', '--understeer', '0.0'], 0, 1.0, 9.0),
    # 인식 잡음 2배 + 한쪽 선 자주 놓침 + 실제 속도가 명령보다 20% 빠름 (12-04 bag 처럼). 지금 0~1.5 cm 닿음
    (['--radius', '0.625', '--v-max', '1.5', '--understeer', '0.04', '--speed-gain', '1.2',
      '--drop', '0.5', '--single-drop', '0.15', '--latency', '0.09'], 2, 4.0, 25.0),
])
def test_closed_loop_lap_stays_in_lane(argv, seed, max_over_cm, max_lat_cm):
    r = _sim(argv, seed)
    assert r['result'] == 'ok', r['result']
    assert r['laps'] >= 1.0
    assert r['max_over_cm'] < max_over_cm     # 몸통 귀퉁이가 선 바깥 끝을 넘은 최대 거리
    # 앞바퀴 축 중심이 중앙선에서 벗어난 최대 거리. 점 기반 경로 + FF 0.2 로 2~7 cm (2차식·FF 끔 때는 커브에서 8 cm 안팎)
    assert r['max_lat_front_cm'] < max_lat_cm


def test_perfect_perception_never_touches_line():
    # 경로가 실제 중앙선이면 PP + 지연 보상만으로 선에 닿지도 않아야 함 (남는 실패는 인식 탓이라는 기준선)
    r = _sim(['--radius', '0.625', '--v-max', '1.5', '--understeer', '0.04', '--true-path'], 0)
    assert r['result'] == 'ok' and r['over_s'] == 0.0


def _replay(name):
    import lane_replay
    return lane_replay.replay(lane_replay.load(os.path.join(FIX, name)))


def test_bag_straight_no_weaving():
    # 12-04 bag 175851 44~49.5 초: 양쪽 선 보이는 직선 1.5~2 m/s
    rows = [r for r in _replay('run_20261204_175851_straight_lost.npz') if 44.0 <= r['t'] <= 49.5]
    st = np.degrees([r['steer'] for r in rows])
    assert len(rows) > 50 and np.max(np.abs(st)) < 4.0 and np.std(st) < 1.5


def test_bag_lost_in_curve_searches_right():
    # 같은 bag 52 초: 우커브 안쪽 선만 보이다 놓침 (조향은 거의 0) → 오른쪽으로 끝까지 꺾어 천천히 다시 찾기
    rows = _replay('run_20261204_175851_straight_lost.npz')
    lost = [r for r in rows if not r['valid'] and r['t'] > 51.5]
    assert lost and all(r['info'].get('lost_search') == -1 for r in lost)
    assert math.degrees(lost[-1]['steer']) < -20.0 and lost[-1]['speed_cmd'] <= 0.3


def test_bag_right_curve_turns_full():
    # 12-04 bag 164418 35.5~36.6 초: 바깥(왼쪽) 선만 보이는 우커브 → 오른쪽 끝까지
    rows = [r for r in _replay('run_20261204_164418_curve.npz') if 35.5 <= r['t'] <= 36.6]
    st = np.degrees([r['steer'] for r in rows])
    assert st.max() < -10.0 and np.median(st) < -20.0
