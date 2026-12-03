import math
from pathlib import Path

import yaml

from autorace_map.core import (Progress, TrackMap, camera_disagrees, corner_offset,
                               corner_speed_cap, lost_steer)


def square_track():
    # 직선 2 m → 오른쪽 R0.5 90° → 직선 1 m
    return TrackMap(['straight', 'right', 'straight'], [2.0, 0.5, 1.0], [0, 90, 0])


def test_track_geometry():
    t = square_track()
    assert abs(t.length - (3.0 + 0.5 * math.pi / 2)) < 1e-9
    assert t.kappa(1.0) == 0.0 and abs(t.kappa(2.2) + 2.0) < 1e-9   # 오른쪽 = 음수
    s0, s1, k = t.next_corner(0.0)
    assert s0 == 2.0 and abs(s1 - (2.0 + 0.5 * math.pi / 2)) < 1e-9 and k < 0


def test_config_map_matches_drawing_lap():
    config_path = Path(__file__).resolve().parents[1] / 'config' / 'map.yaml'
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))['map_node']['ros__parameters']
    t = TrackMap(cfg['seg_kind'], cfg['seg_value'], cfg['seg_angle'])
    assert 30.0 < t.length < 34.0                       # 출발 → 주차 끝 약 32 m
    assert all(0 < s < t.length for s in cfg['line_s'])
    assert cfg['line_s'] == sorted(cfg['line_s'])
    assert len(cfg['line_s']) == len(cfg['line_name'])
    assert sum(1 for k in cfg['seg_kind'] if k == 'right') == 4   # 시계방향 코너 4개
    assert cfg['corner_slow'] and cfg['corner_steer'] and not cfg['lost_follow']
    for start, _, curvature in [segment for segment in t.segs if segment[2]][:2]:
        assert t.kappa(start - 0.001) == 0.0
        assert t.kappa(start) == curvature == -1.6
        assert math.isclose(corner_speed_cap(t, start, cfg['corner_a_lat'],
                                             cfg['corner_decel'], cfg['corner_slow_dist']), 0.5)


def test_progress_resync_and_scale():
    p = Progress([1.0, 3.0], ['A', 'B'], encoder_scale=1.0)
    p.update_encoder(0.0)
    # 엔코더가 실제보다 10% 크게 잰다 (실제 x → 엔코더 1.1 x)
    real = 0.0
    out = []
    while real < 3.5:
        p.update_encoder(1.1 * real)
        d = [ls - real for ls in (1.0, 3.0) if 0.06 < ls - real < 1.2]
        r = p.observe_line(min(d) if d else -1.0)
        if r:
            out.append(r)
        real += 0.01
    names = [r['name'] for r in out if r['matched']]
    assert names == ['A', 'B']
    assert abs(out[-1]['ratio'] - 1.1) < 0.03          # 배율 1.1 로 계산됨
    assert abs(p.s() - real) < 0.1                     # 선에서 다시 맞춰서 위치 오차 작음
    assert abs(p.scale_summary()[0] - 1.1) < 0.03


def test_confidence_decays_without_lines():
    p = Progress([100.0], conf_full=2.0, conf_zero=4.0)
    p.update_encoder(0.0)
    p.update_encoder(1.0)
    assert p.confidence() == 1.0
    p.update_encoder(3.0)
    assert abs(p.confidence() - 0.5) < 1e-9
    p.update_encoder(5.0)
    assert p.confidence() == 0.0


def test_corner_speed_cap_only_near_corner():
    t = square_track()
    assert corner_speed_cap(t, 0.0, 1.0, 1.5, 1.0) == math.inf          # 코너 2 m 앞 → 제한 없음
    v_c = math.sqrt(1.0 * 0.5)
    assert abs(corner_speed_cap(t, 2.1, 1.0, 1.5, 1.0) - v_c) < 1e-9     # 코너 안
    assert corner_speed_cap(t, 1.5, 1.0, 1.5, 1.0) > v_c                 # 코너 0.5 m 앞은 조금 여유


def test_corner_offset_out_in_out():
    t = square_track()                                  # 오른쪽 커브 → 바깥 = 왼쪽(+)
    assert corner_offset(t, 0.5, 0.08, 0.8, 0.5) == 0.0
    assert corner_offset(t, 1.9, 0.08, 0.8, 0.5) > 0          # 코너 전: 바깥
    mid = 2.0 + 0.5 * math.pi / 4
    assert abs(corner_offset(t, mid, 0.08, 0.8, 0.5) + 0.08) < 1e-9   # 코너 가운데: 안쪽
    assert corner_offset(t, 2.0 + 0.5 * math.pi / 2 - 0.01, 0.08, 0.8, 0.5) > 0.07   # 나갈 때: 바깥


def test_lost_steer_and_camera_check():
    t = square_track()
    assert lost_steer(t, 0.0, 0.3, 0.26) == 0.0
    assert lost_steer(t, 1.9, 0.3, 0.26) < 0                  # 곧 오른쪽 코너 → 오른쪽 조향
    assert not camera_disagrees(t, 0.0, 0.1, 0.3, 0.3, 1.0)   # 직선에서 거의 직선
    assert camera_disagrees(t, 0.0, 2.0, 0.3, 0.3, 1.0)       # 직선인데 카메라는 급한 왼쪽
    assert not camera_disagrees(t, 1.9, -2.0, 0.3, 0.3, 1.0)  # 코너 진입: 오른쪽 급커브 OK
