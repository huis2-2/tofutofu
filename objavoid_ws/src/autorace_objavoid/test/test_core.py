import numpy as np

from autorace_objavoid.core import (DASHED, SOLID, UNKNOWN, Boundary, ForkVote, ObjAvoid, ObstacleMap, change_steer,
                                    filter_far, fork_sign_steer, lidar_refine,
                                    boxes_to_footprints)


def test_fork_sign_steering_passes_on_selected_side_only_with_clear_sweep():
    clear = np.array([[0.60, 0.65]])
    blocked = np.array([[0.45, 0.0]])
    geometry = (0.26, 0.26, 0.08, 0.17)
    assert fork_sign_steer(-1, 0.50, clear, *geometry) < 0.0
    assert fork_sign_steer(1, 0.50, clear, *geometry) > 0.0
    assert fork_sign_steer(-1, 0.28, clear, *geometry) < 0.0
    assert fork_sign_steer(-1, 0.16, clear, *geometry) == 0.0
    assert fork_sign_steer(-1, 0.50, blocked, *geometry) is None
    assert fork_sign_steer(-1, 0.50, None, *geometry) is None


def test_sign_approach_creeps_only_if_the_immediate_sweep_is_clear():
    geometry = (0.26, 0.26, 0.08, 0.17)
    distant = np.array([[0.50, 0.0]])
    nearby = np.array([[0.30, 0.0]])
    assert fork_sign_steer(-1, 0.16, distant, *geometry) is None
    assert fork_sign_steer(-1, 0.16, distant, *geometry, horizon=0.12) == 0.0
    assert fork_sign_steer(-1, 0.16, nearby, *geometry, horizon=0.12) is None


def obs(x, y, half=0.12):
    """카메라 바닥 자국 [x, y_right, y_left]."""
    return [x, y - half, y + half]


def cam(*items):
    return np.array([obs(*i) for i in items]).reshape(-1, 3)


def test_short_merge_path_requires_scan_and_checks_current_box_geometry():
    oa = ObjAvoid()
    assert not oa._short_path_clear(0.0, cam())
    oa.scan_points = np.array([[oa.front + 0.10, 0.60]])
    assert oa._short_path_clear(0.0, cam((oa.front + 0.08, 0.40)))
    assert not oa._short_path_clear(0.0, cam((oa.front + 0.08, 0.0)))
    oa.scan_points = np.array([[oa.front + 0.10, 0.0]])
    assert not oa._short_path_clear(0.0, cam())


def run(oa, s, cam_obs, left=True, right=True, v_lane=1.0, **kw):
    """카메라 장애물은 min_hits 번 봐야 쓰므로 같은 위치에서 두 번 넣는다."""
    oa.step(s, left, right, v_lane, cam_obs=cam_obs, **kw)
    return oa.step(s, left, right, v_lane, cam_obs=cam_obs, **kw)


def test_camera_obstacle_changes_to_free_dashed_side():
    oa = ObjAvoid(prefer=1)
    v, change = run(oa, 0.0, cam((1.25, 0.0), (0.9, 0.5)), course_known=True)  # 앞, 왼쪽 막힘 → 오른쪽
    assert change == -1 and v == 0.5
    assert oa.state == oa.CHANGING
    v, change = oa.step(0.1, True, True, 1.0, cam_obs=cam(), course_known=True)
    assert change == 0  # 변경 중


def test_clear_camera_frame_allows_normal_driving():
    oa = ObjAvoid()
    v, change = run(oa, 0.0, cam(), course_known=True)
    assert v is None and change == 0


def test_stops_for_close_camera_box():
    oa = ObjAvoid()
    v, _ = run(oa, 0.0, cam((0.26 + 0.15, 0.0)), course_known=True)
    assert v == 0.0 and oa.reason == 'obstacle_close'


def test_no_change_over_solid():
    oa = ObjAvoid()
    v, change = run(oa, 0.0, cam((0.6, 0.0)), left=False, right=False, course_known=True)
    assert change == 0 and v is not None and v <= 0.25
    rej = oa.info['rejected']
    assert rej[0] == 'blocked 0.34' and rej[1] == SOLID and rej[-1] == SOLID


def test_unknown_boundary_uses_recent_state():
    oa = ObjAvoid()
    oa.step(0.0, True, True, 1.0, cam_obs=cam(), course_known=True)   # 점선 확인
    # 0.3 m 뒤 경계 인식 실패 (가림) → 직전 점선 상태로 변경 가능
    v, change = run(oa, 0.3, cam((1.25, 0.0)), left=False, right=False, left_tracked=False,
                    right_tracked=False, course_known=True)
    assert change == 1


def test_unknown_boundary_without_history_does_not_cross():
    oa = ObjAvoid()
    v, change = run(oa, 0.0, cam((0.8, 0.0)), left=False, right=False, left_tracked=False,
                    right_tracked=False, course_known=True)
    assert change == 0
    assert oa.info['rejected'][1] == UNKNOWN


def test_lane_speed_zero_is_reported():
    oa = ObjAvoid()
    v, change = run(oa, 0.0, cam((1.25, 0.0)), v_lane=0.0, course_known=True)
    assert change == 1 and v == 0.0 and oa.info.get('lane_zero')


def test_yield_to_cone():
    oa = ObjAvoid()
    run(oa, 0.0, cam((0.8, 0.0)), course_known=True)
    assert oa.step(0.1, True, True, 1.0, cam_obs=cam(), cone_active=True) == (None, 0)
    assert oa.state == oa.IDLE


def test_camera_map_blocks_change_toward_previously_seen_side_box():
    oa = ObjAvoid()
    oa.map.add(cam((0.60, 0.5)))
    oa.map.add(cam((0.60, 0.5)))
    oa.map.move(0.50, 0.0)
    v, change = run(oa, 0.0, cam((1.25, 0.0)), course_known=True)
    assert change == -1


def test_obstacle_map_remembers_passing_obstacle():
    m = ObstacleMap(min_hits=1)
    m.add(cam((0.6, 0.5)))
    m.move(0.5, 0.0)
    v = m.vehicle()
    assert np.allclose(v[0], [0.1, 0.38, 0.62], atol=1e-6)


def test_boundary_hold():
    b = Boundary(hold=0.5)
    b.update(0.0, True, True)
    b.update(0.3, False, False)
    assert b.get(0.3) == DASHED
    assert b.get(0.6) == UNKNOWN


def test_footprints_from_boxes():
    class Flat:
        def image_to_ground(self, uv):
            uv = np.asarray(uv)
            return np.column_stack([2.0 - uv[:, 1] / 480 * 1.5, (320 - uv[:, 0]) / 640])
    dets = [8, 0.9, 0.4, 0.3, 0.6, 0.6, 7, 0.9, 0, 0, 0.1, 0.1]   # fixed_obstacle + cone
    fp = boxes_to_footprints(dets, 8, 640, 480, Flat())
    assert fp.shape == (1, 3)
    assert abs(fp[0, 0] - 1.1) < 1e-6 and fp[0, 1] < 0 < fp[0, 2]


def test_stops_without_camera_feed():
    oa = ObjAvoid()
    oa.on_yolo(0.0)
    v, change = oa.step(0.0, True, True, 1.0)
    assert (v, change) == (0.0, 0)
    assert oa.reason == 'camera_stale'


def test_fork_moves_to_outer_lane_on_sign_side():
    oa = ObjAvoid()
    oa.on_fork(+1, 0.0)                       # A → 왼쪽
    v, change = oa.step(0.0, True, True, 1.0, course_known=True, cam_obs=cam())
    assert v > 0 and change == 1
    v, change = oa.step(0.3, True, True, 1.0, course_known=True, cam_obs=cam())
    assert change == 0                        # cooldown
    v, change = oa.step(1.0, False, True, 1.0, course_known=True, cam_obs=cam())
    assert change == 0                        # 왼쪽이 실선 = 바깥 차선 도착


def test_blocked_prefers_fork_side():
    oa = ObjAvoid(prefer=1)
    oa.on_fork(-1, 0.0)                       # B → 오른쪽
    c = cam((0.8, 0.0))
    _, first = oa.step(0.0, True, True, 1.0, cam_obs=c, course_known=True)
    _, second = oa.step(0.0, True, True, 1.0, cam_obs=c, course_known=True)
    assert first == -1 and second == 0        # 한 번만, 갈림길 방향으로


def test_not_allowed_outside_stage():
    oa = ObjAvoid(require_yolo=False)
    assert oa.step(0.0, True, True, 1.0, allowed=False) == (None, 0)


def test_slow_change_is_not_cut_by_time():
    # 느려도 조금씩 진행하면 시간으로 끊지 않는다 (예전 4 초 한도 → bag 141020 와리가리)
    oa = ObjAvoid()
    run(oa, 0, cam((1.4, 0)), course_known=True)
    for i in range(1, 21):
        oa.step(0.03*i, True, True, 1, cam_obs=cam(), lat=0.4)
    assert not oa.info.get('cancel_change') and oa.state == oa.CHANGING


def _three_lane():
    return ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12,
                    obstacle_map=ObstacleMap(0.26, box_depth=0.2), prefer=1)


def test_lane_frame_sees_own_lane_box_when_car_is_angled():
    # 차가 차선보다 왼쪽을 향함 → 차선 경로가 오른쪽으로 휨. 1.3 m 앞 경로 y = -0.35 위의 박스는 내 차로
    path = np.array([[x, -0.27 * x] for x in np.linspace(0.45, 1.5, 12)])
    box_on_lane = cam((1.3, -0.35))
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, lane_frame=False)
    run(oa, 0.0, box_on_lane, course_known=True, lane_path=path)
    assert oa.info['blocked'] is None          # 예전: 차 앞 직선 띠로는 옆 차로로 보임
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12)
    run(oa, 0.0, box_on_lane, course_known=True, lane_path=path)
    assert oa.info['blocked'] is not None


def test_lane_frame_off_without_lane():
    path = np.array([[x, -0.27 * x] for x in np.linspace(0.45, 1.5, 12)])
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12)
    run(oa, 0.0, cam((1.3, -0.35)), course_known=True, lane_path=path, lane_ok=False)
    assert oa.lane_ref is None


def test_clipped_box_at_image_edge_gets_full_width():
    class Flat:   # u → y 선형, v → x 선형인 가짜 바닥 변환
        def image_to_ground(self, uv):
            uv = np.asarray(uv, float)
            return np.column_stack([3.0 - uv[:, 1] / 200.0, (320 - uv[:, 0]) / 400.0])
    det = [8, 0.9, 0.95, 0.2, 1.0, 0.5]       # 화면 오른쪽 끝에 잘림 (x2 = 1.0)
    fp = boxes_to_footprints(det, 8, 640, 480, Flat())
    assert fp[0, 2] - fp[0, 1] >= 0.30 - 1e-9
    fp0 = boxes_to_footprints(det, 8, 640, 480, Flat(), box_width=0)
    assert fp0[0, 2] - fp0[0, 1] < 0.1


def test_merged_wide_box_trimmed_on_center_side():
    class Flat:
        def image_to_ground(self, uv):
            uv = np.asarray(uv, float)
            return np.column_stack([3.0 - uv[:, 1] / 200.0, (320 - uv[:, 0]) / 400.0])
    det = [8, 0.9, 0.62, 0.1, 0.94, 0.5]      # 오른쪽, 폭 0.51 m (겹친 박스 둘, bag 195702)
    fp = boxes_to_footprints(det, 8, 640, 480, Flat(), merge_ratio=1.5)
    assert abs(fp[0, 2] - fp[0, 1] - 0.30) < 1e-9 and abs(fp[0, 1] - (320 - 0.94 * 640) / 400.0) < 1e-9
    ahead = [8, 0.9, 0.3, 0.1, 0.7, 0.5]      # 정면을 걸침 → 그대로
    fa = boxes_to_footprints(ahead, 8, 640, 480, Flat(), merge_ratio=1.5)
    assert fa[0, 2] - fa[0, 1] > 0.6


# ----- 가운데 차로 유지 -----
STRAIGHT = np.array([[x, 0.0] for x in np.linspace(0.4, 1.2, 10)])


def _enter_left_edge(oa, camera_obs=None, path=STRAIGHT, until=1.0):
    """왼쪽 실선과 오른쪽 점선이 보일 때 가운데 복귀 요청까지 진행한다."""
    s = 0.0
    while s < until:
        v, change = oa.step(s, False, True, 1.0, cam_obs=cam() if camera_obs is None else camera_obs, course_known=True, lat=0.0,
                            lane_path=path, center=True)
        if change:
            return s, v, change
        s += 0.05
    return s, v, 0


def test_center_from_left_edge_lane():
    oa = _three_lane()
    s, v, change = _enter_left_edge(oa)
    assert change == -1 and oa.reason == 'center' and v > 0
    assert s >= oa.center_confirm - 1e-9          # 실선이 확정될 거리만큼 본 뒤
    assert oa.lane_idx == 1  # 목표 차로 번호는 정렬이 끝난 뒤 기록한다.


def test_no_center_on_curve_or_when_off():
    oa = _three_lane()
    curve = np.array([[x, 0.3 * x * x] for x in np.linspace(0.4, 1.2, 10)])
    assert _enter_left_edge(oa, path=curve)[2] == 0
    oa = _three_lane()
    v, change = oa.step(0.0, False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0,
                        right_tracked=False, lane_path=STRAIGHT, center=False)
    for s in np.arange(0.05, 1.0, 0.05):
        v, change = oa.step(s, False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0,
                            right_tracked=False, lane_path=STRAIGHT, center=False)
        assert change == 0


def test_no_center_when_camera_sees_box_in_center_lane():
    oa = _three_lane()
    assert _enter_left_edge(oa, camera_obs=cam((1.4, -0.62)))[2] == 0


def test_only_dashed_side():
    oa = _three_lane()
    _, change = run(oa, 0.0, cam((1.3, 0.0)), left=True, right=False, course_known=True)
    assert change == 1                                # 오른쪽 실선 → 왼쪽만
    oa = _three_lane()
    _, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True)
    assert change == -1


def test_fallback_does_not_cross_unseen_edge_line():
    # 번호 모름, 왼쪽 점선 / 오른쪽 못 봄 = 3차선 오른쪽 끝일 수 있음 (흰 실선은 경계로 안 잡힘) → 오른쪽 X
    oa = _three_lane()
    v, change = run(oa, 0.0, cam((1.3, 0.0), (1.4, 0.62)), left=True, right=True, right_tracked=False,
                    course_known=True)
    assert change != -1


def _known_lane(idx, prefer=1):
    oa = _three_lane()
    oa.lane_idx = idx
    oa.prefer = prefer
    return oa


def test_avoid_to_lane_without_obstacle():
    # 2차로: 내 차로 박스, 1차로(왼쪽)에도 박스 → 장애물 없는 3차로(오른쪽)로. 차로 번호로 기록
    oa = _known_lane(2)
    v, change = run(oa, 0.0, cam((1.3, 0.0), (2.2, 0.62)), left=True, right=True, course_known=True)
    assert change == -1
    lanes = oa.info['lane_obs']
    assert set(lanes) == {1, 2, 3} and lanes[3] is None and lanes[1] > lanes[2]


def test_similar_distance_prefers_fewer_lanes():
    oa = _known_lane(1)
    v, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True)
    assert change == -1      # 2·3차로 둘 다 비었으면 덜 옮기는 쪽


def test_lost_solid_does_not_keep_blocking_the_right_boundary():
    oa = ObjAvoid(prefer=1)
    oa.step(0.0, True, False, 1.0, cam_obs=cam(), course_known=True)
    assert oa.right.get(0.0) == SOLID

    oa.step(0.1, True, False, 1.0, cam_obs=cam(), course_known=True, right_tracked=False)
    assert oa.right.get(0.1) == UNKNOWN

    _, change = run(oa, 0.2, cam((1.25, 0.0), (1.1, 0.5)), course_known=True)
    assert change == -1




def test_steers_into_middle_lane_then_waits_for_fork_stage():
    oa = _known_lane(1)
    oa.on_fork(-1, 0.0)
    v, change = run(oa, 0.0, cam((1.18, 0.0), (1.4, -1.24)), left=False, right=True,
                        course_known=True, center=True, lat=0.0, heading=0.0)
    assert v > 0 and change == -1
    assert oa.lane_idx == 1
    for s in (0.1, 0.2, 0.3, 0.4, 0.5):
        _, change = oa.step(s, True, True, 1.0, cam_obs=cam(), course_known=True,
                            center=True, lat=0.0, heading=0.3)
        assert change == 0
    assert oa.state == oa.CHANGING

    for s in np.linspace(0.6, 1.7, 12):
        _, change = oa.step(s, True, True, 1.0, cam_obs=cam(), course_known=True,
                            center=True, lat=0.0, heading=0.0, lane_path=STRAIGHT)
        assert change == 0
    assert oa.lane_idx == 2


def test_occupied_adjacent_lane_cannot_trigger_a_two_lane_change():
    oa = _known_lane(1)
    v, change = run(oa, 0.0, cam((1.18, 0.0), (1.0, -0.62)), left=False, right=True,
                        course_known=True, center=True)
    assert (v, change) == (0.0, 0)
    assert oa.info['rejected'][-1] == 'occupied'


def test_close_box_stops_vehicle_mid_change():
    oa = ObjAvoid()
    _, change = run(oa, 0.0, cam((1.2, 0.0)), course_known=True)
    assert change == 1

    v, change = run(oa, 0.1, cam((0.43, 0.0)),
                        course_known=True, lat=0.3)
    assert (v, change) == (0.0, 0)
    assert oa.reason == 'obstacle_close'


def test_camera_change_follows_clear_target_path_past_previous_lane_box():
    oa = _known_lane(1)
    _, change = run(oa, 0.0, cam((1.10, 0.0)), left=False, course_known=True)
    assert change == -1
    target_path = np.array([[0.62, -0.56], [0.85, -0.62], [1.20, -0.65]])

    v, change = run(oa, 0.1, cam((0.50, 0.0)),
                    course_known=True, lat=-0.40, lane_path=target_path)
    assert (v, change) == (oa.avoid_speed, 0)
    assert oa.info['camera_front'] < oa.stop_gap
    assert oa.info['blocked'] is None

    v, _ = run(oa, 0.1, cam((0.43, -0.40)),
               course_known=True, lat=-0.40, lane_path=target_path)
    assert v == 0.0
    assert oa.reason == 'obstacle_close'


def test_camera_change_stops_if_camera_detections_stop_arriving():
    oa = ObjAvoid()
    _, change = run(oa, 0.0, cam((1.10, 0.0)), course_known=True)
    assert change == 1

    v, _ = oa.step(0.1, True, True, 1.0, cam_obs=cam(), course_known=True,
                   lat=0.25, camera_fresh=False)
    assert v == 0.0
    assert oa.reason == 'camera_stale'


def test_blocked_lane_rechecks_adjacent_lane_without_distance_cooldown():
    oa = _known_lane(2)
    oa.last_change_s = 1.0
    _, change = run(oa, 1.0, cam((1.10, 0.0), (0.55, -0.62)),
                    left=True, right=True, course_known=True, center=True)
    assert change == 1
    assert oa.state == oa.CHANGING


def test_uses_room_before_farther_box_to_avoid_nearest_box():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    boxes = cam((oa.front + 0.32, 0.0), (oa.front + 0.88, -oa.w))

    _, change = oa.step(0.0, False, True, 0.45, cam_obs=boxes,
                        course_known=True, center=True, lat=0.0, lane_path=STRAIGHT)
    assert change == -1


def test_replans_again_before_reaching_next_box_stop_gap():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    _, change = oa.step(0.0, True, True, 0.45, cam_obs=cam((1.20, 0.0)),
                        course_known=True, center=True)
    assert change == 1
    oa.map.reset()

    v, change = oa.step(0.8, False, True, 0.45, cam_obs=cam((oa.front + 0.70, 0.0)),
                        course_known=True, center=True, lat=0.12, lane_path=STRAIGHT)
    assert (v, change) == (0.0, -1)


def test_advances_in_same_lane_to_clear_nearby_side_box():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    v, change = run(oa, 0.0, cam((1.26, 0.0), (0.39, -0.62)),
                    left=False, right=True,
                    course_known=True, center=True, lat=0.0, lane_path=STRAIGHT)
    assert (v, change) == (oa.blocked_approach_speed, 0)
    assert oa.reason == 'advance_past_side_box'

    v, change = run(oa, 0.55, cam((0.71, 0.0), (0.39, -0.62)),
                    left=False, right=True,
                    course_known=True, center=True, lat=0.0, lane_path=STRAIGHT)
    assert (v, change) == (0.0, 0)
    assert oa.reason == 'no_path'


def test_does_not_advance_to_clear_side_box_without_fresh_camera():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    v, change = run(oa, 0.0, cam((1.26, 0.0), (0.39, -0.62)),
                    left=False, right=True, course_known=True, center=True,
                    lat=0.0, lane_path=STRAIGHT, camera_fresh=False)
    assert (v, change) == (0.0, 0)


def test_left_solid_and_distant_right_obstacle_still_selects_right():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    v, change = oa.step(0.0, False, True, 1.0,
                        cam_obs=cam((1.10, 0.0), (1.65, -0.62)),
                        course_known=True, center=True)
    assert v > 0.0 and change == -1
    assert oa.info['rejected'][1] == SOLID


def test_confirmed_left_edge_allows_right_avoidance_when_right_dashes_are_hidden():
    oa = _three_lane()
    for s in (0.0, 0.15, 0.30):
        oa.step(s, False, True, 1.0, cam_obs=cam(), course_known=True)
    assert oa.lane_idx == 1

    _, change = run(oa, 1.12, cam((1.10, 0.0)), left=False, right=False,
                    right_tracked=False, course_known=True, center=True)
    assert change == -1
    assert oa.info['right'] == UNKNOWN


def test_replans_right_when_left_outer_lane_becomes_blocked():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    _, change = oa.step(0.0, True, True, 0.45, cam_obs=cam((1.20, 0.0)),
                        course_known=True, center=True)
    assert change == 1
    oa.map.reset()  # 첫 박스를 지나고 새 차로를 추적하고 있는 시점

    v, change = oa.step(0.8, False, True, 0.45, cam_obs=cam((0.58, 0.0)),
                        course_known=True, center=True, lat=0.12, lane_path=STRAIGHT)
    assert (v, change) == (0.0, -1)
    assert oa.reason == 'replan right'
    assert oa.lane_idx == 1

    # 오른쪽 목표가 갱신되면 옛 차로에 남은 박스를 지나 저속으로 진행한다.
    target_path = STRAIGHT.copy()
    target_path[:, 1] = -0.50
    v, change = oa.step(0.8, True, True, 0.45, cam_obs=cam((0.58, 0.0)),
                        course_known=True, center=True, lat=-0.4, lane_path=target_path)
    assert (v, change) == (min(oa.blocked_approach_speed, 0.18), 0)


def test_finishes_merge_before_replanning_unless_immediate_path_is_blocked():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    oa._request(0.0, 1, 'change left')
    scan = np.array([[0.80, -0.70]])
    next_box = cam((oa.front + 0.23, 0.0))
    v, change = oa.step(0.8, False, True, 0.45, cam_obs=next_box,
                        course_known=True, center=True, lat=0.12, heading=-0.25,
                        lane_path=STRAIGHT, merge_yaw=0.53, scan_points=scan)
    assert (v, change) == (0.12, 0)
    assert oa.reason == 'finish_merge_creep'
    assert oa.info['merge_steer'] > 0.0 and not oa.change_entry_clear

    immediate_box = cam((oa.front + 0.04, 0.0))
    v, change = oa.step(0.8, False, True, 0.45, cam_obs=immediate_box,
                        course_known=True, center=True, lat=0.12, heading=-0.25,
                        lane_path=STRAIGHT, merge_yaw=0.53, scan_points=scan)
    assert (v, change) == (0.0, 0)
    assert oa.reason == 'obstacle_close'

    oa.map.reset()
    for _ in range(3):   # 합류 완료는 새 차선에서 3 프레임 연속 확인 후에만 (merge_confirm_frames)
        v, change = oa.step(0.8, False, True, 0.45, cam_obs=next_box,
                            course_known=True, center=True, lat=0.0, heading=0.0,
                            lane_path=STRAIGHT, merge_yaw=0.53, scan_points=scan)
    assert (v, change) == (0.0, -1)
    assert oa.reason == 'replan right'


def test_does_not_replan_into_occupied_right_lane():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    oa.step(0.0, True, True, 0.45, cam_obs=cam((1.20, 0.0)), course_known=True, center=True)
    oa.map.reset()

    v, change = oa.step(0.8, False, True, 0.45, cam_obs=cam((0.46, 0.0), (0.50, -0.62)),
                        course_known=True, center=True, lat=0.12, lane_path=STRAIGHT)
    assert (v, change) == (0.0, 0)
    assert oa.reason == 'obstacle_close'
    assert oa.info['rejected'][-1] == 'occupied'


def test_stopped_vehicle_can_request_verified_dashed_exit():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    v, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((0.46, 0.0)),
                        course_known=True, center=True, lat=0.0, lane_path=STRAIGHT)
    assert (v, change) == (0.0, -1)

    target_path = STRAIGHT.copy()
    target_path[:, 1] = -0.50
    v, change = oa.step(0.0, True, True, 0.45, cam_obs=cam((0.46, 0.0)),
                        course_known=True, center=True, lat=-0.4, lane_path=target_path)
    assert (v, change) == (min(oa.blocked_approach_speed, 0.18), 0)


def test_merge_waits_for_center_and_heading_alignment_after_body_is_inside():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    _, change = oa.step(0.0, True, True, 0.45, cam_obs=cam((1.20, 0.0)),
                        course_known=True, center=True)
    assert change == 1
    oa.map.reset()
    old_lane_box = cam((0.9, -0.62))
    observations = ((0.03, 0.07), (0.049, -0.182), (0.046, -0.221))
    for frame, (lat, heading) in enumerate(observations):
        s = 0.65 + frame * 0.01
        v, change = oa.step(s, False, True, 0.45, cam_obs=old_lane_box, course_known=True,
                            center=True, lat=lat, heading=heading, lane_path=STRAIGHT)
        assert (v, change) == (0.45, 0)
        if frame == 0:
            for _ in range(5):
                oa.step(s, False, True, 0.45, cam_obs=cam(), course_known=True,
                        center=True, lat=lat, heading=heading, lane_path=STRAIGHT, target_new=False)
            assert oa.state == oa.CHANGING

    assert oa.state == oa.CHANGING
    for frame in range(oa.settle_frames):
        oa.step(0.70 + frame * 0.01, False, True, 0.45, cam_obs=old_lane_box,
                course_known=True, center=True, lat=0.02, heading=0.02, lane_path=STRAIGHT)

    assert oa.state == oa.ACTIVE
    assert oa.lane_idx == 1
    assert oa.reason == 'change_done'
    assert oa.info['blocked'] is None


def test_two_visible_boundaries_are_not_enough_if_rear_is_outside_lane():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    oa.step(0.0, True, True, 0.45, cam_obs=cam((1.20, 0.0)), course_known=True, center=True)
    for s in (0.50, 0.51, 0.52, 0.53, 0.54):
        oa.step(s, False, True, 0.45, cam_obs=cam(), course_known=True,
                center=True, lat=0.30, heading=-0.10, lane_path=STRAIGHT)
    assert oa.state == oa.CHANGING


def _lane_recovery_start():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    _, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((1.1, 0.0)),
                        course_known=True, center=True, now=0.0)
    assert change == -1
    oa.map.reset()  # 차선이 끊기기 전에는 카메라로 앞쪽이 비어 있음을 확인했다.
    oa.step(0.1, True, True, 0.30, cam_obs=cam(), lat=-0.032, heading=0.004,
            lane_path=STRAIGHT, now=1.0)
    assert oa.state == oa.CHANGING
    return oa


def test_fork_lane_recovery_moves_through_short_camera_lane_loss():
    oa = _lane_recovery_start()
    assert oa.step(0.1, True, True, 0.30, cam_obs=cam(), allow_lane_recovery=True,
                   now=1.1) == (0.20, 0)
    assert oa.reason == 'lane_recovery'
    assert oa.info['lane_recovery']

    assert oa.step(0.46, True, True, 0.30, cam_obs=cam(), allow_lane_recovery=True,
                   now=2.5) == (0.0, 0)
    assert oa.reason == 'lane_recovery_limit'


def test_short_lane_command_dropout_requires_fresh_clear_scan():
    oa = _lane_recovery_start()
    options = dict(cam_obs=cam(), lane_ok=False, allow_lane_recovery=True)
    assert oa.step(0.10, True, True, 0.0, now=1.10, **options) == (0.0, 0)
    clear = np.array([[0.60, 0.50]])
    assert oa.step(0.10, True, True, 0.0, now=1.20, scan_points=clear, **options) == (0.20, 0)
    blocked = np.array([[0.60, 0.0]])
    assert oa.step(0.10, True, True, 0.0, now=1.25, scan_points=blocked, **options) == (0.0, 0)
    assert oa.step(0.10, True, True, 0.0, now=1.40, scan_points=clear, **options) == (0.0, 0)


def test_side_box_creep_uses_shorter_gap_only_with_clear_scan():
    def speed(scan):
        oa = _known_lane(1)
        oa.map.min_hits = 1
        boxes = cam((oa.front + 0.45, 0.0), (0.39, -0.52))
        return oa.step(0.0, False, True, 0.45, cam_obs=boxes, course_known=True,
                       center=True, lat=0.0, lane_path=STRAIGHT, scan_points=scan)

    assert speed(None) == (0.0, 0)
    assert speed(np.array([[0.50, 0.0]])) == (0.0, 0)
    assert speed(np.array([[0.39, -0.52]])) == (0.20, 0)


def test_fork_lane_recovery_stops_for_camera_box_or_missing_camera():
    oa = _lane_recovery_start()
    assert oa.step(0.1, True, True, 0.30, cam_obs=cam((0.65, 0.0)), allow_lane_recovery=True,
                   now=1.1) == (0.0, 0)
    assert oa.reason == 'obstacle_close'

    assert oa.step(0.1, True, True, 0.30, cam_obs=cam(), camera_fresh=False,
                   allow_lane_recovery=True, now=1.2) == (0.0, 0)
    assert oa.reason == 'camera_stale'


def test_fork_lane_recovery_expires_even_without_odometry_progress():
    oa = _lane_recovery_start()
    assert oa.step(0.1, True, True, 0.30, cam_obs=cam(), allow_lane_recovery=True,
                   now=1.1) == (0.20, 0)
    assert oa.step(0.1, True, True, 0.30, cam_obs=cam(), allow_lane_recovery=True,
                   now=3.7) == (0.0, 0)
    assert oa.reason == 'lane_recovery_limit'


def _stopped_by_box(now=0.0):
    oa = ObjAvoid(stale_clear_sec=2.0)
    for k in range(2):
        v, _ = oa.step(0.0, True, True, 1.0, cam_obs=cam((0.26 + 0.15, 0.0)), course_known=True,
                       lat=0.0, heading=0.0, now=now + 0.03 * k)
    assert v == 0.0 and oa.map.obs
    return oa


def test_stale_memory_cleared_when_stopped_and_camera_sees_nothing():
    # bag 131343 64.4 초~: YOLO 는 아무것도 못 보는데 기억 속 박스로 끝까지 정지
    oa = _stopped_by_box()
    t, v = 0.03, 0.0
    while t < 1.9:
        t += 0.1
        v, _ = oa.step(0.0, True, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0, heading=0.0, now=t)
        assert v == 0.0            # 2 초 전에는 그대로 정지
    for _ in range(3):
        t += 0.1
        v, _ = oa.step(0.0, True, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0, heading=0.0, now=t)
    assert not oa.map.obs and oa.stale_clears == 1 and v > 0.0


def test_stale_clear_keeps_close_front_box():
    """bag 202825 73.4 초: 0.5 m 앞(범퍼 0.25 m) 박스를 YOLO 가 못 잡아도 기억 유지. 범퍼에 붙은 기억(131343)은 지움."""
    for x, kept in ((0.51, True), (0.31, False)):
        oa = ObjAvoid(stale_clear_sec=2.0, stale_keep_x=0.8)
        for k in range(2):
            oa.step(0.0, True, True, 1.0, cam_obs=cam((x, 0.0)), course_known=True, lat=0.0, heading=0.0,
                    now=0.03 * k)
        t = 0.03
        while t < 2.5:
            t += 0.1
            v, _ = oa.step(0.0, True, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0, heading=0.0, now=t)
        assert bool(oa.map.obs) == kept
        if kept:
            assert v <= 0.2            # 기억 삭제 뒤 0.7 m/s 출발하지 않음


def test_stale_memory_kept_while_lane_is_lost():
    # bag 131343 49.5~53 초: 박스가 화면을 덮어 차선이 끊겼는데 YOLO 는 못 잡음 → 진짜 박스일 수 있어 지우지 않음
    oa = _stopped_by_box()
    t = 0.03
    while t < 4.0:
        t += 0.1
        oa.step(0.0, True, True, 1.0, cam_obs=cam(), course_known=True, lat=None, heading=None, now=t)
    assert oa.map.obs and oa.stale_clears == 0


def test_stale_memory_kept_while_camera_still_sees_box():
    oa = _stopped_by_box()
    t = 0.03
    while t < 4.0:
        t += 0.1
        v, _ = oa.step(0.0, True, True, 1.0, cam_obs=cam((0.26 + 0.15, 0.0)), course_known=True,
                       lat=0.0, heading=0.0, now=t)
    assert v == 0.0 and oa.stale_clears == 0


def _lane1(**kw):
    """1차로: 왼쪽 노란 실선, 오른쪽 점선. 차로 폭 0.62 (objavoid.yaml)."""
    return ObjAvoid(lane_width=0.62, corridor_half=0.12, **kw)


def _choose(oa, *boxes):
    return run(oa, 0.0, cam(*boxes), left=False, right=True, course_known=True, lat=0.0, heading=0.0)


def test_does_not_change_into_lane_whose_box_is_closer():
    # bag 133146 61.79 초: 1차로 박스 1.20 m, 2차로 박스 1.00 m → 2차로로 꺾어 충돌. 이제는 정지
    oa = _lane1()
    v, change = _choose(oa, (0.26 + 1.20, 0.0), (0.26 + 1.05, -0.62))
    assert change == 0 and v == 0.0
    assert oa.info['rejected'][-1].startswith('lane_blocked')
    assert oa.info['rejected'][-2].startswith('x2_near')     # 2차로 박스가 가까워 비스듬히 못 건넘


def test_two_lane_change_when_adjacent_box_is_far_enough():
    oa = _lane1()
    v, change = _choose(oa, (0.26 + 1.20, 0.0), (0.26 + 1.65, -0.62))
    assert change == -2 and oa.reason == 'change right x2'


def test_single_change_when_adjacent_box_is_well_beyond_own_box():
    oa = _lane1()
    v, change = _choose(oa, (0.26 + 1.20, 0.0), (0.26 + 1.80, -0.62))
    assert change == -1


def test_confirmed_solid_survives_short_dropouts():
    # bag 133146 61.2~61.8 초: 노란선을 한 프레임씩 놓쳐 '불확실'이 깜빡임 → 1차로 확정 실패
    b = Boundary(hold=0.8, solid_confirm=3)
    for k in range(3):
        b.update(0.01 * k, True, False)
    b.update(0.05, False, False)
    assert b.get(0.05) == SOLID
    assert b.get(0.9) == UNKNOWN          # hold 거리를 넘으면 불확실


def test_one_frame_solid_is_still_dropped():
    b = Boundary(hold=0.8, solid_confirm=3)
    b.update(0.0, True, False)
    b.update(0.01, False, False)
    assert b.get(0.01) == UNKNOWN


def test_entry_lane_prior_in_center_stage():
    oa = ObjAvoid(entry_lane_idx=1)
    oa.step(0.0, False, False, 1.0, allowed=False, cam_obs=cam())
    assert oa.lane_idx is None
    oa.step(0.0, False, True, 1.0, cam_obs=cam(), center=True, left_tracked=False, right_tracked=False)
    assert oa.lane_idx == 1
    oa2 = ObjAvoid(entry_lane_idx=1)
    oa2.step(0.0, False, True, 1.0, cam_obs=cam(), center=False)
    assert oa2.lane_idx is None           # 가운데 차로 구간이 아니면 사전값 안 씀


def test_entry_lane_prior_overridden_by_observed_boundaries():
    oa = ObjAvoid(entry_lane_idx=1)
    for k in range(10):                    # 양쪽 점선 = 2차로를 0.3 m 넘게 봄
        oa.step(0.05 * k, True, True, 1.0, cam_obs=cam(), center=True)
    assert oa.lane_idx == 2


def test_lane_idx_confirmed_by_frames_while_stopped():
    """서 있으면 거리가 안 늘어 center_confirm 으로는 못 고침 (bag 201411 42 초: 3차로인데 2차로로 믿고 정지)."""
    for frames, want in ((0, 2), (30, 3)):
        oa = ObjAvoid(entry_lane_idx=2, idx_confirm_frames=frames)
        for _ in range(40):                # 같은 자리에서 L 점선 + R 실선 = 3차로
            oa.step(1.0, True, False, 1.0, cam_obs=cam(), center=True)
        assert oa.lane_idx == want


def test_wait_for_observed_lane_idx_before_first_change():
    """차로 번호가 사전값뿐이면 첫 변경 전에 현재 차로로 기어가며 경계로 확인 (bag 193115·201411)."""
    oa = ObjAvoid(entry_lane_idx=1, wait_lane_idx=True)
    v, change = run(oa, 0.0, cam((1.2, 0.0)), center=True, course_known=True)
    assert change == 0 and oa.reason == 'idx_creep' and v > 0
    for k in range(1, 12):                 # 양쪽 점선 = 2차로를 0.3 m 넘게 보면 확정 → 그다음 판단
        v, change = run(oa, 0.04 * k, cam((1.2 - 0.04 * k, 0.0)), center=True, course_known=True)
        if change:
            break
    assert oa.idx_observed and oa.lane_idx == 2


def test_filter_far_drops_distant_boxes_while_turning():
    fp = cam((1.0, 0.0), (2.2, -0.6))
    assert len(filter_far(fp, 1.5, 0.2, steer=-0.35)) == 1     # 커브 중: 먼 박스 버림
    assert len(filter_far(fp, 1.5, 0.2, steer=0.05)) == 2      # 직진: 둘 다
    assert len(filter_far(fp, 0.0, 0.2, steer=-0.35)) == 2     # 끔


def test_far_observation_needs_second_sighting():
    m = ObstacleMap(min_hits=1, far_x=1.5)
    m.add(cam((2.2, 0.0)))
    assert len(m.bounds()) == 0
    m.add(cam((2.2, 0.0)))
    assert len(m.bounds()) == 1
    m2 = ObstacleMap(min_hits=1, far_x=1.5)
    m2.add(cam((1.0, 0.0)))
    assert len(m2.bounds()) == 1                                # 가까운 박스는 한 번에


def test_sees_obstacle_any_distance():
    from autorace_objavoid.core import sees_obstacle
    far_box = [8, 0.9, 0.4, 0.05, 0.5, 0.12]   # 화면 위쪽 작은 박스 (1.5 m 밖)
    assert sees_obstacle(far_box, 8, 0.3)
    assert not sees_obstacle([8, 0.2, 0.4, 0.05, 0.5, 0.12], 8, 0.3)   # 신뢰도 낮음
    assert not sees_obstacle([7, 0.9, 0.4, 0.05, 0.5, 0.12], 8, 0.3)   # 콘
    assert not sees_obstacle([], 8, 0.3)


def test_seen_cap():
    from autorace_objavoid.core import seen_cap
    assert seen_cap(0.75, 10.0, 9.0, 1.5, 0.3) == 0.3       # 1 초 전에 봄
    assert seen_cap(0.75, 10.0, 8.0, 1.5, 0.3) == 0.75      # 2 초 전 → 해제
    assert seen_cap(0.2, 10.0, 9.9, 1.5, 0.3) == 0.2        # 이미 느리면 그대로
    assert seen_cap(0.0, 10.0, 9.9, 1.5, 0.3) == 0.0        # 정지는 유지
    assert seen_cap(None, 10.0, 9.9, 1.5, 0.3) is None
    assert seen_cap(0.75, 10.0, 9.9, 1.5, 0.0) == 0.75      # 0 = 끔


def test_stuck_no_path_crosses_unknown_after_wait():
    """bag 180944: 2차로에서 앞 0.53 m 박스, 왼쪽 실선(오인식)·오른쪽 unknown → 8 초 정지. 1 초 막히면 unknown 쪽으로."""
    oa = ObjAvoid(stuck_sec=1.0)
    oa.lane_idx = 2
    kw = dict(left=False, right=False, right_tracked=False, course_known=True)
    v, change = run(oa, 0.0, cam((0.8, 0.0)), now=10.0, **kw)
    assert change == 0 and oa.reason == 'no_path' and v == 0.0
    v, change = run(oa, 0.0, cam((0.8, 0.0)), now=10.5, **kw)
    assert change == 0
    v, change = oa.step(0.0, False, False, 1.0, cam_obs=cam((0.8, 0.0)), now=11.1,
                        right_tracked=False, course_known=True)
    assert change == -1 and oa.state == oa.CHANGING


def test_stuck_never_crosses_solid_or_off_track():
    oa = ObjAvoid(stuck_sec=1.0)
    kw = dict(left=False, right=False, course_known=True)      # 양쪽 실선
    for t in (10.0, 11.5, 13.0):
        v, change = run(oa, 0.0, cam((0.8, 0.0)), now=t, **kw)
        assert change == 0
    oa = ObjAvoid(stuck_sec=1.0)
    oa.lane_idx = 3      # 3차로: 오른쪽엔 차로가 없음
    kw = dict(left=False, right=False, right_tracked=False, course_known=True)
    for t in (10.0, 11.5, 13.0):
        v, change = run(oa, 0.0, cam((0.8, 0.0)), now=t, **kw)
        assert change == 0


def test_stuck_relax_still_needs_free_side_lane():
    oa = ObjAvoid(stuck_sec=1.0)
    oa.lane_idx = 2
    kw = dict(left=False, right=False, right_tracked=False, course_known=True)
    boxes = cam((0.8, 0.0), (0.6, -0.5))     # 오른쪽 차로도 박스
    for t in (10.0, 11.5, 13.0):
        v, change = run(oa, 0.0, boxes, now=t, **kw)
        assert change == 0


def test_never_changes_off_track_even_if_edge_reads_dashed():
    """bag 133146 재생 (cam_max_range 2.0): 1차로인데 왼쪽 경계를 dashed 로 읽어 왼쪽 변경 → 트랙 밖."""
    oa = ObjAvoid()
    oa.lane_idx = 1
    v, change = run(oa, 0.0, cam((1.0, 0.0), (0.6, -0.55)), course_known=True)   # 양쪽 점선, 오른쪽 차로 막힘
    assert change != 1
    assert oa.info['rejected'][1] == 'off_track'


def test_advances_when_side_box_is_nearer_than_own_box():
    """bag 183059: 1차로 박스 1.13 m, 2차로 박스 0.88 m (side_near 0.35 밖) → 예전엔 no_path 로 11 초 정지."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    v, change = run(oa, 0.0, cam((0.26 + 1.13 + 0.1, 0.0), (0.26 + 0.88 + 0.1, -0.62)),
                    left=False, right=True, course_known=True, center=True, lat=0.0, lane_path=STRAIGHT)
    assert change == 0 and v == oa.blocked_approach_speed
    assert oa.reason == 'advance_past_side_box'


def test_changes_lane_when_side_box_is_farther_and_has_clearance():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    boxes = cam((0.26 + 0.9 + 0.1, 0.0), (0.26 + 1.4 + 0.1, -0.62))
    v, change = oa.step(0.0, False, True, 1.0, cam_obs=boxes,
                        course_known=True, center=True, lat=0.0, lane_path=STRAIGHT)
    assert v > 0.0 and change == -1


def test_fork_waits_slowly_while_side_box_blocks():
    """bag 234818: A(왼쪽) 확정 때 왼쪽 옆 박스로 변경 거부 → 0.4 m/s 로 직진하다 표지 섬 앞에서 B 로 감."""
    oa = ObjAvoid(fork_wait_speed=0.12)
    run(oa, 0.0, cam((0.5, 0.5)), course_known=True, lat=0.0, heading=0.0)   # 왼쪽 옆 박스 기억
    oa.on_fork(1, 0.0)
    v, change = run(oa, 0.0, cam((0.5, 0.5)), course_known=True, lat=0.0, heading=0.0)
    assert change == 0 and oa.reason == 'fork_wait' and v == 0.12
    oa2 = ObjAvoid(fork_wait_speed=0.12)
    oa2.on_fork(1, 0.0)
    run(oa2, 0.0, cam(), course_known=True, lat=0.0, heading=0.0)
    assert oa2.state == oa2.CHANGING and oa2.change_side == 1   # 옆이 비면 바로 변경


def test_lane_recovery_turns_back_toward_lane_when_skewed_and_lane_gave_up():
    """12-10 bag 001327 51.2~63.7 초: 변경 중 차선 방향 +0.42 rad (차가 오른쪽으로 틀어짐)를 마지막으로 차선을 놓치고
    lane 은 찾기를 끝내 속도 0 → 12 초 정지. 마지막 차선 방향 쪽(왼쪽)으로 꺾으며 천천히 가야 한다."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.heading_recovery_min = 0.15
    _, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((1.1, 0.0)), course_known=True, center=True, now=0.0)
    assert change == -1
    oa.map.reset()
    oa.step(0.1, True, True, 0.30, cam_obs=cam(), lat=-0.19, heading=0.42, steer=-0.10, now=1.0)
    assert oa.state == oa.CHANGING
    v, _ = oa.step(0.15, True, True, 0.0, cam_obs=cam(), steer=-0.10, allow_lane_recovery=True, now=1.2)
    assert v > 0.0 and oa.reason == 'lane_recovery'
    # (12-14 bag 142921) 목표 차로가 아직 0.19 m 남음 → 반대쪽(왼쪽)으로 되돌리지 않고 직진
    assert oa.info['recover_steer'] == 0.0 and oa.info.get('recover_hold')
    s, t = 0.15, 1.2
    while oa.info['recover_steer'] == 0.0:
        s += 0.03
        t += 0.1
        oa.step(s, True, True, 0.0, cam_obs=cam(), steer=0.0, allow_lane_recovery=True, now=t)
    assert s < 0.30                                    # 0.12 m 쯤 가면 남은 횡거리 0.15 m 이하
    assert oa.info['recover_steer'] > 0.3              # 그다음 왼쪽 끝까지
    # 왼쪽으로 꺾으며 0.3 m 가면 방향 오차가 거의 없어짐 → 조향 풀기
    for _ in range(10):
        s += 0.03
        t += 0.1
        v, _ = oa.step(s, True, True, 0.0, cam_obs=cam(), steer=oa.info.get('recover_steer', 0.0),
                       allow_lane_recovery=True, now=t)
    assert abs(oa._heading_error()) < 0.1 and v > 0.0
    assert abs(oa.info['recover_steer']) < 0.15
    # 거리 제한 (0.6 m)
    v, _ = oa.step(0.9, True, True, 0.0, cam_obs=cam(), steer=0.0, allow_lane_recovery=True, now=t + 0.1)
    assert v == 0.0 and oa.reason == 'lane_recovery_limit'


def test_lane_recovery_not_allowed_keeps_lane_zero_stop():
    oa = _lane_recovery_start()
    oa.heading_recovery_min = 0.15
    v, _ = oa.step(0.15, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=False, now=1.2)
    assert v == 0.0 and oa.info.get('lane_zero')


def test_unconfirmed_memory_box_cleared_while_other_boxes_visible():
    """12-10 bag 003359 51~74 초: 옆 박스가 계속 보여도, 정지 중 2 초 넘게 다시 안 보인 기억 박스는 지운다."""
    oa = ObjAvoid(stale_clear_sec=2.0, stale_keep_x=0.8)
    for k in range(2):     # bag: 유령 박스 앞면 x 0.30 (범퍼 0.26 바로 앞). 0.36~0.8 의 진짜 코앞 박스는 계속 유지
        v, _ = oa.step(0.0, True, True, 1.0, cam_obs=cam((0.30, 0.0)), course_known=True,
                       lat=0.0, heading=0.0, now=0.03 * k)
    assert v == 0.0 and len(oa.map.obs) == 1
    side = cam((1.2, 0.55))                      # 옆 차로 박스만 계속 보임
    t = 0.03
    while t < 1.9:
        t += 0.1
        oa.step(0.0, True, True, 1.0, cam_obs=side, course_known=True, lat=0.0, heading=0.0, now=t)
        assert any(abs(o[1]) < 0.1 for o in oa.map.obs)        # 2 초 전엔 유지
    for _ in range(3):
        t += 0.1
        oa.step(0.0, True, True, 1.0, cam_obs=side, course_known=True, lat=0.0, heading=0.0, now=t)
    assert not any(abs(o[1]) < 0.1 for o in oa.map.obs)        # 정면 기억 삭제
    assert any(abs(o[1]) > 0.4 for o in oa.map.obs)             # 보이는 옆 박스는 남음


def test_fork_sign_overrides_opposite_change():
    """12-10 bag 003359: 왼쪽 변경 중 B(오른쪽) 표지 → 오른쪽 변경으로 바꿈."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.state, oa.change_side, oa.last_change_s = oa.CHANGING, 1, 0.0
    oa.on_fork(-1, 1.0)
    _, change = oa.step(1.0, True, True, 0.5, cam_obs=cam(), lat=0.2, heading=0.0, now=5.0)
    assert change == -1 and oa.reason == 'fork_override'
    oa.on_fork(-1, 1.1)                          # 같은 방향이면 다시 요청 안 함
    _, change = oa.step(1.1, True, True, 0.5, cam_obs=cam(), lat=0.1, heading=0.0, now=5.1)
    assert change == 0


def test_fork_override_waits_while_sign_side_lane_has_box():
    """표지 쪽 차로에 박스가 있으면 바꾸지 않고, 비면 바꾼다."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.state, oa.change_side, oa.last_change_s = oa.CHANGING, 1, 0.0
    oa.on_fork(-1, 1.0)
    _, change = oa.step(1.0, True, True, 0.5, cam_obs=cam((1.0, -0.5)), lat=0.2, heading=0.0, now=5.0)
    assert change == 0 and oa.info.get('fork_wait')
    oa.map.reset()
    _, change = oa.step(1.05, True, True, 0.5, cam_obs=cam(), lat=0.2, heading=0.0, now=5.1)
    assert change == -1 and oa.reason == 'fork_override'


def test_creep_decides_at_creep_decide_gap():
    """12-10 bag 132325 41.0~43.6 초: idx_creep 로 0.50 m 까지 기어가 정함 → 변경이 박스를 못 비키고 0.18 m 앞 정지.
    creep_decide_gap 이면 그 거리에서 기어가기를 끝내고 방향을 정한다."""
    def first_decision_gap(**kw):
        oa = ObjAvoid(entry_lane_idx=1, wait_lane_idx=True, **kw)
        for k in range(80):
            s = 0.01 * k                       # 0.3 m 안: 경계로 차로 번호 확정 전
            run(oa, s, cam((1.25 - s, 0.0)), center=True, course_known=True)
            if oa.reason != 'idx_creep':
                return oa.info.get('blocked')
        return None
    late = first_decision_gap()
    early = first_decision_gap(creep_decide_gap=0.8)
    assert early is not None and early >= 0.75
    assert late is None or late < early


def test_prior_lane_idx_fixed_by_dashed_left():
    """12-10 bag 134340 41.9 초: 사전값 1차로인데 왼쪽 경계 점선 (실제 2차로) → 왼쪽을 off_track 으로 빼고 오른쪽 변경.
    prior_fix_frames 동안 1차로와 모순되는 왼쪽 점선이 이어지면 2차로로 보고 왼쪽으로 피함."""
    for frames, want_left in ((0, False), (5, True)):
        oa = ObjAvoid(entry_lane_idx=1, prior_fix_frames=frames)
        change = 0
        for k in range(8):                     # 같은 자리: 왼쪽 점선, 오른쪽 경계 모름(추적 X)
            v, change = run(oa, 0.0, cam((0.95, 0.0)), left=True, right=False, right_tracked=False,
                            center=True, course_known=True)
        assert (oa.reason == 'change left') == want_left, (frames, oa.reason, oa.info.get('rejected'))


def test_prior_lane_idx_does_not_count_repeated_timer_ticks():
    oa = ObjAvoid(entry_lane_idx=1, prior_fix_frames=3)
    options = dict(left=True, right=False, right_tracked=False, center=True, course_known=True)
    run(oa, 0.0, cam(), **options)
    for tick in range(1, 10):
        run(oa, 0.0, cam(), now=tick * 0.03, target_new=False, **options)
    assert oa.lane_idx == 1
    run(oa, 0.0, cam(), **options)
    run(oa, 0.0, cam(), **options)
    assert oa.lane_idx == 2


def test_change_steer_full_lock_until_yaw_or_lat():
    # 오른쪽 변경 시작: 목표가 오른쪽 0.6 m, 아직 안 틀어짐 → 오른쪽 최대
    assert change_steer(-1, -0.6, 0.0, -0.2, 0.349, 0.447) == (-0.447, True)
    # 왼쪽 변경: 왼쪽 최대
    assert change_steer(1, 0.6, 0.0, 0.2, 0.349, 0.447) == (0.349, True)
    # 왼쪽으로 0.7 rad 틀어짐 (차로가 차 기준 오른쪽 → heading -0.7) → Pure Pursuit 그대로
    assert change_steer(1, 0.5, -0.7, -0.1, 0.349, 0.447) == (-0.1, False)
    # 거의 도착 → Pure Pursuit
    assert change_steer(1, 0.05, 0.0, 0.05, 0.349, 0.447) == (0.05, False)
    # 진입 뒤 아직 0.1 m 남음 → Pure Pursuit 보다 세게 정렬 (12-14 bag 175846)
    st, full = change_steer(1, 0.1, 0.0, 0.05, 0.349, 0.447)
    assert 0.2 < st < 0.349 and not full
    # 차선 모름 / 끔 → 그대로
    assert change_steer(1, None, None, 0.1, 0.349, 0.447) == (0.1, False)
    assert change_steer(1, 0.6, 0.0, 0.1, 0.349, 0.447, max_yaw=0.0) == (0.1, False)


def test_single_lane_alignment_unwinds_before_reaching_lane_center():
    for side in (-1, 1):
        def steer(remaining, yaw):
            return side * change_steer(side, side * remaining, -side * yaw, 0.0, 0.349, 0.447,
                                       max_yaw=0.38, align=True)[0]

        assert steer(0.45, 0.0) > 0.30
        assert 0.0 < steer(0.20, 0.20) < steer(0.45, 0.0)
        assert steer(0.10, 0.25) < 0.0
        assert steer(0.0, 0.0) == 0.0


def test_single_lane_merge_keeps_entry_angle_until_rear_crosses():
    for side in (-1, 1):
        oa = _known_lane(2)
        oa._request(0.0, side, 'test')
        oa._advance_merge_phase(side * 0.10, -side * 0.26)
        assert not oa.change_entry_clear
        steer, _ = change_steer(side, side * 0.10, -side * 0.26, 0.0, 0.349, 0.447,
                                max_yaw=0.38, align=True, entry_clear=oa.change_entry_clear)
        assert steer * side > 0.0
        for _ in range(3):   # 3 프레임 연속 확인
            oa._advance_merge_phase(side * 0.025, -side * 0.12)
        assert oa.change_entry_clear
        steer, _ = change_steer(side, side * 0.025, -side * 0.12, 0.0, 0.349, 0.447,
                                max_yaw=0.38, align=True, entry_clear=oa.change_entry_clear)
        assert steer * side < 0.0


def test_fork_vote_ignores_far_flicker_and_needs_7_of_8():
    """bag 141146 55~59 초 순서 (실제 A): 멀리서 B 가 많아도 B 로 잠그지 않고 A 로 확정."""
    seq = [(-1, 21), (1, 20), (1, 20), (1, 21), (-1, 19), (-1, 20), (-1, 21), (-1, 22), (-1, 21), (1, 22), (-1, 23),
           (-1, 23), (1, 23), (-1, 23), (1, 24), (-1, 25), (-1, 23), (-1, 23), (1, 24), (1, 24), (1, 24), (1, 24),
           (1, 24), (1, 23), (1, 22), (1, 21)]
    fv = ForkVote(20.0, 8, 7)
    got = [fv.add(s, h) for s, h in seq]
    assert -1 not in got
    assert fv.side == 1
    assert fv.add(-1, 30) == 0 and fv.side == 1   # 잠긴 뒤 안 바뀜
    # 작은 박스는 투표 안 함
    fv2 = ForkVote(20.0, 8, 7)
    assert all(fv2.add(-1, 15) == 0 for _ in range(10)) and fv2.side == 0


def test_change_blocked_target_lane_replans():
    """12-10 bag 142834 58.3~74 초: 변경한 차로 앞에도 박스 → CHANGING 이라 다시 판단 안 하고 16 초 정지."""
    oa = ObjAvoid(prefer=1, change_block_sec=1.0)
    oa.map.min_hits = 1
    _, change = oa.step(0.0, True, True, 1.0, cam_obs=cam((1.25, 0.0), (0.9, 0.5)), course_known=True, now=0.0)
    assert change == -1 and oa.state == oa.CHANGING
    oa.map.reset()
    close = cam((0.26 + 0.12, 0.0))
    for now in (0.1, 0.2, 0.6):
        v, change = oa.step(0.1, True, True, 1.0, cam_obs=close, course_known=True, lat=0.3, heading=0.0, now=now)
        assert v == 0.0 and oa.state == oa.CHANGING and oa.reason == 'obstacle_close'
    v, change = oa.step(0.1, True, True, 1.0, cam_obs=close, course_known=True, lat=0.3, heading=0.0, now=1.3)
    assert v == 0.0 and oa.state == oa.ACTIVE and oa.reason == 'change_blocked'


def test_blocked_merge_does_not_claim_target_lane_without_alignment():
    oa = _known_lane(2)
    oa.change_block_sec = 0.35
    oa.map.min_hits = 1
    oa._request(0.0, -1, 'change right')
    close = cam((oa.front + 0.05, 0.0))
    for now in (0.1, 0.5):
        v, _ = oa.step(0.05, True, False, 0.5, cam_obs=close, course_known=True,
                       center=True, lat=-0.45, heading=0.0, now=now)
        assert v == 0.0
    assert oa.reason == 'change_blocked'
    assert oa.lane_idx == 2


def test_fork_side_blocks_opposite_avoidance_for_a_while():
    """12-10 bag 142834 74.27 초: B 확정인데 오른쪽 차로 박스 때문에 왼쪽으로 회피 → A 로 감."""
    oa = ObjAvoid(prefer=1, fork_block_sec=2.0)
    oa.map.min_hits = 1
    oa.on_fork(-1, 0.0)
    boxes = cam((1.25, 0.0), (0.9, -0.5))   # 앞 막힘, 오른쪽(B 쪽) 차로 막힘
    v, change = oa.step(0.0, True, True, 1.0, cam_obs=boxes, course_known=True, now=0.05)
    assert change == 0 and oa.reason == 'fork_block' and oa.info['fork_block'] == 1
    v, change = oa.step(0.0, True, True, 1.0, cam_obs=boxes, course_known=True, now=2.5)
    assert change == 1   # 기다려도 안 비면 허용


def test_obstacle_change_waits_through_brief_clear_side():
    oa = ObjAvoid()
    oa.map.min_hits = 1
    options = dict(course_known=True, change_confirm_sec=0.35)
    front = cam((0.90, 0.0))
    blocked = cam((0.90, 0.0), (0.85, -0.5))

    assert oa.step(0.0, False, True, 0.5, cam_obs=front, now=0.0, **options) == (0.0, 0)
    assert oa.reason == 'change_confirm'
    assert oa.step(0.0, False, True, 0.5, cam_obs=blocked, now=0.15, **options) == (0.0, 0)
    assert oa.reason == 'no_path'
    oa.map.reset()
    assert oa.step(0.0, False, True, 0.5, cam_obs=front, now=0.4, **options) == (0.0, 0)
    _, change = oa.step(0.0, False, True, 0.5, cam_obs=front, now=0.8, **options)
    assert change == -1


def test_fork_zone_expires_old_boxes_and_respects_fresh_boxes():
    oa = ObjAvoid(fork_block_sec=1.0, stale_clear_sec=2.0, require_yolo=False)
    oa.map.min_hits = 1
    oa.on_fork(1, 0.0)
    boxes = cam((0.8, 0.0), (0.75, 0.5))

    for now in (0.0, 1.5, 3.0):
        assert oa.step(0.0, True, True, 0.5, cam_obs=boxes, fork_zone=True, now=now) == (0.0, 0)
        assert oa.reason == 'no_path'
    _, change = oa.step(0.0, True, True, 0.5, cam_obs=cam(), fork_zone=True, now=5.1)
    assert not len(oa.map.bounds())
    assert change == 1


def test_fork_b_clears_only_visible_stale_boxes_after_distinct_frames():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.state, oa.change_side = oa.CHANGING, 1
    oa.on_fork(-1, 0.0)
    box = cam((0.74, -oa.w))
    oa.map.add(box, now=0.0)

    def tick(now, frame_t, footprints, visible=True):
        return oa.step(0.0, False, True, 0.5, cam_obs=cam(), lane_path=STRAIGHT, now=now,
                       fork_zone=True, fork_frame=(frame_t, footprints),
                       fork_visible=lambda points: visible)

    assert tick(0.60, 0.60, cam()) == (0.0, 0)
    assert tick(0.61, 0.60, cam()) == (0.0, 0)
    assert tick(0.63, 0.63, cam(), visible=False) == (0.0, 0)
    assert tick(0.67, 0.67, cam()) == (0.0, 0)
    assert tick(0.70, 0.70, box) == (0.0, 0)
    assert tick(0.73, 0.73, cam()) == (0.0, 0)
    assert tick(0.76, 0.76, cam()) == (0.0, 0)
    _, change = tick(0.79, 0.79, cam())
    assert change == -1 and oa.reason == 'fork_override'
    assert not len(oa.map.bounds())


def test_fork_b_keeps_box_in_camera_blind_area():
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.state, oa.change_side = oa.CHANGING, 1
    oa.on_fork(-1, 0.0)
    oa.map.add(cam((0.30, -oa.w)), now=0.0)
    for now in (0.6, 0.65, 0.70):
        result = oa.step(0.0, False, True, 0.5, cam_obs=cam(), lane_path=STRAIGHT, now=now,
                         fork_zone=True, fork_frame=(now, cam()), fork_visible=lambda points: True)
        assert result == (0.0, 0)
    assert len(oa.map.bounds()) == 1


def test_fork_cancels_opposite_change_when_already_in_confirmed_edge_lane():
    oa = _known_lane(3)
    oa.state, oa.change_side = oa.CHANGING, 1
    oa.on_fork(-1, 0.0)
    options = dict(fork_zone=True, lat=0.01, heading=0.08, lane_path=STRAIGHT)
    v, change = oa.step(0.0, True, False, 0.5, cam_obs=cam(), now=0.0, **options)
    assert (v, change) == (0.0, 0)
    assert oa.reason == 'fork_reacquire' and oa.info['reset_lane']
    assert oa.state == oa.ACTIVE and oa.lane_idx == 3

    v, change = oa.step(0.0, True, False, 0.5, cam_obs=cam(), now=0.1, lane_ok=False, **options)
    assert (v, change) == (0.0, 0)
    v, change = oa.step(0.0, True, False, 0.5, cam_obs=cam(), now=0.2, **options)
    assert v > 0.0 and change == 0


def test_sequential_avoidance_rechecks_center_before_changing_again():
    oa = _known_lane(1)
    oa.change_review_sec = 0.65
    oa.map.min_hits = 1
    oa.settle_frames = 1
    options = dict(course_known=True, center=True, lat=0.0, heading=0.0, lane_path=STRAIGHT)
    _, change = oa.step(0.0, False, True, 0.5, cam_obs=cam((1.0, 0.0)), now=0.0, **options)
    assert change == -1
    oa.map.reset()
    # 주행 로그처럼 2차로는 1.20 m, 3차로는 1.42 m 앞으로 둘 다 막힘.
    boxes = cam((oa.front + 1.20, 0.0), (oa.front + 1.42, -oa.w))
    speed, change = oa.step(0.4, True, True, 0.5, cam_obs=boxes, now=1.0, **options)
    assert (speed, change) == (min(oa.blocked_approach_speed, 0.18), 0)
    for t in (1.05, 1.1):   # 합류 확인 3 프레임 (merge_confirm_frames) 뒤 차로 번호가 2 로 바뀜
        speed, change = oa.step(0.4, True, True, 0.5, cam_obs=boxes, now=t, **options)
    assert oa.lane_idx == 2 and oa.reason == 'change_review'
    speed, change = oa.step(0.45, True, True, 0.5, cam_obs=boxes, now=1.35, **options)
    assert (speed, change) == (oa.blocked_approach_speed, 0)   # 차로 확인 뒤엔 변경 중 서행 상한(0.18) 없음

    # 왼쪽 차로는 아직 옆 박스로 인해 진입할 수 없다.
    left_box = cam((oa.front + 0.4, oa.w))
    speed, change = oa.step(0.45, True, True, 0.5, cam_obs=np.vstack((boxes, left_box)), now=1.7, **options)
    assert (speed, change) == (oa.blocked_approach_speed, 0)
    # 합류 확인 타이밍이 3 프레임으로 늦어져 검토 단계 이름이 달라짐 (차로 변경 없음이 핵심)
    assert oa.reason in ('lane_gap_review', 'change_review')


def test_side_occupancy_survives_short_camera_dropout():
    oa = _known_lane(2)
    oa.change_review_sec = 0.65
    oa.side_occupancy_hold_sec = 1.0
    oa.map.min_hits = 1
    options = dict(course_known=True, center=True, lat=0.0, heading=0.0, lane_path=STRAIGHT)
    boxes = cam((oa.front + 1.0, 0.0), (oa.front + 0.9, oa.w), (oa.front + 1.22, -oa.w))
    assert oa.step(0.0, True, True, 0.5, cam_obs=boxes, now=0.0, **options)[1] == 0
    oa.map.reset()
    assert oa.step(0.0, True, True, 0.5, cam_obs=boxes[:2], now=0.4, **options)[1] == 0
    assert oa.info['rejected'][-1] == 'lane_blocked 1.22'
    assert oa.step(0.0, True, True, 0.5, cam_obs=boxes[:2], now=1.1, **options)[1] == -1


def test_occupied_right_edge_is_not_selected_from_middle_on_close_approach():
    oa = _known_lane(2)
    oa.change_review_sec = 0.65
    oa.map.min_hits = 1
    boxes = cam((oa.front + 0.76, 0.0), (oa.front + 0.76, oa.w), (oa.front + 1.08, -oa.w))
    v, change = oa.step(0.0, True, True, 0.5, cam_obs=boxes, center=True,
                        course_known=True, lane_path=STRAIGHT, lat=0.0)
    assert (v, change) == (oa.blocked_approach_speed, 0)
    assert oa.info['rejected'][-1] == 'lane_blocked 1.08'


def test_distant_box_is_retained_without_starting_new_merge():
    oa = _known_lane(2)
    oa.map.min_hits = 1
    oa.merge_trigger_gap = 1.10
    options = dict(center=True, course_known=True, lat=0.0, lane_path=STRAIGHT)
    far = cam((oa.front + 1.23, 0.0))
    assert oa.step(0.0, True, True, 0.6, cam_obs=far, lidar_obs=far, **options)[1] == 0
    assert oa.reason == 'distant_box_approach'
    assert len(oa.map.obs) == 1
    close = cam((oa.front + 0.99, 0.0))
    assert oa.step(0.24, True, True, 0.6, cam_obs=close, lidar_obs=close, **options)[1] != 0


def test_middle_can_merge_right_when_lidar_confirms_room_before_next_box():
    for lidar_distance, expected in ((None, 0), (0.85, 0), (1.40, -1)):
        oa = _known_lane(2)
        oa.change_review_sec = 0.65
        oa.map.min_hits = 1
        boxes = cam((oa.front + 0.76, 0.0), (oa.front + 0.76, oa.w),
                    (oa.front + 1.40, -oa.w))
        lidar = None if lidar_distance is None else cam((oa.front + lidar_distance, -oa.w))
        _, change = oa.step(0.0, True, True, 0.5, cam_obs=boxes, lidar_obs=lidar, center=True,
                            course_known=True, lane_path=STRAIGHT, lat=0.0)
        assert change == expected


def _face(x, y0, y1, n=15):
    """LiDAR 가 본 박스 앞면 점들."""
    return np.column_stack([np.full(n, x), np.linspace(y0, y1, n)])


def test_lidar_refine_replaces_far_camera_distance():
    """12-14 bag 133919: 카메라 2.0 m 박스가 LiDAR 로는 1.3 m."""
    fp = cam((2.0, 0.0, 0.15))
    out, ok = lidar_refine(fp, _face(1.3, -0.1, 0.1))
    assert ok[0] and abs(out[0, 0] - 1.3) < 1e-6
    assert out[0, 1] <= -0.1 and out[0, 2] >= 0.1 and out[0, 2] - out[0, 1] < 0.3   # 폭도 거리 비율만큼 줄어듦


def test_lidar_refine_keeps_camera_when_occluded_or_no_points():
    fp = cam((1.9, -0.2, 0.15))
    # 같은 방향 0.4 m 에 가까운 박스가 가림 → 비율 너무 작음 → 카메라 값 그대로
    out, ok = lidar_refine(fp, _face(0.4, -0.3, 0.1))
    assert not ok[0] and out[0, 0] == 1.9
    out, ok = lidar_refine(fp, np.zeros((0, 2)))
    assert not ok[0] and out[0, 0] == 1.9


def test_fork_block_during_change_releases_after_time():
    """12-14 bag 133919 62.6 초~: 오른쪽 회피 중 A 확정 → 서 있어서 s 가 안 늘어 fork_until 에 못 가고 26 초 정지."""
    oa = ObjAvoid(fork_block_sec=1.5)
    oa.state = oa.CHANGING
    oa.change_side = -1
    oa.on_fork(1, 0.0)   # 왼쪽(표지 쪽)은 점선이 아니라 지금은 못 감 → 기다림
    kw = dict(course_known=True, fork_zone=True, cam_obs=cam())
    v, _ = oa.step(0.0, False, True, 0.5, now=0.0, **kw)
    assert v == 0.0 and oa.reason == 'fork_block'
    v, _ = oa.step(0.0, False, True, 0.5, now=1.0, **kw)
    assert v == 0.0 and oa.reason == 'fork_block'
    v, _ = oa.step(0.0, False, True, 0.5, now=1.6, **kw)
    assert v > 0.0 and oa.info.get('fork_block_released')   # 하던 회피를 마저 함


def test_best_effort_side_only_for_lane_blocked_far_enough():
    oa = ObjAvoid(best_effort_margin=0.15)
    oa.info['rejected'] = {0: 'blocked 0.42', 1: 'solid', -1: 'lane_blocked 0.67'}
    assert oa._best_effort_side(0.42) == -1 and oa.info['best_effort'] == 0.67
    oa.info['rejected'] = {0: 'blocked 0.42', 1: 'solid', -1: 'lane_blocked 0.50'}   # 0.15 넘게 멀지 않음
    assert oa._best_effort_side(0.42) is None
    oa.info['rejected'] = {0: 'blocked 0.42', 1: 'occupied', -1: 'solid'}             # 바로 옆 박스·실선은 X
    assert oa._best_effort_side(0.42) is None
    oa.info['rejected'] = {0: 'blocked 0.42', -1: 'lane_blocked 0.67'}
    assert oa._best_effort_side(0.42, fork_direction=1) is None                       # 갈림길 반대쪽 X


def test_fork_vote_unanimous_few_frames():
    """12-14 bag 135218: B 가 5 프레임만 (33,24,22,39,44 px) → 4 번째에 확정."""
    v = ForkVote(20, 8, 7, unanimous=4)
    assert [v.add(-1, h) for h in (33, 24, 22, 39)] == [0, 0, 0, -1]
    # 12-10 bag 141146 56.3~58.2 초: B B B A B B A B B B A → 반대 표가 섞이면 확정 안 함
    v = ForkVote(20, 8, 7, unanimous=4)
    for s in (-1, -1, -1, 1, -1, -1, 1, -1, -1, -1, 1):
        assert v.add(s, 22) == 0


def test_wall_two_lane_change_skips_occupied_side():
    """12-14 bag 135218 49.9 초: 1차로, 1·2차로 박스가 나란히 0.76 m, 3차로 빔 → 두 칸 오른쪽."""
    oa = _known_lane(1)
    oa.wall_x2_gap = 0.7
    oa.stuck_sec = 0.0
    wall = cam((1.02, 0.0), (1.02, -0.52))
    _, change = run(oa, 0.0, wall, left=False, right=True, course_known=True, center=True, now=0.0,
                    change_confirm_sec=0.35)
    assert change == -2 and oa.info.get('wall') is not None
    # 너무 가까우면 두 칸 못 빠짐 → 안 함
    oa = _known_lane(1)
    oa.wall_x2_gap = 0.7
    _, change = run(oa, 0.0, cam((0.86, 0.0), (0.86, -0.52)), left=False, right=True, course_known=True,
                    center=True, now=0.0)
    assert change != -2
    # 옆 차로 박스가 나란히가 아니면 (훨씬 뒤) 벽 아님
    oa = _known_lane(1)
    oa.wall_x2_gap = 0.7
    _, change = run(oa, 0.0, cam((1.02, 0.0), (1.6, -0.52)), left=False, right=True, course_known=True,
                    center=True, now=0.0)
    assert oa.info.get('wall') is None


def test_lidar_box_beyond_solid_edge_fixes_lane_index():
    """12-14 bag 141201: LiDAR 박스가 '실선' 너머 옆 차로 가운데에 3 프레임 연속 → 그 선은 점선, 차로 번호 고침."""
    oa = _known_lane(1)
    oa.lidar_lane_fix = 0.15
    oa.lidar_fix_frames = 3
    oa.state = oa.ACTIVE
    box = cam((1.2, 0.52))            # 왼쪽 차로 가운데 (1차로라면 트랙 밖)
    oa.lidar_obs = box
    for _ in range(2):
        oa._lidar_lane_fix(0.0)
    assert oa.lane_idx == 1           # 2 프레임은 아직
    oa._lidar_lane_fix(0.0)
    assert oa.lane_idx == 2 and oa.idx_from_lidar
    assert oa.edge_fix[1] >= 0.0


def test_lane_recovery_never_turns_back_against_fork_change():
    """12-14 bag 142921 87.6 초: 갈림길 A 좌변경 중 차선을 놓치자 예전 차로 방향으로 우 최대 0.3 초 → 표지판 쪽 직진.
    갈림길 쪽 변경이면 목표까지 남은 거리와 상관없이 반대쪽으로 되돌리지 않는다."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.heading_recovery_min = 0.15
    _, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((1.1, 0.0)), course_known=True, center=True, now=0.0)
    assert change == -1
    oa.fork_side, oa.fork_until = -1, 10.0
    oa.map.reset()
    oa.step(0.1, True, True, 0.30, cam_obs=cam(), lat=-0.02, heading=0.42, steer=-0.10, now=1.0)
    v, _ = oa.step(0.15, True, True, 0.0, cam_obs=cam(), steer=-0.10, allow_lane_recovery=True, now=1.2)
    assert v > 0.0 and oa.reason == 'lane_recovery'
    assert oa.info['recover_steer'] == 0.0
    # 갈림길이 아니면 남은 거리 0.02 m 라 차선 방향으로 되돌림 (기존 동작)
    oa.fork_side = 0
    oa.recovery_start = None
    oa.step(0.18, True, True, 0.0, cam_obs=cam(), steer=0.0, allow_lane_recovery=True, now=1.3)
    assert oa.info['recover_steer'] > 0.3


def test_align_creep_skipped_when_box_already_close():
    """12-14 bag 142921 40.2~41.7 초: 커브 출구에서 0.98 m 에 처음 본 박스를 똑바로 설 때까지 1.5 초 기다리다 0.83 m 에서
    두 칸 변경 → 못 비킴. align_max_gap 안이면 기다리지 않고 바로 판단."""
    path = np.array([[x, -0.25 * x] for x in np.linspace(0.45, 1.5, 12)])   # 1.2 m 에서 0.30 m 휨
    box = cam((1.25, -0.31))
    for gap, want in ((0.0, 'align_creep'), (1.1, None)):
        oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, align_bend=0.15, align_max_gap=gap,
                      creep_decide_gap=0.8, blocked_approach_speed=0.2)
        run(oa, 0.0, box, course_known=True, lane_path=path)
        assert oa.info['blocked'] is not None
        if want:
            assert oa.reason == want
        else:
            assert oa.reason != 'align_creep'


def test_lidar_boxes_keep_box_and_drop_wall():
    from autorace_objavoid.core import lidar_boxes
    box = np.array([[1.0, y] for y in np.linspace(0.40, 0.70, 8)])
    wall = np.array([[x, -0.9] for x in np.linspace(0.2, 2.2, 40)])
    out = lidar_boxes(np.vstack([box, wall]))
    assert len(out) == 1 and abs(out[0, 0] - 1.0) < 1e-6 and out[0, 1] >= 0.39


def test_lidar_box_blocks_side_camera_missed():
    """12-14 bag 175846 50.1 초: 카메라가 왼쪽 차로 박스를 못 넣어 그쪽으로 변경 → LiDAR 박스로 거부."""
    oa = _known_lane(2)
    oa.lidar_box_range = 2.0
    for i in range(3):
        oa.step(0.05 * i, True, True, 0.45, cam_obs=cam(), course_known=True, center=True, now=0.1 * i)
    side_pts = np.array([[1.2, y] for y in np.linspace(oa.w - 0.15, oa.w + 0.15, 8)])
    oa.lidar_raw = lidar_boxes_of(side_pts)
    assert oa._reject(1, 0.0, np.zeros((0, 3))) == 'lidar_occupied'
    assert oa._reject(-1, 0.0, np.zeros((0, 3))) is None


def lidar_boxes_of(pts):
    from autorace_objavoid.core import lidar_boxes
    return lidar_boxes(pts)


def test_fork_zone_finishes_avoid_change():
    """12-14 bag 175846 84~116 초: 회피 변경이 안 끝난 채 갈림길 → objavoid 가 커브까지 잡다 정지. 완료 처리하고 넘김."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.fork_finish_change = True
    _, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((1.1, 0.0)), course_known=True, center=True, now=0.0)
    assert change == -1 and oa.state == oa.CHANGING
    oa.map.reset()
    v, change = oa.step(0.3, True, True, 0.45, cam_obs=cam(), lat=-0.2, heading=0.1, fork_zone=True, now=1.0)
    assert v is None and change == 0 and oa.state == oa.IDLE and oa.reason == 'fork_change_done'
    assert oa.lane_idx == 2


def test_lidar_clears_ghost_memory_but_keeps_seen_or_hidden_box():
    """12-14 bag 181843 65~75 초: 앞이 빈데 기억 박스로 정지. LiDAR 가 그 자리를 봤는데 점이 없으면 지움."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.lidar_clear_range = 0.9
    oa.step(0.0, False, True, 0.45, cam_obs=cam((oa.front + 0.5, 0.0)), course_known=True, center=True, now=0.0)
    assert len(oa.map.obs) == 1
    floor = np.array([[2.5, y] for y in np.linspace(-1.0, 1.0, 30)])   # 먼 벽만
    face = np.array([[oa.front + 0.5, y] for y in np.linspace(-0.1, 0.1, 5)])
    oa.scan_points = np.vstack([floor, face])
    oa._lidar_clear_memory()
    assert len(oa.map.obs) == 1                       # 박스 앞면이 보임 → 유지
    blocker = np.array([[oa.front + 0.2, y] for y in np.linspace(-0.2, 0.2, 9)])
    oa.scan_points = np.vstack([floor, blocker])
    oa._lidar_clear_memory()
    assert len(oa.map.obs) == 1                       # 앞 물체에 가려짐 → 유지
    oa.scan_points = floor
    oa._lidar_clear_memory()
    assert len(oa.map.obs) == 0 and oa.info['lidar_cleared'] == 1


def test_lidar_escape_creeps_away_from_box_on_front_corner():
    """12-14 bag 182422 51.3~57 초: 차로 경로는 비었는데 왼쪽 앞 박스 모서리가 정면 0.25 → 6 초 정지.
    LiDAR 로 오른쪽으로 비는 조향을 찾아 기어서 빠진다."""
    def run(speed):
        oa = _known_lane(2)
        oa.map.min_hits = 1
        oa.lidar_escape_speed = speed
        box = cam((oa.front + 0.20, 0.17))            # 왼쪽으로 치우친 앞 박스 (차 폭 통로에 걸침)
        scan = np.array([[oa.front + 0.26, y] for y in np.linspace(0.03, 0.30, 12)] +
                        [[2.5, y] for y in np.linspace(-1.0, 1.0, 20)])
        path = np.array([[x, -0.35] for x in np.linspace(0.4, 1.2, 10)])   # 차로는 오른쪽
        v, _ = oa.step(0.0, True, True, 0.45, cam_obs=box, course_known=True, center=True, lat=-0.35,
                       heading=0.0, lane_path=path, scan_points=scan, lane_steer=0.0)
        return v, oa
    v, oa = run(0.0)
    assert v == 0.0 and oa.reason == 'obstacle_close'
    v, oa = run(0.12)
    assert v == 0.12 and oa.reason == 'lidar_escape_creep'
    assert oa.info['merge_steer'] < 0


def test_change_not_cut_while_avoided_box_still_in_front():
    """12-14 bag 182422 51.2 초: 목표 차로 앞 박스(0.87) 로 변경을 끊었는데 피하던 박스가 아직 정면 0.22 → 정지."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    oa.change_target_gap = 0.9
    _, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((1.1, 0.0)), course_known=True, center=True, now=0.0)
    assert change == -1 and oa.state == oa.CHANGING
    oa.map.reset()
    front_box = cam((oa.front + 0.20, 0.10))
    oa.step(0.3, True, True, 0.45, cam_obs=front_box, lat=-0.25, heading=0.1, course_known=True,
            center=True, now=1.0)
    assert oa.state == oa.CHANGING and 'change_target_blocked' not in oa.info


# ----- 12-14 bag 184302: 변경 중 정지 교착 -----

def test_recover_block_gap_lets_lane_recovery_move_with_box_beyond_it():
    """bag 184302 63.5~70.5 초: 정면 박스 0.39 m(앞 범퍼 기준)에서 재탐색이 안 움직여 7 초 교착.
    recover_block_gap 을 줄이면 박스가 그 안이 아닌 한 저속으로 움직인다."""
    oa = _lane_recovery_start()
    oa.recover_block_gap = 0.15
    v, _ = oa.step(0.1, True, True, 0.30, cam_obs=cam((0.65, 0.0)), allow_lane_recovery=True, now=1.1)
    assert v == 0.20 and oa.reason == 'lane_recovery'
    # 정말 코앞이면 여전히 멈춤
    oa = _lane_recovery_start()
    oa.recover_block_gap = 0.15
    v, _ = oa.step(0.1, True, True, 0.30, cam_obs=cam((0.36, 0.0)), allow_lane_recovery=True, now=1.1)
    assert v == 0.0 and oa.reason == 'obstacle_close'


def test_change_stall_aborts_change_after_timeout():
    oa = _lane_recovery_start()
    oa.change_stall_sec = 3.0
    box = cam((0.65, 0.0))
    for t in (1.1, 2.0, 3.0, 3.9):
        v, _ = oa.step(0.1, True, True, 0.30, cam_obs=box, allow_lane_recovery=True, now=t)
        assert v == 0.0 and oa.state == oa.CHANGING
    v, _ = oa.step(0.1, True, True, 0.30, cam_obs=box, allow_lane_recovery=True, now=4.2)
    assert oa.state == oa.ACTIVE and oa.reason == 'change_stalled'
    assert oa.info.get('change_stalled')


def test_change_stall_timer_resets_when_car_moves():
    oa = _lane_recovery_start()
    oa.change_stall_sec = 3.0
    box = cam((0.65, 0.0))
    oa.step(0.1, True, True, 0.30, cam_obs=box, allow_lane_recovery=True, now=1.1)
    assert oa.change_stall_t is not None
    oa.recover_block_gap = 0.15
    v, _ = oa.step(0.1, True, True, 0.30, cam_obs=box, allow_lane_recovery=True, now=1.3)
    assert v > 0.0 and oa.change_stall_t is None


def test_change_stall_off_by_default():
    oa = _lane_recovery_start()
    box = cam((0.65, 0.0))
    for t in (1.1, 5.0, 9.0):
        oa.step(0.1, True, True, 0.30, cam_obs=box, allow_lane_recovery=True, now=t)
    assert oa.state == oa.CHANGING


def test_change_steer_ignores_implausible_lateral_error():
    """bag 184302 61~63 초: 한 칸 변경인데 횡오차 -1.1 m → 계속 최대 조향으로 40~50° 틀어짐."""
    assert change_steer(-1, -1.1, 0.0, -0.2, 0.349, 0.447) == (-0.447, True)             # 예전 동작
    assert change_steer(-1, -1.1, 0.0, -0.2, 0.349, 0.447, max_lat=0.95) == (-0.2, False)
    assert change_steer(-1, -0.6, 0.0, -0.2, 0.349, 0.447, max_lat=0.95) == (-0.447, True)
    # 두 칸 변경은 한계가 두 배
    assert change_steer(-2, -1.5, 0.0, -0.2, 0.349, 0.447, max_lat=0.95) == (-0.447, True)


def test_change_steer_taper_releases_lock_near_max_yaw():
    # yaw = -heading × sgn. 오른쪽 변경(sgn -1)이면 yaw = heading
    far, _ = change_steer(-1, -0.6, 0.1, -0.1, 0.349, 0.447, max_yaw=0.53, taper=0.15)
    assert far == -0.447
    mid, full = change_steer(-1, -0.6, 0.455, -0.1, 0.349, 0.447, max_yaw=0.53, taper=0.15)
    assert -0.447 < mid < -0.1 and not full
    over, full = change_steer(-1, -0.6, 0.6, -0.1, 0.349, 0.447, max_yaw=0.53, taper=0.15)
    assert not full and abs(over) < 0.447      # max_yaw 를 넘으면 최대 조향 대신 정렬 조향


# ----- 12-14 bag 195243: 옆 모서리 탈출 · 갈림길 반대쪽 회피 · 변경 뒤 차로 번호 -----

def test_lidar_escape_also_when_camera_box_front_is_at_bumper():
    """bag 195243 57.4~65 초: 왼쪽 박스 앞면이 범퍼 옆(앞막힘 0.02) → 탈출이 안 돼 7 초 정지."""
    def run(side_gap):
        oa = _known_lane(2)
        oa.map.min_hits = 1
        oa.lidar_escape_speed = 0.12
        oa.lidar_escape_side_gap = side_gap
        box = cam((oa.front + 0.02, 0.17),            # 앞면이 범퍼 줄, 왼쪽으로 치우침 (카메라 앞막힘 0.02)
                  (oa.front + 0.05, 0.55), (oa.front + 0.6, -0.5))   # 왼쪽·오른쪽 차로도 막힘 → no_path
        scan = np.array([[oa.front + 0.03, y] for y in np.linspace(0.16, 0.30, 8)] +   # LiDAR: 차 폭 밖 옆 모서리
                        [[2.5, y] for y in np.linspace(-1.0, 1.0, 20)])
        path = np.array([[x, 0.0] for x in np.linspace(0.4, 1.2, 10)])
        v, _ = oa.step(0.0, True, True, 0.45, cam_obs=box, course_known=True, center=True, lat=0.0,
                       heading=0.0, lane_path=path, scan_points=scan, lane_steer=0.0)
        return v, oa
    v, oa = run(0.0)
    assert v == 0.0 and oa.info['blocked'] is not None and oa.reason != 'lidar_escape_creep'
    v, oa = run(0.05)
    assert v == 0.12 and oa.reason == 'lidar_escape_creep' and oa.info['merge_steer'] < 0


def test_fork_detour_avoids_to_opposite_side_when_sign_side_is_boxed():
    """bag 195243 67.6 초~: B(오른쪽) 확정, 앞·오른쪽 박스, 왼쪽 비었는데 fork_direction 으로 끝까지 정지."""
    def run(detour):
        oa = ObjAvoid(prefer=1, fork_block_sec=1.0, fork_detour=detour)
        oa.map.min_hits = 1
        oa.on_fork(-1, 0.0)
        boxes = cam((1.25, 0.0), (0.9, -0.5))
        out = [oa.step(0.0, True, True, 1.0, cam_obs=boxes, course_known=True, fork_zone=True, now=t)
               for t in (0.05, 0.5, 1.5)]
        return out, oa
    out, oa = run(False)
    assert all(change == 0 for _, change in out) and oa.info['rejected'][1] == 'fork_direction'
    out, oa = run(True)
    assert out[0][1] == 0 and out[-1][1] == 1     # fork_block_sec 기다린 뒤 왼쪽


def test_fork_detour_keeps_sign_side_when_it_is_free():
    oa = ObjAvoid(prefer=1, fork_block_sec=1.0, fork_detour=True)
    oa.map.min_hits = 1
    oa.on_fork(-1, 0.0)
    _, change = oa.step(0.0, True, True, 1.0, cam_obs=cam((1.25, 0.0)), course_known=True, fork_zone=True, now=0.05)
    assert change == -1 and oa.info['rejected'][1] == 'fork_direction'


def test_change_target_blocked_uses_observed_lane_idx():
    """bag 195243 66.7 초: 출발 차로 번호가 틀려(2 로 믿음, 실제 3) 왼쪽 변경을 1차로로 끝냄 → 경계 L/R 점선(2차로)인데
    왼쪽을 off_track 으로 빼고 정지. 변경 뒤 새로 본 경계 조합을 먼저 믿는다."""
    oa = _known_lane(2)
    oa.map.min_hits = 1
    oa.change_target_gap = 0.9
    _, change = oa.step(0.0, True, True, 0.45, cam_obs=cam((1.1, 0.0), (0.9, -0.5)), course_known=True,
                        center=True, now=0.0)
    assert change == 1 and oa.change_target_idx == 1
    oa.map.reset()
    path = np.array([[x, 0.0] for x in np.linspace(0.4, 1.2, 10)])
    for i, t in enumerate((1.0, 1.1, 1.2, 1.3)):
        oa.step(0.5 + 0.05 * i, True, True, 0.45, cam_obs=cam((oa.front + 0.7, 0.0)), lat=0.0, heading=0.0,
                lane_path=path, left_tracked=True, right_tracked=True, course_known=True, center=True, now=t)
    assert oa.info.get('change_target_blocked') is not None or oa.state == oa.ACTIVE
    assert oa.lane_idx == 2


def _recover_wait_start(wait_sec):
    """오른쪽 변경 요청 직후 새 차선을 한 번도 못 본 상태 (lane_recovery_wait)."""
    oa = _known_lane(1)
    oa.map.min_hits = 1
    _, change = oa.step(0.0, False, True, 0.45, cam_obs=cam((1.1, 0.0)),
                        course_known=True, center=True, now=0.0)
    assert change == -1
    oa.map.reset()
    oa.recover_wait_sec = wait_sec
    return oa


def test_recover_wait_creeps_toward_change_side_when_lidar_clear():
    """bag 204850 58.6~69.9 초: 변경 요청 직후 차선을 놓쳐 서 있으니 화면이 안 바뀌어 11 초 교착.
    recover_wait_sec 지나면 LiDAR 로 빈 쪽을 확인하고 변경 방향(오른쪽)으로 기어간다."""
    scan = np.array([[0.35, y] for y in np.linspace(0.30, 0.45, 6)] +    # 왼쪽 옆 박스
                    [[2.5, y] for y in np.linspace(-1.0, 1.0, 20)])
    oa = _recover_wait_start(1.0)
    v, _ = oa.step(0.0, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=True, scan_points=scan, now=0.5)
    assert v == 0.0 and oa.reason == 'lane_recovery_wait'
    v, _ = oa.step(0.0, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=True, scan_points=scan, now=1.6)
    assert v > 0.0 and oa.reason == 'lane_recovery'
    assert oa.info['recover_steer'] < 0 and oa.info.get('recover_side')
    # 같은 재탐색이 이어지는 동안 오른쪽 조향 유지
    v, _ = oa.step(0.05, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=True, scan_points=scan, now=1.7)
    assert v > 0.0 and oa.info['recover_steer'] < 0


def test_recover_wait_keeps_waiting_when_lidar_blocked_or_off():
    blocked = np.array([[0.30, y] for y in np.linspace(-0.4, 0.4, 30)])   # 범퍼 바로 앞 벽
    oa = _recover_wait_start(1.0)
    oa.step(0.0, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=True, scan_points=blocked, now=0.5)
    v, _ = oa.step(0.0, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=True, scan_points=blocked, now=2.0)
    assert v == 0.0 and oa.reason == 'lane_recovery_wait'
    oa = _recover_wait_start(0.0)   # 끄면 예전처럼 대기
    clear = np.array([[2.5, y] for y in np.linspace(-1.0, 1.0, 20)])
    for t in (0.5, 2.0, 5.0):
        v, _ = oa.step(0.0, True, True, 0.0, cam_obs=cam(), allow_lane_recovery=True, scan_points=clear, now=t)
    assert v == 0.0 and oa.reason == 'lane_recovery_wait'
