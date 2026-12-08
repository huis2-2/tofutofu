import numpy as np

from autorace_objavoid.core import (DASHED, SOLID, UNKNOWN, Boundary, ObjAvoid, ObstacleMap, body_hits, change_poses,
                                    boxes_to_footprints, refine_with_lidar, scan_to_points)


def box(x, y, n=10):
    """LiDAR 로 본 박스 앞면 (점 n 개)."""
    return np.column_stack([np.full(n, x), np.linspace(y - 0.1, y + 0.1, n)])


def obs(x, y, half=0.12):
    """카메라 바닥 자국 [x, y_right, y_left]."""
    return [x, y - half, y + half]


def cam(*items):
    return np.array([obs(*i) for i in items]).reshape(-1, 3)


EMPTY = np.zeros((0, 2))


def run(oa, s, cam_obs, pts=EMPTY, left=True, right=True, v_lane=1.0, **kw):
    """카메라 장애물은 min_hits 번 봐야 쓰므로 같은 위치에서 두 번 넣는다."""
    oa.step(s, pts, left, right, v_lane, cam_obs=cam_obs, **kw)
    return oa.step(s, pts, left, right, v_lane, cam_obs=cam_obs, **kw)


def test_camera_obstacle_changes_to_free_dashed_side():
    oa = ObjAvoid(prefer=1)
    v, change = run(oa, 0.0, cam((1.25, 0.0), (0.9, 0.5)), course_known=True)  # 앞, 왼쪽 막힘 → 오른쪽
    assert change == -1 and v == 0.5
    assert oa.state == oa.CHANGING
    v, change = oa.step(0.1, EMPTY, True, True, 1.0, cam_obs=cam(), course_known=True)
    assert change == 0  # 변경 중


def test_change_completes_when_lateral_settles():
    oa = ObjAvoid(settle_frames=3)
    speed, _ = run(oa, 0.0, cam((1.25, 0.0)), course_known=True, now=0)
    assert oa.state == oa.CHANGING
    s = 0.0
    for i in range(1, 161):
        assert speed > 0
        s += speed * 0.025
        speed, _ = oa.step(s, EMPTY, True, True, 1.0, cam_obs=cam(),
                           lat=0.02 if s >= 2 * oa.arc_length else 0.4,
                           steer=oa.planned_steer or 0, course_known=True, now=i * 0.025)
        if oa.state == oa.ACTIVE:
            break
    assert oa.state == oa.ACTIVE and oa.reason == 'change_done'
    # 반대 조향은 나란해지면(a ≤ 0.05) 끝나고 차선 노드 조향으로 넘김 (2-A)
    assert abs(oa.map.y - oa.w) < 0.02 and abs(oa.map.yaw) < 0.06


def test_change_continues_until_lane_settles():
    # 거리·시간이 지나도 차선이 정렬될 때까지 변경을 끊지 않는다 (예전 change_timeout → 와리가리)
    oa = ObjAvoid()
    run(oa, 0.0, cam((1.25, 0.0)), course_known=True)
    assert oa.state == oa.CHANGING
    for i in range(1, 40):   # 3.9 m, 19.5 초 동안 차선 정렬 안 됨 (차는 계획 조향대로 움직임)
        oa.step(0.1 * i, EMPTY, True, True, 1.0, cam_obs=cam(), lat=0.4, course_known=True, now=i * 0.5,
                steer=oa.planned_steer or 0.0)
    assert oa.state == oa.CHANGING and not oa.info.get('cancel_change')
    for i in range(40, 47):
        oa.step(0.1 * i, EMPTY, True, True, 1.0, cam_obs=cam(), lat=0.0, course_known=True, now=i * 0.5,
                steer=oa.planned_steer or 0.0)
    assert oa.state != oa.CHANGING      # 정렬 → change_done (장애물 없으면 바로 exit 로 IDLE)


def test_lidar_only_object_does_not_start_avoidance_with_camera():
    oa = ObjAvoid()
    v, change = run(oa, 0.0, cam(), pts=box(0.8, 0.0), course_known=True)   # 카메라엔 없음, LiDAR 만
    assert v is None and change == 0                     # 라벨 없는 물체로 회피 시작 X (멀리 있음)


def test_lidar_safety_stop_for_close_unknown_object():
    oa = ObjAvoid()
    v, _ = run(oa, 0.0, cam(), pts=box(0.26 + 0.15, 0.0), course_known=True)
    assert v == 0.0 and oa.reason == 'lidar_safety'


def test_no_change_over_solid():
    oa = ObjAvoid()
    v, change = run(oa, 0.0, cam((0.6, 0.0)), left=False, right=False, course_known=True)
    assert change == 0 and v is not None and v <= 0.25
    rej = oa.info['rejected']
    assert rej[0] == 'blocked 0.34' and rej[1] == SOLID and rej[-1] == SOLID


def test_unknown_boundary_uses_recent_state():
    oa = ObjAvoid()
    oa.step(0.0, EMPTY, True, True, 1.0, cam_obs=cam(), course_known=True)   # 점선 확인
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
    assert oa.step(0.1, EMPTY, True, True, 1.0, cam_obs=cam(), cone_active=True) == (None, 0)
    assert oa.state == oa.IDLE


def test_side_blind_spot_uses_lidar():
    oa = ObjAvoid()
    # 왼쪽 차로 바로 옆(카메라 사각)에 LiDAR 점 → 왼쪽 탈락, 오른쪽으로
    v, change = run(oa, 0.0, cam((1.25, 0.0)), pts=box(0.1, 0.5), course_known=True)
    assert change == -1


def test_obstacle_map_remembers_passing_obstacle():
    m = ObstacleMap(min_hits=1)
    m.add(cam((0.6, 0.5)))
    m.move(0.5, 0.0)
    v = m.vehicle()
    assert np.allclose(v[0], [0.1, 0.38, 0.62], atol=1e-6)


def test_refine_with_lidar():
    out = refine_with_lidar(cam((0.9, 0.0)), box(0.82, 0.0))
    assert abs(out[0, 0] - 0.82) < 1e-9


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


def test_lidar_fallback_without_camera():
    oa = ObjAvoid()
    oa.on_yolo(0.0)
    pts = np.vstack([box(1.25, 0.0), box(0.9, 0.55)])
    v, change = oa.step(0.0, pts, True, True, 1.0)        # cam_obs=None → 예전처럼 LiDAR
    assert change == -1


def test_scan_conversion():
    pts = scan_to_points([1.0], 0.0, 0.01, lidar_x=0.2, lidar_yaw=0.0)
    assert np.allclose(pts, [[1.2, 0.0]])


def test_fork_moves_to_outer_lane_on_sign_side():
    oa = ObjAvoid()
    oa.on_fork(+1, 0.0)                       # A → 왼쪽
    v, change = oa.step(0.0, EMPTY, True, True, 1.0, course_known=True, cam_obs=cam())
    assert v is None and change == 1          # 가운데 차선(왼쪽 점선) → 왼쪽으로
    v, change = oa.step(0.3, EMPTY, True, True, 1.0, course_known=True, cam_obs=cam())
    assert change == 0                        # cooldown
    v, change = oa.step(1.0, EMPTY, False, True, 1.0, course_known=True, cam_obs=cam())
    assert change == 0                        # 왼쪽이 실선 = 바깥 차선 도착


def test_blocked_prefers_fork_side():
    oa = ObjAvoid(prefer=1)
    oa.on_fork(-1, 0.0)                       # B → 오른쪽
    c = cam((0.8, 0.0))
    _, first = oa.step(0.0, EMPTY, True, True, 1.0, cam_obs=c, course_known=True)
    _, second = oa.step(0.0, EMPTY, True, True, 1.0, cam_obs=c, course_known=True)
    assert first == -1 and second == 0        # 한 번만, 갈림길 방향으로


def test_not_allowed_outside_stage():
    oa = ObjAvoid(require_yolo=False)
    assert oa.step(0.0, box(0.8, 0.0), True, True, 1.0, allowed=False) == (None, 0)


def test_checks_swept_body_before_choosing_side():
    oa = ObjAvoid()
    # 차로별 검사 범위 사이(y=0.20~0.30)에만 걸치는 장애물
    _, change = run(oa, 0, cam((1.25, 0), (0.55, 0.25, 0.05)), course_known=True)
    # 1-C: 옆 차로 물체로 원호가 겹치는 쪽은 빼지 않고 순위만 낮춤 → 빈 쪽(오른쪽)
    assert change == -1 and oa.info['demoted'][1] == 'change_path'
    oa = ObjAvoid()
    # 앞 박스가 너무 가까우면 어느 쪽으로 꺾어도 차체가 닿는다.
    assert run(oa, 0, cam((0.8, 0)), course_known=True) == (0.0, 0)


def test_passing_box_extends_past_its_front_face():
    oa = ObjAvoid()
    for _ in range(2):
        oa.map.add(cam((0.6, 0.5)))
    oa.map.move(0.65, 0)
    bounds = oa.map.bounds()
    assert np.allclose(bounds, [[-0.05, 0.35, 0.38, 0.62]])
    assert not oa.side_free(bounds, EMPTY, 1)
    assert not oa.side_free(oa.map.vehicle(), EMPTY, 1)
    oa.map.move(0.6, 0)
    assert oa.side_free(oa.map.bounds(), EMPTY, 1)


def test_blocked_arc_replans_after_one_second():
    oa = ObjAvoid()
    assert run(oa, 0, cam((1.4, 0)), course_known=True, now=10)[1] == 1
    def tick(now, pts, **kw):
        return oa.step(0.1, pts, True, True, 1, cam_obs=cam(), lat=0.4, now=now, **kw)
    hazard = box(0.36, 0)
    assert tick(10.1, hazard) == (0.0, 0)
    # 취소해도 차선 추적은 초기화하지 않고, 아직 원래 차로라 차선 노드 목표만 되돌림 (2-A)
    assert tick(11.2, hazard) == (0.0, -1) and oa.info['cancel_change'] == -1
    assert tick(11.3, hazard) == (0.0, 0) and 'rejected' in oa.info
    assert tick(11.4, EMPTY, scan_fresh=False) == (0.0, 0)
    # 새 스캔: 정면은 열렸고 이전에 요청한 왼쪽 차로가 막혔다.
    assert tick(11.5, box(0.5, 0.5)) == (oa.avoid_speed, -1)


def test_slow_change_is_not_cut_by_time():
    # 느려도 조금씩 진행하면 시간으로 끊지 않는다 (예전 4 초 한도 → bag 141020 와리가리)
    oa = ObjAvoid()
    run(oa, 0, cam((1.4, 0)), course_known=True, now=0)
    for i in range(1, 21):
        oa.step(0.03*i, EMPTY, True, True, 1, cam_obs=cam(), lat=0.4, now=i/2)
    assert not oa.info.get('cancel_change') and oa.state == oa.CHANGING


def _three_lane():
    return ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, turn_radius=0.72,
                    obstacle_map=ObstacleMap(0.26, box_depth=0.2), prefer=1)


def test_two_lane_change_when_next_lane_occupied_from_edge_lane():
    oa = _three_lane()
    # 왼쪽 = 노란 실선(가장자리), 앞 박스 + 바로 오른쪽 차로 조금 더 앞 박스 → 오른쪽 두 칸
    v, change = run(oa, 0.0, cam((1.3, 0.0), (1.7, -0.62)), left=False, right=True, course_known=True)
    assert change == -2 and v > 0                     # 바로 옆 차로 박스보다 비어 있는 3차로가 멀다 (1-C 순위)
    assert oa.info['lane_obs']['-1'] is not None and oa.info['lane_obs']['-2'] is None


def test_no_two_lane_change_from_middle_lane():
    oa = _three_lane()
    # 양쪽 다 점선 = 가운데 차로 → 두 칸 갈 곳 없음
    v, change = run(oa, 0.0, cam((1.3, 0.0), (1.7, -0.62), (1.7, 0.62)), left=True, right=True,
                    course_known=True)
    assert abs(change) != 2 and abs(oa.change_side) != 2
    assert change == 1                                # 1-C: 옆 차로 박스가 내 차로 것보다 멀면 서지 않고 한 칸 (prefer 왼쪽)


def test_blocked_one_lane_change_upgrades_to_two_lanes():
    oa = _three_lane()
    v, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True, lat=0.0)
    assert change == -1
    # 변경 시작 직후 옮겨 갈 차로 앞에 박스가 새로 보임 → 서지 않고 두 칸으로
    new = cam((1.25, 0.0), (1.2, -0.62))
    oa.step(0.05, EMPTY, False, True, 1.0, cam_obs=new, course_known=True, lat=0.0)
    v, change = oa.step(0.05, EMPTY, False, True, 1.0, cam_obs=new, course_known=True, lat=0.0)
    assert oa.change_side == -2 and change == -1 and v > 0


def test_lidar_points_inside_own_body_are_ignored():
    oa = _three_lane()
    self_pts = np.array([[0.17, 0.0], [0.17, -0.01], [0.17, 0.0], [0.17, -0.01], [0.16, 0.0]])
    v, change = run(oa, 0.0, cam((1.3, 0.0)), pts=self_pts, left=False, right=True, course_known=True, lat=0.0)
    assert change == -1
    v, change = oa.step(0.05, self_pts, False, True, 1.0, cam_obs=cam((1.25, 0.0)), course_known=True, lat=0.0)
    assert oa.reason != 'change_path_blocked' and v > 0     # 자기 차체 점으로 멈추지 않음


def test_fallback_takes_unknown_boundary_instead_of_stopping():
    oa = _three_lane()
    # 경계를 아직 못 봄 (차선 변경 직후) → 원래는 no_path 정지
    v, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=False, left_tracked=False,
                    right_tracked=False, course_known=True)
    assert change in (1, -1) and v > 0 and oa.info.get('fallback')


def test_fallback_never_crosses_solid():
    oa = _three_lane()
    # 양쪽 실선: 앞 박스가 no_path_creep_gap(1.0 m) 보다 멀면 서행으로 다가가고, 가까워지면 정지. 변경은 안 함
    v, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=False, course_known=True)
    assert change == 0 and 0.0 < v < 0.5 and oa.info.get('creep')
    v, change = run(oa, 0.1, cam((1.2, 0.0)), left=False, right=False, course_known=True)
    assert change == 0 and v == 0.0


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


def _drive_staggered(creep_gap, steps=200, dt=1 / 30):
    """12-07 bag 140237 배치: 왼쪽 가장자리 차로. 내 차로 1.85 m 앞 박스, 오른쪽 차로 0.6 m·1.6 m 앞 박스.
    직진하며 박스가 다가오게 하고, 처음 차선 변경 요청이 나오는 곳을 본다."""
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, turn_radius=0.72, prefer=1,
                  obstacle_map=ObstacleMap(0.26, box_depth=0.2), no_path_creep_gap=creep_gap)
    world = [(0.6, -0.62), (1.6, -0.62), (1.85, 0.0)]
    s, stopped = 0.0, 0
    for i in range(steps):
        vis = [(x - s, y) for x, y in world if 0.3 < x - s < 2.0]
        v, change = oa.step(s, EMPTY, False, True, 1.0, cam_obs=cam(*vis), course_known=True, lat=0.0,
                            now=i * dt, lane_path=np.array([[0.45, 0.0], [1.5, 0.0]]))
        if change:
            return change, stopped
        stopped = stopped + 1 if v == 0.0 else 0
        if stopped > 60:
            return 0, stopped
        s += (v or 0.0) * dt
    return 0, stopped


def test_no_path_creeps_until_side_box_passes_then_two_lane_change():
    change, _ = _drive_staggered(creep_gap=1.0)
    assert change == -2


def test_staggered_boxes_change_without_creep():
    # 1-C: 예전엔 creep 을 끄면 끝까지 no_path 정지. 이제 옆 박스가 지나가면 서지 않고 두 칸 변경
    change, stopped = _drive_staggered(creep_gap=0.0)
    assert change == -2 and stopped < 60


# ----- 가운데 차로 기본 / 방향 규칙 / 변경 중 정지 (12-07 bag 141204·142915) -----
STRAIGHT = np.array([[x, 0.0] for x in np.linspace(0.4, 1.2, 10)])


def _enter_left_edge(oa, pts=EMPTY, path=STRAIGHT, until=1.0):
    """1차선: 왼쪽 노란 실선만 보이고 오른쪽 선은 못 잡음 (bag 그대로). 가운데로 옮기는 요청이 나오면 반환."""
    s = 0.0
    while s < until:
        v, change = oa.step(s, pts, False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0,
                            right_tracked=False, lane_path=path, center=True, now=s)
        if change:
            return s, v, change
        s += 0.05
    return s, v, 0


def test_center_from_left_edge_lane():
    oa = _three_lane()
    s, v, change = _enter_left_edge(oa)
    assert change == -1 and oa.reason == 'center' and v > 0
    assert s >= oa.center_confirm - 1e-9          # 실선이 확정될 거리만큼 본 뒤
    assert oa.lane_idx == 2


def test_no_center_on_curve_or_when_off():
    oa = _three_lane()
    curve = np.array([[x, 0.3 * x * x] for x in np.linspace(0.4, 1.2, 10)])
    assert _enter_left_edge(oa, path=curve)[2] == 0
    oa = _three_lane()
    v, change = oa.step(0.0, EMPTY, False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0,
                        right_tracked=False, lane_path=STRAIGHT, center=False)
    for s in np.arange(0.05, 1.0, 0.05):
        v, change = oa.step(s, EMPTY, False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0,
                            right_tracked=False, lane_path=STRAIGHT, center=False)
        assert change == 0


def test_no_center_when_lidar_sees_box_in_center_lane():
    # 카메라(1 m)엔 안 보이지만 LiDAR 로 가운데 차로 2 m 앞 박스 → 옮기면 바로 뒤에 갇힘
    oa = _three_lane()
    assert _enter_left_edge(oa, pts=box(2.0, -0.62))[2] == 0


def test_center_aborts_when_box_appears_in_center_lane():
    oa = _three_lane()
    s, _, change = _enter_left_edge(oa)
    assert change == -1
    s += 0.05
    v, change = oa.step(s, box(1.9, -0.62), False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.3,
                        right_tracked=False, lane_path=STRAIGHT, center=True, now=s)
    assert change == 1 and oa.reason == 'center_abort' and v > 0
    assert oa.state == oa.ACTIVE and oa.lane_idx == 1


def test_middle_lane_goes_to_side_with_farther_box():
    oa = _three_lane()
    v, change = run(oa, 0.0, cam((1.3, 0.0), (2.5, 0.62), (2.9, -0.62)), course_known=True)
    assert change == -1                               # 오른쪽 박스가 더 멀다
    oa = _three_lane()
    v, change = run(oa, 0.0, cam((1.3, 0.0), (2.5, 0.62), (2.55, -0.62)), course_known=True)
    assert change == 1                                # 비슷하면 prefer (왼쪽)


def test_only_dashed_side():
    oa = _three_lane()
    _, change = run(oa, 0.0, cam((1.3, 0.0)), left=True, right=False, course_known=True)
    assert change == 1                                # 오른쪽 실선 → 왼쪽만
    oa = _three_lane()
    _, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True)
    assert change == -1


def test_change_continues_when_target_lane_box_appears_far():
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, turn_radius=0.72, two_lane=False,
                  obstacle_map=ObstacleMap(0.26, box_depth=0.2))
    _, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True, lat=0.0)
    assert change == -1
    new = cam((1.25, 0.0), (1.4, -0.62))              # 옮겨 갈 차로 앞쪽에 박스가 새로 보임
    oa.step(0.05, EMPTY, False, True, 1.0, cam_obs=new, course_known=True, lat=0.3)
    v, _ = oa.step(0.05, EMPTY, False, True, 1.0, cam_obs=new, course_known=True, lat=0.3)
    assert oa.reason == 'change_continue' and v > 0   # 예전: change_path_blocked 로 정지


def test_change_stops_when_collision_is_imminent():
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, turn_radius=0.72, two_lane=False,
                  obstacle_map=ObstacleMap(0.26, box_depth=0.2))
    run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True, lat=0.0)
    v, _ = oa.step(0.05, box(0.45, -0.2), False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.3)
    assert oa.reason == 'change_path_blocked' and v == 0.0


def test_body_hits_is_tighter_than_axis_aligned_sweep():
    poses = change_poses(0.72 * np.arccos(1 - 0.62 / 0.72), -1, 0.72, 0.117, -0.162)
    side_box = [[0.06, 0.26, -0.78, -0.42]]           # 옆 차로 박스 (시뮬에서 5 mm 겹침으로 정지하던 것)
    assert not body_hits(poses, 0.33, 0.08, 0.10, side_box, EMPTY, 4)
    assert body_hits(poses, 0.33, 0.08, 0.10, [[0.6, 0.8, -0.5, -0.3]], EMPTY, 4)


def test_fallback_does_not_cross_unseen_edge_line():
    # 번호 모름, 왼쪽 점선 / 오른쪽 못 봄 = 3차선 오른쪽 끝일 수 있음 (흰 실선은 경계로 안 잡힘) → 오른쪽 X
    oa = _three_lane()
    v, change = run(oa, 0.0, cam((1.3, 0.0), (1.4, 0.62)), left=True, right=True, right_tracked=False,
                    course_known=True)
    assert change != -1


def test_lane_idx_counts_changes():
    oa = _three_lane()
    _enter_left_edge(oa)
    assert oa.lane_idx == 2
    _, change = run(oa, 2.0, cam((1.3, 0.0)), left=True, right=True, course_known=True, lat=0.0, center=True)
    assert change in (1, -1) and oa.lane_idx == 2 - change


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


def test_all_lanes_blocked_avoids_nearest():
    # 1차로: 모든 차로에 박스 → 장애물이 가장 먼 차로로 (가까운 것 피함). 2차로 2.4 m, 3차로 3.0 m → 3차로(두 칸)
    oa = _known_lane(1)
    v, change = run(oa, 0.0, cam((1.3, 0.0), (2.4, -0.62), (3.0, -1.24)), left=False, right=True,
                    course_known=True)
    assert change == -2
    # 2차로 박스가 더 멀면 한 칸
    oa = _known_lane(1)
    v, change = run(oa, 0.0, cam((1.3, 0.0), (3.0, -0.62), (2.4, -1.24)), left=False, right=True,
                    course_known=True)
    assert change == -1


def test_similar_distance_prefers_fewer_lanes():
    oa = _known_lane(1)
    v, change = run(oa, 0.0, cam((1.3, 0.0)), left=False, right=True, course_known=True)
    assert change == -1      # 2·3차로 둘 다 비었으면 덜 옮기는 쪽


def _drive_change_from_yaw(oa, psi0, lane_lost_after=None, steps=400):
    """차선 대비 psi0 (rad, + 왼쪽) 틀어진 채 오른쪽 차로로 변경. 차선 노드 횡오차·헤딩은 실제 자세로 계산
    (x_ref 0.55). 반환: 목표 차로 중앙 기준 뒷바퀴 축의 가장 오른쪽 위치 (m, - 오른쪽)."""
    import math as m
    lane_yaw = -psi0                       # 지도 좌표(처음 차 방향 = 0)에서 차선 방향
    c = 0.0                                # 차선 노드가 따라가는 차로 중앙 (차선 좌표)
    s, worst = 0.0, 9.0
    for i in range(steps):
        ca, sa = m.cos(lane_yaw), m.sin(lane_yaw)
        y = -sa * oa.map.x + ca * oa.map.y                 # 차선 좌표 옆 위치
        psi = oa.map.yaw - lane_yaw
        if oa.state == oa.CHANGING:
            c = -oa.w                                      # 차선 노드 목표가 오른쪽 차로로
            worst = min(worst, y - c)
        lat = (c - y - 0.55 * m.sin(psi)) / m.cos(psi)
        lost = lane_lost_after is not None and oa.state == oa.CHANGING and \
            s - oa.last_change_s > lane_lost_after
        ld = 0.5
        y_ld = (c - y - ld * m.sin(psi)) / m.cos(psi)
        lane_steer = max(-0.35, min(0.35, m.atan(2 * 0.26 * y_ld / ld ** 2)))
        v, _ = oa.step(s, EMPTY, True, True, 1.0, cam_obs=cam((1.3, 0.0)) if i < 2 else cam(),
                       course_known=True, lat=None if lost else lat, heading=None if lost else -psi,
                       steer=oa.planned_steer if oa.planned_steer is not None else lane_steer, now=s)
        if i >= 2 and oa.state != oa.CHANGING:
            break
        s += 0.0125
    return worst


def test_edge_guard_keeps_change_inside_target_lane():
    # 12-08 bag 133212: 오른쪽으로 0.2 rad 틀어진 채 오른쪽 변경 → 예전엔 노란 실선 밖으로
    oa = _known_lane(2, prefer=-1)
    worst = _drive_change_from_yaw(oa, -0.2)
    assert worst > -(oa.w / 2) + 0.03          # 뒷바퀴 축이 목표 차로 안
    for psi0 in (-0.35, -0.45):                # 더 틀어져도 차로 안
        oa = _known_lane(2, prefer=-1)
        assert _drive_change_from_yaw(oa, psi0) > -(oa.w / 2) + 0.03
    # 2-A 이후로는 자세로 착지 시점을 정해서(q + R(1 - cos a) ≥ 0) 가장자리 보호 없이도 중앙을 넘지 않는다
    off = _known_lane(2, prefer=-1)
    off.edge_margin = -10.0
    assert _drive_change_from_yaw(off, -0.45) > -(off.w / 2) + 0.03


def test_edge_guard_uses_odometry_when_lane_lost():
    oa = _known_lane(2, prefer=-1)
    worst = _drive_change_from_yaw(oa, -0.2, lane_lost_after=0.15)
    assert worst > -(oa.w / 2) + 0.03


def test_edge_guard_quiet_when_aligned():
    oa = _known_lane(2, prefer=-1)
    _drive_change_from_yaw(oa, 0.0)
    assert not oa.guard_edge                   # 착지 반대 조향만, 가장자리 보호(감속)는 안 걸림


def test_no_center_again_right_after_center_abort():
    # 12-08 bag 143209 67~72 초: center → center_abort 를 2 초 간격으로 3 번 반복
    oa = _three_lane()
    s, _, change = _enter_left_edge(oa)
    s += 0.05
    v, change = oa.step(s, box(1.9, -0.62), False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.3,
                        right_tracked=False, lane_path=STRAIGHT, center=True, now=s)
    assert oa.reason == 'center_abort'
    for s2 in np.arange(s + 0.05, s + oa.center_block_dist - 0.1, 0.05):
        v, change = oa.step(s2, EMPTY, False, True, 1.0, cam_obs=cam(), course_known=True, lat=0.0,
                            right_tracked=False, lane_path=STRAIGHT, center=True, now=s2)
        assert change == 0 and oa.reason != 'center'


def test_stopped_no_path_resets_memory_and_clears_removed_box():
    # 양쪽 실선 = 갈 곳 없음 → 정지. 3 초 서 있으면 기억·경계 초기화, 박스가 치워지면 1.5 초 뒤 기억 삭제 후 출발
    oa = ObjAvoid(lane_width=0.62, check_dist=1.6, corridor_half=0.12, turn_radius=0.72,
                  obstacle_map=ObstacleMap(0.26, box_depth=0.2), prefer=1)
    t = 0.0
    for i in range(10):
        v, change = oa.step(0.0, EMPTY, False, False, 1.0, cam_obs=cam((0.8, 0.0)), course_known=True,
                            lat=0.0, now=t)
        t += 0.1
    assert oa.reason == 'no_path' and v == 0.0
    seen = set()
    for i in range(40):
        v, change = oa.step(0.0, EMPTY, False, False, 1.0, cam_obs=cam((0.8, 0.0)), course_known=True,
                            lat=0.0, now=t)
        seen.add(oa.reason)
        t += 0.1
    assert 'no_path_reset' in seen and v == 0.0     # 진짜 박스는 다시 보여 계속 정지
    for i in range(25):                              # 박스 치움
        v, change = oa.step(0.0, EMPTY, False, False, 1.0, cam_obs=cam(), course_known=True, lat=0.0, now=t)
        t += 0.1
    assert v is not None and v > 0


def test_edge_guard_hands_back_to_lane_after_max_distance():
    # 12-08 bag 143424 51~72 초: 커브에서 차선 대비 각도가 0.05 아래로 안 내려가 반대 조향·저속으로 20 초
    oa = _three_lane()
    oa.state = oa.CHANGING
    oa.change_kind = 'avoid'
    oa.guard = oa.guard_edge = True
    oa.guard_done = False
    oa._change_pose = lambda: (0.0, 0.3, 'test')     # 계속 0.3 rad 틀어진 것으로 나옴
    oa.last_s = 1.0
    assert oa._change_steer() == -1
    oa.last_s = 1.0 + oa.guard_max_dist + 0.05
    assert oa._change_steer() is None and oa.guard_done


def test_reacquire_lane_does_not_creep_into_close_box():
    # 12-08 bag 182950 78.9~82.2 초: 변경 취소(retry) 뒤 차선을 못 잡은 채 박스가 0.3 m 앞 → 재획득 서행으로 박스에 다가감
    oa = _three_lane()
    oa.state = oa.ACTIVE
    oa.retry = True
    v, change = run(oa, 0.0, cam((0.33 + 0.3, 0.0)), left=False, right=False, course_known=True, lat=None)
    assert v == 0.0 and oa.reason != 'reacquire_lane'
