# cone_ws — 라바콘 구간 (교수님 규칙 8번)

차선을 **무시**하고 S자로 놓인 두 줄 콘 사이로 주행. LiDAR 높이가 애매해서 **카메라 위주 센서 퓨전**:

1. 카메라: `/yolo/detections` 의 cone 박스 아래쪽 가운데(바닥 접점) → 지면 좌표 (lane_ws `GroundModel`, lane.yaml 의 카메라 설정 공유). LiDAR 에 안 잡혀도 새 콘으로 등록 (`cam_only_cones`)
2. LiDAR: 콘 크기(`max_cone_size`) 군집. 카메라 콘과 `match_dist` 안이면 LiDAR 위치로 보정
3. 콘 지도: 바퀴 거리 + 조향(`/drive/cmd`)으로 자기 위치를 적분해서 콘을 기억 (카메라는 바로 옆을 못 봄)
4. 왼쪽 줄 / 오른쪽 줄 잇기 (가까운 콘부터 `link_max` 안, 꺾임 `max_turn_deg` 이하) → 두 줄 중앙선 (한 줄만 보이면 `half_gap` 안쪽)
5. 중앙선에 Pure Pursuit. 목표점은 경로 위 **정확히 `lookahead` 거리** 지점 (경로 점 사이 보간 → 점이 생기고 사라질 때 목표가 안 튐)
6. 조향 출력: `steer_filter` 저역통과 뒤 한 틱(30 Hz) 변화량을 `max_steer_step`(0.03 rad) 이하로. 콘 노드 조향에만 적용 (차선·장애물 무관)
7. (선택) `lock_sides: true` → 콘마다 왼/오 줄 표를 모아 `side_lock_votes` 번이면 고정. 줄 첫 콘으로 먼저 쓰고 반대 줄은 못 가져감.
   시뮬에서는 효과가 없고 엔코더 오차가 크면 오히려 나빠서 기본 꺼짐. 실차에서 줄이 뒤바뀌는 게 보이면 켜서 비교

시작: **갈림길을 지난 뒤에만**. 갈림길 표지(`/yolo/LR_sign`)를 마지막으로 본 곳에서 `fork_pass_distance`(1.0 m) 더 가야 시작할 수 있다.
그다음 코스 7~8번 구간 + YOLO `cone` 확인 + 앞쪽 통로 안(`start_max_y`)에 콘 `min_cones`(1) 개.
콘이 하나만 보여도 그 콘에서 `half_gap` 안쪽으로 간다. 갈 경로가 없으면 서지 않고 `blind_speed` 로 직진하며 풀고,
앞쪽 콘이 `exit_distance` 동안 없으면 종료 → lane 복귀. (예전엔 경로가 없으면 속도 0 → 거리가 안 늘어 종료도 못 하고 그대로 섰음)
조향: Pure Pursuit 값에 `steer_gain`(0.85)을 곱하고 `max_steer`(0.30 rad)로 자른다. 갈림길 앞에서 아직 시작하면 `fork_pass_distance` 를 늘리기.
한계: 최소 회전 반경 약 0.71 m (좌 20°). S 가 이보다 급하면 통로 안에서 안쪽을 깎으며 돌아야 해서 `speed`, `lookahead` 를 낮춰 시험.
시뮬레이션 시험: `test/test_core.py` (S자 콘 통과, 콘과 12 cm 이상).

## 빌드

```bash
cd ~/tofutofu/cone_ws && source env.sh
colcon build --symlink-install && source env.sh
```
런타임에 `autorace_lane`(lane_ws), `autorace_yolo`(yolo_ws) 를 import → `source source_all_ws.bash` 로 실행.
