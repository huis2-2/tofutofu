# cone_ws — 라바콘 구간 (교수님 규칙 8번)

차선을 **무시**하고 S자로 놓인 두 줄 콘 사이로 주행. LiDAR 높이가 애매해서 **카메라 위주 센서 퓨전**:

1. 카메라: `/yolo/detections` 의 cone 박스 아래쪽 가운데(바닥 접점) → 지면 좌표 (lane_ws `GroundModel`, lane.yaml 의 카메라 설정 공유)
2. LiDAR: 콘 크기(`max_cone_size`) 군집. 카메라 콘과 `match_dist` 안이면 LiDAR 위치로 보정
3. 콘 지도: 바퀴 거리 + 조향(`/drive/cmd`)으로 자기 위치를 적분해서 콘을 기억 (카메라는 바로 옆을 못 봄)
4. 왼쪽 줄 / 오른쪽 줄 잇기 (가까운 콘부터 `link_max` 안, 꺾임 `max_turn_deg` 이하) → 두 줄 중앙선 (한 줄만 보이면 `half_gap` 안쪽)
5. 중앙선에 Pure Pursuit

시작: 코스 7~8번 구간 + YOLO `cone` 확인 + 앞에 콘 `min_cones` 개. 앞쪽 콘이 `exit_distance` 동안 없으면 종료 → lane 복귀.
한계: 최소 회전 반경 약 0.71 m (좌 20°). S 가 이보다 급하면 통로 안에서 안쪽을 깎으며 돌아야 해서 `speed`, `lookahead` 를 낮춰 시험.
시뮬레이션 시험: `test/test_core.py` (S자 콘 통과, 콘과 12 cm 이상).

## 빌드

```bash
cd ~/tofutofu/cone_ws && source env.sh
colcon build --symlink-install && source env.sh
```
런타임에 `autorace_lane`(lane_ws), `autorace_yolo`(yolo_ws) 를 import → `source source_all_ws.bash` 로 실행.
