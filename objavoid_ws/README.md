# objavoid_ws — 장애물 박스 회피 + 갈림길 차선 선택 (교수님 규칙 6·7번)

**6번 장애물**: 박스 5개 (위치 랜덤, 한 차선 폭, LiDAR 높이), 3차선. 충돌 1회 -5점.
코스 5~7번 구간에서 LiDAR 로 앞 차로(차 폭 통로, `check_dist` 안)가 막히면 비어 있고 **점선인 쪽** 옆 차로로
`/lane/change` → lane_node 가 옆 차로를 추적, 조향은 Pure Pursuit 그대로. 갈 곳이 없으면 감속/정지.
(코스 노드가 없을 때는 YOLO `fixed_obstacle` 확인 후에만 시작)

**7번 갈림길**: A/B 표지판이 3차선 **가운데 차선 끝(섬 앞)** 에 서 있어 가운데 차선은 막다른 길.
`/yolo/LR_sign` 을 받으면 `fork_distance` 동안 그 방향 바깥 차선(그쪽 경계가 실선이 될 때까지)으로 차선 변경,
장애물 회피도 그 방향 우선 (`prefer` 대신). A = 왼쪽(아래 차로), B = 오른쪽(위 차로).

`lidar_x`, `lidar_yaw` 는 rviz 에서 `/scan` 을 보고 앞 물체가 +x 로 오게 맞추세요.
시험할 것: 두 차선이 동시에 막힌 배치(연속 두 번 변경), 마지막 박스가 섬 바로 앞에 있는 배치.

## 빌드

```bash
cd ~/tofutofu/objavoid_ws && source env.sh
colcon build --symlink-install && source env.sh
```
