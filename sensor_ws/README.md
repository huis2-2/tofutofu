# sensor_ws — 센서 (카메라·엔코더·LiDAR)

| 패키지 | 노드 | 출력 |
|---|---|---|
| camera_node | camera_node | `/camera/image_raw` (MJPG 640x480, 캡처 스레드로 최신 프레임만, BEST_EFFORT depth 1, imshow 없음), 옵션 `/camera/image_raw/compressed` |
| encoder_node (C++) | encoder_node | `/encoder/count`, `/encoder/pulses`, `/encoder/direction`, **`/encoder/speed` (m/s)**, **`/encoder/distance` (m)** |
| sllidar_ros2 | sllidar_node | `/scan` |

기본 설정(`use_count: true`)에서 거리 변화량은 `/encoder/count` 변화량에 `meters_per_count`를 곱해 계산합니다. 속도는 이 거리 변화량을 경과 시간으로 나눠 필터링하고, 방향은 카운트 변화의 부호로 판단합니다.

## 엔코더 1 m 실측

1. 엔코더 노드를 띄우고 `ros2 topic echo /encoder/count`로 정지 상태의 시작 카운트를 확인합니다.
2. 차를 손으로 직선으로 정확히 1 m 전진시킨 뒤 정지 상태의 끝 카운트를 확인합니다. 노드는 측정 중 계속 실행합니다. 전진할 때 카운트가 줄면 `reverse`를 반대로 설정하고 노드를 재시작한 뒤 다시 측정합니다.
3. `bringup_ws/src/autorace_bringup/config/sensors.yaml`의 `meters_per_count`를 `1.0 / abs(끝 카운트 - 시작 카운트)`의 계산 결과로 바꿉니다.
4. 새 설정으로 노드를 재시작한 뒤, 같은 1 m 구간에서 `ros2 topic echo /encoder/distance`의 시작값과 끝값 차이가 약 +1.0 m인지 확인합니다.

## 빌드

```bash
cd ~/tofutofu/sensor_ws && source env.sh
colcon build --symlink-install && source env.sh
```
