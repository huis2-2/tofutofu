# tofutofu — Autorace 2026 RC카 자율주행

> **처음이면 [docs/GUIDE.md](docs/GUIDE.md) 부터** — 젯슨 준비, 매일 하는 순서(pull → 주행 → 업로드 → 커밋 → 태그), 지금 할 일 순서가 한 장에 있습니다.

Jetson Orin Nano · ROS 2 Jazzy · RC카 (서보 + ESC + 엔코더) · USB 카메라 · RPLIDAR.
목표: 교수님 규칙(구간 1~11, [docs/architecture.md](docs/architecture.md#교수님-규칙-구간--노드))을 감점 없이 + 빠르게. 구조는 [2026-AutoRace](https://github.com/Minjea31/2026-AutoRace)처럼
기능별 워크스페이스로 나누고 mux 가 우선순위로 최종 명령을 고릅니다. 토픽·우선순위 명세: [docs/architecture.md](docs/architecture.md)

| 구분 | 워크스페이스 | 담당 |
|---|---|---|
| 공통 | [sensor_ws](sensor_ws/) | 카메라(저지연), 엔코더(+속도 m/s·거리), LiDAR |
| 공통 | [yolo_ws](yolo_ws/) | YOLO11n-seg TensorRT 하나로 차선 마스크 + 표지판/신호등/콘/장애물 |
| 공통 | [lane_ws](lane_ws/) | 마스크 → 왜곡 보정·BEV → 중앙 경로 → Pure Pursuit (`/mission/lane`), 3번 자유 속도 boost |
| 공통 | [map_ws](map_ws/) | 트랙 지도 + 엔코더 위치 추정 → 차선 제어 보조 (`map:=true` 일 때만) |
| 공통 | [course_ws](course_ws/) | 지금 몇 번 구간인지 (`/course/stage`) → 미션은 자기 구간에서만 |
| 2·4·9 | [slow_ws](slow_ws/) | 서행: 흰 선 넘는 순간 진입 속도의 45% |
| 5 | [crosswalk_ws](crosswalk_ws/) | 횡단보도 정지선 2 cm 앞 정지, 3초 후 출발 |
| 6·7 | [objavoid_ws](objavoid_ws/) | 박스 회피 차선 변경 + 갈림길 A/B 바깥 차선으로 |
| 8 | [cone_ws](cone_ws/) | 차선 무시, S자 콘 사이 (카메라 + LiDAR 퓨전) |
| 9·10 | [signal_ws](signal_ws/) | 신호등 정지선 항상 정지 → 초록 출발 |
| 11 | [parking_ws](parking_ws/) | '주차' 칸(윗줄 가운데) 전면 주차 |
| 공통 | [mux_ws](mux_ws/) | 미션 우선순위 → `/drive/cmd` |
| 공통 | [drive_ws](drive_ws/) | PCA9685 서보/ESC + 엔코더 속도 PID |
| 실행 | [bringup_ws](bringup_ws/) | 전체 launch + rosbag 기록 |

## 빌드·실행 (Jetson)

```bash
sudo apt install ros-jazzy-ackermann-msgs ros-jazzy-rosbag2-storage-mcap python3-smbus2
pip install ultralytics Jetson.GPIO
cd ~/tofutofu && ./build_all.sh
source source_all_ws.bash
ros2 launch autorace_bringup autorace.launch.py     # 주행 + rosbag 기록
# 대회: wait_start:=true 로 미리 띄워 두고, 차를 출발선에 내려놓은 뒤 ./tools/start.sh (5초 안에 출발)
# 지도 보조: map:=true (map_ws/README.md 의 순서대로 엔코더 배율부터 맞추기)
./tools/upload_bag.sh --all                         # 주행 후: 검사 + GitHub 업로드
```

## 처음 할 일 (실측값 → 설정 파일의 `TODO(실측)`)

| 값 | 어디에 | 어떻게 |
|---|---|---|
| 엔코더 거리 환산값 `meters_per_count` | `sensors.yaml` | [1 m 실측](sensor_ws/README.md#엔코더-1-m-실측) |
| ~~최대 조향각~~ 좌 20° / 우 23°, ~~축거~~ 0.26 m | `drive.yaml`, `lane.yaml`, `parking.yaml`, `cone.yaml` | 반영 완료 |
| ~~ESC~~ 정지 1680 / 시작 1765 / 최고 1950 | `drive.yaml`, `drive_record.py` | 반영 완료. `kff` 는 `open_loop: true` 로 시험 |
| ~~카메라 렌즈 캘리브레이션 (어안)~~ | `camera_calib.yaml` K, D | 반영 완료 (11-26) |
| ~~카메라 40° 고정 → 바닥 캘리브레이션~~ | `camera_calib.yaml` H, `lane.yaml` `/**` 블록 `calib_file` | 반영 완료 (12-02). 카메라 각도를 바꾸면 다시: [lane_ws/README.md](lane_ws/README.md) 캘리브레이션 절 |
| ~~LiDAR 통신 속도~~ C1 460800 | `sensors.yaml` | 반영 완료 (12-01) |
| LiDAR 방향 (`lidar_yaw`) | `objavoid.yaml`, `cone.yaml` | rviz 로 `/scan` 확인 (위치는 앞바퀴 축 위로 반영) |
| 차선 폭 (도면 500 mm) | `lane.yaml`, `objavoid.yaml` `lane_width` | 트랙에서 실측 |
| ~~정지선 → 횡단보도 줄무늬~~ 0.07 m (정지선 30 + 간격 40 mm) | `crosswalk.yaml`, `signal.yaml` `stopline_gap` | 반영 완료 |
| 차 앞/뒤 끝 (뒷바퀴 축 기준), 주차 칸 치수 | `parking.yaml` `car_front`, `car_rear`, `slot_*` | 줄자. 시작 로그 `주차 기하` 의 앞 여유 확인 |
| 구간 길이 (fallback) | `course.yaml` `max_stage_dist` | 트랙에서 실측 |
| 트랙 지도 (직선 길이, 코너 반지름, 흰 선 위치), 엔코더 배율 | `map.yaml` | [map_ws/README.md](map_ws/README.md) 맞추는 순서 |

## 만드는 순서
1. drive_node + 엔코더 속도 PID (`missions:=false`, 차를 띄워 놓고 먼저 시험)
2. yolo_node → lane_node → controller_node 로 트랙 주행
3. 최고속 튜닝 (`lane.yaml` 의 `v_max`, `a_lat_max`, lookahead)
4. 미션 (배점 큰 것부터: 장애물·라바콘 15, 서행·횡단보도·갈림길·신호등·주차 10). 구간 하나만: `start_stage:=8`

## 데이터
- `drive_record.py`: 키보드/조이스틱 수동 주행 + 녹화 (이 스크립트가 카메라를 직접 열기 때문에 camera_node 와 동시 실행 X)
- `bag_to_images.py`, `bag_to_video.py`: rosbag → 라벨링 사진 / mp4
- [datasets/](datasets/): 2026-11-23 트랙 데이터
- [docs/training_guide.md](docs/training_guide.md): YOLO 재학습 가이드라인
- [docs/git_workflow.md](docs/git_workflow.md): **GitHub 사용 규칙** (main 하나, 잘 달리면 태그, rosbag 업로드)
- 주행은 기본으로 rosbag 기록 → 주행 후 `./tools/upload_bag.sh --all` (품질 검사 + Release 업로드 + [목록](datasets/bags_index/))
- `record:=true` 로 자율주행하면 `datasets/bags/` 에 이미지 + 명령 + PWM + 엔코더가 쌓임 (모방학습용)
