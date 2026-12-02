# YOLO-seg 학습 가이드라인

순서: **① 카메라 고정·캘리브레이션 → ② 지금 모델로 실차 인식 확인(+rosbag) → ③ 데이터 확충 → ④ 재학습 → ⑤ 비교·배포**

## 지금 모델 (2026-12-01, `tofu_v3` version 7) — `yolo_ws/model/best.pt`

| 항목 | 값 |
|---|---|
| 모델 | yolo11n-seg, imgsz 640, 100 epoch (patience 40), mosaic 0.5, close_mosaic 20 |
| 데이터 | train 3510 / valid 147 / test 145 (Roboflow 증강 3x, Flip 없음) |
| 성능 (그래프 기준 최고값, 약) | box mAP50 0.92 / mask mAP50 0.90, mask mAP50-95 0.67 |
| 좌우 뒤집기 | **`fliplr: 0.0`** → 혼동표에서 Go_A / Go_B 각각 1.00, 서로 혼동 없음 |
| 약점 1 | 오탐(배경)의 67% 가 `yellow_line` → 라벨 누락일 가능성. 실차에서 `/lane/debug` 로 확인 |
| 약점 2 | `parking_line` 12%, `Parking` 8% 놓침 / `zigzag_line` 5% 를 `yellow_line` 으로 봄 |
| 약점 3 | val loss 가 25~45 epoch 부터 상승 → 과적합. 다음엔 epoch 60 정도면 충분, 데이터 확충 필요 |
| 데이터 주의 | version 7 에 박스 라벨이 섞인 이미지 10장(`000304`, `000309`, `frame_00044` 등) → 학습 전 박스를 사각형 폴리곤으로 바꿔야 함. Roboflow 에서 폴리곤으로 다시 그리기 |

이전 모델 (2026-11-26, version 4): mask mAP50 0.91 / mAP50-95 0.63, `fliplr: 0.5` 로 학습되어 교체함.

## ① 카메라 고정 + 캘리브레이션 — ✅ 완료 (40°, 바닥 캘리브레이션 12-02)

**카메라 각도·위치를 먼저 최종 확정.** 이후 바꾸면 캘리브레이션과 데이터 수집을 다시 해야 한다.
아이폰 캘리브레이션: [lane_ws/README.md](../lane_ws/README.md) 의 캘리브레이션 절. 패턴 이미지는 `lane_ws/tools/phone_patterns/`.

## ② 지금 모델로 인식 확인

```bash
cp best.pt ~/tofutofu/yolo_ws/model/best.pt && ~/tofutofu/yolo_ws/train/export_engine.sh
ros2 launch autorace_bringup autorace.launch.py drive:=false debug:=true record:=true
rqt_image_view /yolo/debug/compressed      # 다른 터미널
rqt_image_view /lane/debug
```
차는 RC 조종기나 손으로 한 바퀴. 안 되는 장면은 시간을 메모 (③에서 데이터로 사용).

| 항목 | 기준 |
|---|---|
| 노란선 / 점선 | BEV 에서 끊기지 않고 선 모양, 커브에서도 |
| 지그재그 | `zigzag_line` 이 노란선과 구분 |
| 횡단보도 / 정지선 | 가까이 다가가도 계속 잡힘 |
| Go_A / Go_B | `ros2 topic echo /yolo/LR_sign` → A = +1, B = -1 (뒤집기 학습 때문에 제일 의심) |
| 신호등 | 빨강·노랑·초록 각각, 방해 모니터를 신호등으로 착각하지 않음 |
| 표지판 | 노면 서행 글씨(`slow`)·마름모·콘·장애물 박스·갈림길 A/B 를 미션 전에 충분히 먼 거리에서 |
| 속도 | 노드 로그 `YOLO 평균 ms` ≤ 33 ms (30 fps) |

## 클래스 사전: 무엇을 라벨링하고 어느 코드가 쓰나 (v7, 19개)

YOLO 출력은 두 갈래입니다.
- **노면 표시 7개** → 마스크 `/yolo/lane_mask` → `lane_node` 가 바닥 좌표로 바꿔서 경로·거리 계산
- **물체 12개** → 박스 `/yolo/detections` + `/yolo/*` 토픽 → 각 미션 노드

클래스 이름 → 코드 이름 변환(`Dashed_line` → `dashed_line`, `Go_A` → `go_a`, `Parking` → `parking`)과
마스크 값·박스 번호는 [classes.py](../yolo_ws/src/autorace_yolo/autorace_yolo/classes.py) 에 있습니다.

### 노면 표시 (마스크 → `lane_ws/.../lane_core.py`)

| 클래스 | 무엇 | 어디에 쓰이나 | 라벨링 주의 |
|---|---|---|---|
| `yellow_line` | 노란 실선 (트랙 가장자리) | **lane_node**: 좌우 경계 → 중앙 경로 → 조향 | 화면 끝에 잘린 것까지 전부, 테두리를 따라 얇게 |
| `Dashed_line` | 3차선 구간의 흰 점선 | **lane_node**: 경계 + 점선 비율 → **objavoid**: 점선 쪽으로만 차선 변경 (6번 장애물, 7번 갈림길) | 조각마다 따로 |
| `zigzag_line` | 4번 구간 지그재그 선 | **lane_node**: 이 경계는 직선으로 맞춰 직진 유지 + `/lane/zigzag` → **slow**: 서행 준비 신호 | 노란 실선과 확실히 구분 |
| `horizontal_line` | 가로 흰 선 (구간 시작선, 정지선) | **slow**: 이 선을 넘는 순간 서행 시작 (2·4·9번), 2번은 다음 선(3번 시작선)에서 끝 / **crosswalk·signal**: 정지선 위치 보정 (±6 cm) | 구간 시작선·정지선 모두 이 클래스 |
| `cross_walk` | 횡단보도 줄무늬 | **crosswalk** (5번)·**signal** (10번): 줄무늬가 1 m 안에 보이면 시작, 정지 기준 = 줄무늬 앞 가장자리 − `stopline_gap`(7 cm) | **줄무늬 덩어리만**. 정지선은 넣지 않기 (정지선 = `horizontal_line`) |
| `parking_line` | 주차 칸 선 | **parking**: 오른쪽에 처음 보이는 주차선 → 칸 위치 계산 | 칸 선 전부 |
| `diamond` | 노면 마름모 (2·4·9번) | **slow**: 서행 준비 + 흰 선을 못 봤을 때 마름모 − 10 cm 에서 서행 시작 | |

### 표지판·물체 (박스 → 미션 노드)

| 클래스 | 무엇 | 토픽 | 어디에 쓰이나 |
|---|---|---|---|
| `slow` | 노면 "서행/천천히" 글씨 | `/yolo/slow_sign` | **slow**: 서행 준비 신호 (마름모와 같은 역할) |
| `slow_down` | 방지턱/서행 표지판 | `/yolo/detections` 만 | **안 씀** (노면 글씨·마름모가 더 정확) |
| `Go_A` / `Go_B` | 갈림길 표지판 | `/yolo/LR_sign` (+1 / −1) | **objavoid**: 그 방향 바깥 차선으로 변경 / **lane_node**: 그쪽 경계만 추종 / **course**: 7번 구간으로 |
| `red_light` / `yellow_light` / `green_light` | 신호등 | `/yolo/signal` (0 / 1 / 2) | **signal**: 초록 연속 2번 확인 후 출발, 빨강이 초록보다 우선 |
| `fixed_obstacle` | 장애물 박스 (6번) | `/yolo/fixed_obstacle` | **objavoid**: 코스 노드 없이 단독 시험할 때만 시작 조건. 대회 주행은 LiDAR 로 회피 |
| `cone` | 라바콘 | `/yolo/cone` + 박스 좌표 | **cone**: 시작 조건 + **박스 아래쪽 가운데 = 바닥 위치**로 콘 위치 계산 (가장 중요) |
| `Parking` | P 표지판 | `/yolo/parking_sign` | **parking**: 보조 시작 신호 (기본은 신호등 통과 후 자동 시작) |
| `parking_obstacle` | 주차 칸 옆·아래 투명 박스 | `/yolo/detections` 만 | 지금은 **안 씀** (주차는 거리 계산으로만 진입) |
| `no_speed_limit` | 속도 제한 해제 표지 | `/yolo/no_speed_limit` | controller 가속. 교수님 트랙에는 없음 (3번은 코스 구간으로 처리) |

박스 클래스는 `sign_conf`(0.5) 이상, 연속 `confirm_frames`(2) 프레임 보여야 Bool 토픽이 true ([yolo.yaml](../yolo_ws/src/autorace_yolo/config/yolo.yaml)).

### 코드 때문에 꼭 지킬 것

1. **`cone` 박스는 바닥에 딱 맞게**: 박스 아래 끝 = 콘이 바닥에 닿는 점. 아래로 몇 픽셀만 넘쳐도 콘 위치가 수 cm 틀어짐
2. **`cross_walk` 와 `horizontal_line` 섞지 않기**: 정지 위치가 "줄무늬 앞 가장자리 − 7 cm" 라서 정지선이 줄무늬 라벨에 섞이면 정지 위치가 어긋남
3. **좌우 뒤집기 증강 계속 끄기** (`Go_A`/`Go_B` 와 좌우 의미가 있는 클래스)
4. **신호등 옆 방해 모니터 화면은 라벨링하지 않기**
5. **새 클래스는 `SIGN_NAMES` 맨 뒤에만 추가**: 순서가 바뀌면 cone_node 가 콘 번호(7)를 못 찾음.
   모델을 바꾸면 `yolo_ws/model/best.names` (yolo_seg.py / drive_collect.py 용) 도 같은 순서로 갱신

빠진 것: 출발선 체커 무늬는 클래스가 없음 (코스 노드가 출발 구간에서 횡단보도 미션을 막고 있어서 지금은 문제없음).

## ③ 데이터 확충

```bash
python3 bag_to_images.py datasets/bags/run_XXXX --fps 3     # 초당 2~3장이면 충분 (옆 프레임은 거의 같음)
```

| 클래스 | 지금 | 목표 | 메모 |
|---|---|---|---|
| `Go_A` / `Go_B` | 54 / 39 | 각 100+ | 먼 거리, 가까운 거리, 비스듬한 각도 |
| `red/yellow/green_light` | 55 / 28 / 30 | 각 100+ | 방해 모니터가 같이 보이는 장면 많이 |
| `fixed_obstacle` | 91 | 150+ | **장애물 박스**(한 차선 폭) 5개, 위치 바꿔 가며. LIMO 사진만 있으면 박스로 다시 |
| `cone` | | 150+ | 대회 콘은 색·모양이 다를 수 있음 → 여러 색, S자 배치, 가까이·멀리. **박스 아래쪽이 바닥 접점**이 되게 딱 맞게 (cone_node 가 박스 아래 가운데를 바닥 위치로 씀) |
| `parking_obstacle` | | 100+ | 주차 칸 옆·아래 투명 박스 (반사·투명이라 어려움, 조명 여러 개) |
| `slow` | | 100+ | 노면 '서행/천천히' 글씨 (2·4·9번). `slow_down` 표지판은 따로 둬도 됨 (사용 안 함) |
| `no_speed_limit` | 9 | — | 교수님 트랙에는 없음 (3번 자유 속도는 코스 구간으로 처리) |
| 차선류 | 충분 | — | 커브·3차선·갈림길·주차 구역 위주 추가 |

라벨링 규칙 (개수보다 일관성):
- 보이는 차선은 화면 끝에 잘린 것까지 **전부**
- 선은 **테두리를 따라 얇게** (주변 바닥까지 뭉툭하게 칠하지 않기)
- 점선은 **조각마다 따로**, 처음부터 끝까지 같은 방식
- 방해 모니터 속 빨강·초록 그래픽은 **라벨링하지 않음** (신호등 아님을 배우는 데이터)
- 클래스 정리: `A`, `B`, `slow_sign`, `tofu-v3` 삭제. `slow`(노면 글씨)와 `slow_down`(표지판)은 **따로** (서행은 노면 글씨·마름모로 판단)
- 새 클래스 이름은 `yolo_ws/.../classes.py` 의 `SIGN_NAMES` **맨 뒤에** 추가 (번호가 바뀌면 cone_node 가 콘을 못 찾음)
- valid/test 는 학습과 **다른 주행(세션)** 에서 고르기 (옆 프레임이 섞이면 점수가 부풀려짐)

## ④ 재학습

Roboflow version:
- 전처리: auto-orient 만. **resize 넣지 않기** (640x640 늘리기 = 실제 640x480 과 비율이 달라짐)
- 증강: **좌우 뒤집기 없이** (밝기·노출·shear 정도)

Colab: `python train_colab.py --version <N>` ([yolo_ws/train/train_colab.py](../yolo_ws/train/train_colab.py))

| 설정 | 값 | 이유 |
|---|---|---|
| `fliplr` | **0** | A/B·좌우 의미 보존 |
| `imgsz` | 640 | |
| `epochs` / `patience` | 150 / 40 | |
| `mosaic` / `close_mosaic` | 0.5 / 20 | 마지막 20 epoch 은 실제 사진처럼 |
| 모델 | yolo11n-seg | ② 에서 ms 여유 있으면 `--model yolo11s-seg.pt` 도 시험 |

## ⑤ 비교·배포

- 같은 test 세트로 옛 best.pt 와 새 모델 비교. 전체 mAP 보다 **Go_A/Go_B 혼동표**, **신호등 클래스별 점수**
- Jetson 에서 엔진 변환 → ② 확인 항목 다시
