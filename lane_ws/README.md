# lane_ws — 차선 인식 + 차선 추종 제어 + 갈림길 A/B

## lane_node
`/yolo/lane_mask` → (렌즈 왜곡 보정 + BEV 를 **픽셀별 지면좌표 LUT** 로 한 번에) → 지면 좌표 점 →
좌/우 경계 sliding-window 추적 → 선을 따라 잡힌 점 → 중앙 경로 `/lane/path`, 요약 `/lane/target`.

- 경계선 = yellow_line + dashed_line + zigzag_line
- 경로는 칸마다 잡힌 선 점을 이어서 만듭니다(`path_from_points: 1`). 예전에는 경로 전체를 2차식 하나로 맞췄는데, 직선 다음 급커브까지 포물선 하나로 펴다 보니 커브가 실제보다 0.7 m 일찍 시작하는 것처럼 나왔습니다. `0` 으로 두면 예전 방식
- 한쪽 선만 보일 때 하는 튐 검사(`flip_jump_ratio`)의 기준 횡오차는 양쪽 선이 다 보이거나 변화가 작을 때만 바꿉니다. 문턱 아래 점프 두 번으로 반대쪽 선에 넘어가던 문제 때문
- 한쪽만 보이면 그 경계에서 **법선 방향**으로 차선폭/2 (커브에서도 정확)
- 지그재그 쪽은 직선 피팅 → 지그재그를 따라 흔들리지 않고 직진 헤딩 유지 (4번 서행 구간)
- 갈림길(7번): `/yolo/LR_sign` 을 받으면 `fork_hold_distance` 동안 A=왼쪽 경계만 / B=오른쪽 경계만 추종.
  코스 `fork_stages`(5~7) 밖의 A/B 는 무시. 바깥 차선으로 옮기는 것은 objavoid 가 `/lane/change` 로
- `/lane/change` (+1/-1) 를 받으면 추적 차선을 옆으로 옮김 (objavoid: 6번 장애물, 7번 갈림길)
- `/lane/offset` (m, + 왼쪽) 을 받으면 경로를 옆으로 옮김 (parking: 회전 전 왼쪽으로 붙기)
- 정지선/횡단보도/주차선/마름모까지 **앞바퀴 기준 거리**를 계산해 미션 노드에 제공

## controller_node
조향은 Pure Pursuit 입니다. 경로는 카메라가 찍은 순간의 차 기준입니다. 그래서 그 뒤 인식 지연(`/lane/path` 스탬프로 계산, 보통 0.07~0.1 s)과 `actuator_delay` 동안 차가 지금 속도·조향으로 더 간 위치로 경로를 옮겨 놓고 계산합니다(지연 보상). lookahead `Ld = lookahead_base + lookahead_gain * v`.
그다음 시간 상수 필터(`steer_tau`)와 변화율 제한(`steer_rate_max`)을 거칩니다. 둘 다 초 단위라 차선 계산이 초당 몇 번이든(지금 약 17번) 똑같이 동작합니다.
곡률 피드포워드(`ff_gain`, 지금 0.2)는 PP 조향에 `ff_gain × atan(축거 × 곡률)` 을 더합니다. 카메라는 뒷바퀴 0.55 m 앞부터 보기 때문에 본 곡률을 바로 쓰면 커브 안쪽을 깎습니다. 그래서 본 곡률을 엔코더 거리와 함께 적어 두었다가 차가 그 자리에 왔을 때 꺼내 씁니다. `/encoder/distance` 가 안 들어오면 FF 는 꺼집니다.
점 기반 경로 + FF 0.2 로 바꾼 뒤 시뮬 72회에서 이탈이 3 → 0 으로, 커브에서 앞바퀴 최대 오차가 평균 7.8 → 4.7 cm 로 줄었습니다(인식 잡음·속도 +20% 조건 48회: 이탈 1 → 0, 12.2 → 9.1 cm). 실차에서 커브 진입이 늦으면 0.3 까지 올려 보세요.

속도 = `min(v_max, sqrt(a_lat_max / κ_max))` (경로 전체 최대 곡률) × 헤딩 오차 감속. 코스 3번 자유 속도 구간(`boost_stages`)이면 `v_boost` (`/yolo/no_speed_limit` 표지도 동작). 가속만 제한하고 감속은 즉시.

차선을 놓치면 `lost_hold_sec` 동안 직전 조향으로 서행한 뒤 정지합니다. 커브에서 놓쳤을 때(마지막 경로 끝이 20° 넘게 꺾여 있었거나 크게 꺾던 중)는 그쪽으로 끝까지 꺾고 `lost_search_dist` 까지 천천히 다시 찾습니다.

12-05 에 커브 보정 규칙 15개(`curv_ff_*`, `curv_block_*`, `outer_far_*` 등)를 걷어냈습니다. bag 하나를 고치면 다른 bag 이 깨지는 식으로 쌓인 것들입니다. 값을 바꾸기 전에 아래로 먼저 확인하세요.
- 폐루프 시뮬레이션: `python3 tools/sim/lane_sim.py --seeds 5`
- 실제 bag 재생: `python3 tools/sim/lane_replay.py <bag.mcap> --from 30 --to 40 --plot`
- 회귀 테스트: `python3 -m pytest -q tools/sim/test_lane_regression.py`

## 캘리브레이션 (아이폰 16 사용)

카메라가 어안이라 `lane.yaml` 의 높이·각도 근사만으로는 거리가 부정확합니다. 두 단계로 맞춥니다 (camera_node 끄고).

**0. 패턴 만들기** (이미 만들어 둔 것: `tools/phone_patterns/`) → 아이폰으로 AirDrop, 사진 앱에서 열고 화면 탭(UI 숨김), 밝기 최대, 자동 잠금 끔
```bash
cd ~/tofutofu/lane_ws/tools
python3 make_phone_pattern.py        # phone_checker.png (내부 코너 5x14, 한 칸 8.28mm), phone_marker.png (흰 화면)
```

**1. 렌즈 왜곡** — 폰에 `phone_checker.png`, 카메라에서 10~25cm, 가운데·귀퉁이·가장자리·기울여서 25장 이상
```bash
python3 calibrate_camera.py capture --cols 5 --rows 14 --out calib_imgs     # 초록 FOUND 일 때 스페이스
python3 calibrate_camera.py solve calib_imgs --cols 5 --rows 14 --fisheye --preview \
    --out ../src/autorace_lane/config/camera_calib.yaml                      # RMS 0.5px 이하면 좋음
```

**2. 바닥 매핑** — 폰에 `phone_marker.png`(흰 화면)를 띄워 **움직이는 점 마커**로 사용.
차를 직선 구간에 세우고 바닥에 테이프로 9~12점 표시 (앞바퀴 축 중심 기준, 예: x = 10/25/40/60cm × y = -25/0/+25cm)
```bash
python3 calibrate_ground_phone.py --calib ../src/autorace_lane/config/camera_calib.yaml
#  b: 배경(폰 없이) → 폰을 표시점 위에 놓고 c → 터미널에 "x y"(cm) 입력 → 반복 → f: 계산·저장 → v: 확인
```
`f` 후 점별 오차가 나옵니다 (2cm 넘는 점은 `u` 로 빼고 다시). `v` 를 누르면 예상 차선(노랑)과 앞바퀴 기준 거리 눈금이
화면에 겹쳐 보입니다 → 실제 차선과 겹치면 성공. 마지막으로 `lane.yaml` 의 `calib_file` 에 yaml 경로를 넣습니다.
(종이 체커보드를 바닥에 까는 `calibrate_ground.py` 도 그대로 있습니다.)

합성 테스트 (`tools/test_phone_tools.py`): 실측 자세(높이 11.5cm, 57°)의 어안 카메라에서 바닥 매핑 오차 1cm 이내.

카메라는 **40° 로 고정** (표지판·신호등도 보임). 각도를 바꿨으면 바닥 캘리브레이션을 다시 하고 `calib_file` 을 바꾸세요.
카메라 설정(`calib_file`, `cam_x`, `cam_h`, `pitch_deg`, `hfov_deg`)은 `lane.yaml` 맨 위 `/**` 블록 → cone_node 도 같이 씁니다.
BEV 앞쪽 범위(`x_max`, 지금 1.5 m)를 늘릴수록 lookahead 를 길게 잡을 수 있어 고속에 유리하지만 멀수록 오차가 커집니다.

## 빌드

```bash
cd ~/tofutofu/lane_ws && source env.sh
colcon build --symlink-install && source env.sh
```
