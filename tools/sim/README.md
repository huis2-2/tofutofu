# tools/sim — ROS 없이 미션 코드 시뮬레이션

노트북에서도 돌아갑니다 (ROS 불필요). 필요한 것: `pip install numpy pyyaml matplotlib opencv-python-headless`

실제 `*_ws/src/*/node.py`, `core.py` 와 `config/*.yaml` 을 **그대로** import 해서 돌립니다.
ROS 부분(`rclpy`, 메시지)만 `ros_stubs.py` 의 가짜로 바꿔 끼웁니다. 그래서 설정값을 바꾸면 결과가 바로 바뀝니다.

## course_sim.py — 1바퀴 (구간 순서, 서행 시작 위치, 정지 위치)

```bash
python3 tools/sim/course_sim.py
```

- 연결: course + slow + crosswalk + signal + parking + mux 우선순위
- 트랙을 일직선으로 편 가짜 세계: 흰 선·마름모·정지선·줄무늬 위치를 거리로 넣고, 카메라는 앞바퀴 앞 6 cm ~ 1.2 m 만 본다고 가정
- 장애물·갈림길·라바콘은 구간 이벤트만 흉내 (그 미션 자체는 각 테스트 / cone_sim 에서)
- 출력: 구간·제어 미션이 바뀐 지점 표, 서행 시작 위치(흰 선 대비 cm), 정지 위치(정지선 몇 cm 앞), `out/course_sim.png`
- `--stopline-gap 0.05` : 실제 트랙의 정지선→줄무늬 간격이 설정값(0.07)과 다를 때 정지 위치가 얼마나 틀어지나
- `--verbose` : 노드 로그까지

가정: 명령 속도 = 실제 속도 (브레이크·지연 없음). 실제 차는 ESC 반응이 늦어서 정지 위치가 뒤로 밀릴 수 있음 → `decel`, `stop_before` 는 실차로 튜닝.

## cone_sim.py — 라바콘 S자 (2D, 위에서 본 그림)

```bash
python3 tools/sim/cone_sim.py                          # 기본 S자
python3 tools/sim/cone_sim.py --amp 0.5 --period 2.4   # 더 급한 S
python3 tools/sim/cone_sim.py --half 0.22 --spacing 0.35 --cone-radius 0.05   # 실제 배치·콘 크기
```

- 실제 `ConeCourse`(콘 지도, 줄 잇기, 중앙선, Pure Pursuit) + `cone.yaml`
- 차량은 자전거 모델, 카메라는 앞 0.35~1.8 m · ±50° 안의 콘을 `--noise` 만큼 위치 오차로 관측
- 출력: 통과 여부, 차 몸통 ↔ 콘 최소 거리, 통로 중앙에서 벗어난 최대 거리, `out/cone_sim.png`
- 트랙에서 콘 배치(진폭·주기·통로 폭·간격)를 재서 넣어 보고 `speed`, `lookahead` 를 고르세요
- 통로 중앙선의 회전 반경이 차 최소 회전 반경(약 0.71 m)보다 작으면 안쪽을 깎아야 해서 여유가 줄어듭니다

## lane_sim.py — 차선 주행 폐루프 (위에서 본 트랙 한 바퀴)

```bash
python3 tools/sim/lane_sim.py --seeds 5 --plot          # → out/lane_sim.png
python3 tools/sim/lane_sim.py --radius 0.625 --v-max 1.5 --understeer 0.04 --speed-gain 1.2
```

실제 `lane_core`(차선 추적) + `control_core`(조향·속도) + `lane.yaml` 로 둥근 사각형 트랙을 돕니다. 카메라 시야는 `camera_calib.yaml` 의 어안 캘리브레이션을 그대로 씁니다. 그래서 커브에서 안쪽 선이 화면 밖으로 빠지는 것까지 실제와 같습니다.
가짜인 것: 마스크(선 픽셀을 무작위로 빼서 인식 잡음 흉내), 차량(자전거 모델 + 서보 지연 + 언더스티어), 속도 PID(1차 지연). 타이밍은 bag 실측값(차선 계산 약 17번/초, 카메라 → 경로 0.075 s).
- `--radius`, `--width`: 커브 반지름·차선 폭 (도면 R0.625, 트랙에서 실측해서 넣기)
- `--understeer`, `--speed-gain`: 달릴 때 덜 도는 정도, 명령 대비 실제 속도
- `--true-path`: 인식 대신 실제 중앙선을 줌. 이걸로도 실패하면 컨트롤러·차 문제, 이걸로는 되는데 원래대로는 실패하면 인식 문제
- `--controller old.py --yaml old.yaml`: 예전 코드와 비교

판정: 차 몸통 귀퉁이가 선 바깥 끝을 10 cm 넘으면 이탈, 0.5 초 넘게 서 있으면 정지. opencv 필요 (`pip install opencv-python-headless`).

## lane_replay.py — bag 재생 (open-loop)

```bash
pip install mcap mcap-ros2-support
python3 tools/sim/lane_replay.py datasets/bags/run_xxx/run_xxx_0.mcap --from 30 --to 40 --plot   # → out/lane_replay.png
```

기록된 `/lane/path`·`/lane/target`·엔코더를 지금 컨트롤러에 넣어 그 순간 몇 도를 냈을지 봅니다. 차는 기록대로 움직이니 폐루프 확인은 lane_sim 으로 하세요. `--save` 로 자른 조각은 `fixtures/` 에 넣어 회귀 테스트(`test_lane_regression.py`)에 씁니다. 지금 fixtures 는 12-04 bag 이라 경로가 예전 2차식입니다. 점 기반 경로의 효과는 lane_sim 으로 보세요.
