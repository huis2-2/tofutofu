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

## objavoid_sim.py — 3차선 장애물 (2D, 박스 5개 무작위)

```bash
python3 tools/sim/objavoid_sim.py                          # 무작위 배치 50 개 요약
python3 tools/sim/objavoid_sim.py --seed 7 --plot          # 한 배치 그림 → out/objavoid_sim.png
python3 tools/sim/objavoid_sim.py --gap-min 0.8 --gap-max 2.0   # 박스 앞뒤 간격을 더 빡빡하게
python3 tools/sim/objavoid_sim.py --cam-range 2.0 --no-center   # 카메라 거리 / 가운데 차로 기본 끄고 비교
```

- 실제 `ObjAvoid` + `objavoid.yaml`. 차선 노드는 흉내만: 목표 차로 중앙을 Pure Pursuit, `/lane/change` 로 목표 차로 이동
- 경계: 1차선 왼쪽 노란 실선, 차로 사이 점선, 3차선 오른쪽 흰 실선은 경계 클래스가 아니라 못 잡음.
  `--right-lost 1`(기본): 1차선에서 오른쪽 점선도 못 잡음 (12-07 bag 141204·142915 그대로)
- 카메라는 `cam_max_range` 안 박스 앞면만, LiDAR 는 3 m 안 박스 둘레 점 (가림 없음 → 실제보다 잘 봄)
- 출력: 성공(충돌·도로 이탈 없이 끝까지), 충돌, 이탈, 못 감(40 초 안에 못 지나감), 끝에 가운데 차로인지, 평균 정지 시간
