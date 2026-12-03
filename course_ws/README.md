# course_ws — 코스 구간 추적 (교수님 규칙 1~11번)

트랙은 출발 → 주차까지 한 방향, 순서가 고정이라 **지금 몇 번 구간인지**를 `/course/stage` (Int8) 로 냅니다.
미션 노드는 자기 구간에서만 시작합니다 → 출발선 체커를 횡단보도로 보거나, 5번/10번 횡단보도를 헷갈리거나,
장애물 박스를 콘으로 보는 오작동을 막습니다. 코스 노드가 없으면(`stage = -1`) 미션은 예전처럼 항상 동작합니다.

| stage | 구간 | 넘어가는 이벤트 |
|---|---|---|
| 1 | 출발 | |
| 2 | 서행 (마름모) | `/slow/active` 시작 |
| 3 | 자유 속도 (`v_boost`) | 첫 서행 종료 (다음 흰 선 통과) 또는 `no_speed_limit` |
| 4 | 서행 (지그재그) | 서행 시작 |
| 5 | 횡단보도 3초 정지 | `/crosswalk/state` APPROACH |
| 6 | 장애물 (박스 5개) | 횡단보도 PASS/DONE |
| 7 | 갈림길 A/B | `/yolo/LR_sign` |
| 8 | 라바콘 | `/cone/active` 시작 |
| 9 | 서행 (마름모) | 서행 시작 |
| 10 | 신호등 정지·출발 | `/signal/state` APPROACH |
| 11 | 주차 | 신호등 PASS → parking 자동 시작 |
| 12 | 완료 | `/parking/state` PARKED |

## 인식 결과를 코스 위치로 거르기 (오검출 방지)

미션 위치가 고정이라, 각 표지판·노면 표시는 **그 구간에서만, 정해진 횟수만** 받습니다.

| 인식 | 받는 구간 | 횟수 | 설정 |
|---|---|---|---|
| 마름모 / 노면 `slow` / 지그재그 (서행 준비) | 1~4, 7~10 | 서행 구간마다 (2·4·9번) | `slow.yaml` `stages` |
| 횡단보도 줄무늬 (3초 정지) | 1~5 | 1번 | `crosswalk.yaml` `stages`, `max_count` |
| 신호등 / 신호등 앞 정지선 | 8~10 | 1번 | `signal.yaml` `stages`, `line_trigger_stages`, `max_count` |
| `Go_A` / `Go_B` | 5~7 | 그 구간 동안 | `lane.yaml` `fork_stages`, `objavoid.yaml` `fork_stages` |
| 장애물 박스 (LiDAR) | 5~7 | 그 구간 동안 | `objavoid.yaml` `stages` |
| 라바콘 | 7~8 | 그 구간 동안 | `cone.yaml` `stages` |
| P 표지 (주차 보조) | 10~11 | 1번 (11번이 되면 자동 시작) | `parking.yaml` `sign_stages`, `arm_stages` |
| `no_speed_limit` (가속) | 2~3 | 1번. 코스 정보 없으면(`missions:=false`) 무시 | `lane.yaml` `sign_boost_*` |

- 같은 표지를 여러 프레임 보는 건 한 번으로 칩니다
- 구간 밖에서 보이면 로그에 `무시` 로 남습니다 (예: `no_speed_limit 표지 무시 (구간 1, 사용 0회)`)

## 구간 넘김

- 구간은 라벨을 확인한 미션의 시작·완료 이벤트로 전환합니다. 엔코더 누적거리로 자동 전환하지 않습니다.
- 앞선 서행 표시를 놓쳤어도 `cross_walk`가 확인되면 1~4번에서 횡단보도 미션을 시작합니다.
- 첫 서행은 다음 흰 선 통과 또는 `no_speed_limit` 확인으로 해제합니다. 이후 서행은 횡단보도·신호등 정지 대기가 끝날 때 해제합니다.
- `fixed_obstacle`은 박스 회피, `cone`은 콘 경로 추종, `parking_obstacle`은 주차 물체로 각각 사용합니다.
- 거리 계산은 인식한 선의 통과 위치, 정지선 감속, 장애물 지도와 회피 원호, 주차 동작에 사용합니다.
- 미션별 구간: 각 `config/*.yaml` 의 `stages`
- 한 구간만 시험: `ros2 launch autorace_bringup autorace.launch.py start_stage:=8` 또는
  `ros2 topic pub --once /course/set_stage std_msgs/Int8 "{data: 8}"`
- 확인: `ros2 topic echo /course/name`

## 빌드

```bash
cd ~/tofutofu/course_ws && source env.sh
colcon build --symlink-install && source env.sh
```
