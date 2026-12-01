# course_ws — 코스 구간 추적 (교수님 규칙 1~11번)

트랙은 출발 → 주차까지 한 방향, 순서가 고정이라 **지금 몇 번 구간인지**를 `/course/stage` (Int8) 로 냅니다.
미션 노드는 자기 구간에서만 시작합니다 → 출발선 체커를 횡단보도로 보거나, 5번/10번 횡단보도를 헷갈리거나,
장애물 박스를 콘으로 보는 오작동을 막습니다. 코스 노드가 없으면(`stage = -1`) 미션은 예전처럼 항상 동작합니다.

| stage | 구간 | 넘어가는 이벤트 |
|---|---|---|
| 1 | 출발 | |
| 2 | 서행 (마름모) | `/slow/active` 시작 |
| 3 | 자유 속도 (`v_boost`) | 서행 끝 (3번 시작선) |
| 4 | 서행 (지그재그) | 서행 시작 |
| 5 | 횡단보도 3초 정지 | `/crosswalk/state` APPROACH |
| 6 | 장애물 (박스 5개) | 횡단보도 PASS (또는 `/objavoid/active`) |
| 7 | 갈림길 A/B | `/yolo/LR_sign` |
| 8 | 라바콘 | `/cone/active` 시작 |
| 9 | 서행 (마름모) | 서행 시작 |
| 10 | 신호등 정지·출발 | `/signal/state` APPROACH |
| 11 | 주차 | 신호등 PASS → parking 자동 시작 |
| 12 | 완료 | `/parking/state` PARKED |

- 앞으로만 진행. 이벤트를 놓쳐도 한두 구간 건너뛰기를 허용하고, 구간마다 `max_stage_dist` (m) 를 넘으면 다음 구간으로 (fallback)
- 미션별 구간: 각 `config/*.yaml` 의 `stages`
- 한 구간만 시험: `ros2 launch autorace_bringup autorace.launch.py start_stage:=8` 또는
  `ros2 topic pub --once /course/set_stage std_msgs/Int8 "{data: 8}"`
- 확인: `ros2 topic echo /course/name`

## 빌드

```bash
cd ~/tofutofu/course_ws && source env.sh
colcon build --symlink-install && source env.sh
```
