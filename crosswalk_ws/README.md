# crosswalk_ws — 횡단보도 정지 (교수님 규칙 5번)

4번 서행 → 횡단보도 정지선 **5 cm 이내 완전 정지 → 3초 정지 후 출발**. 정지선을 넘어 서면 -5점.

- 시작: 코스 3~5번 구간에서 횡단보도 줄무늬가 `trigger_dist` 안에 보일 때 (다른 흰 선에서는 안 섬)
- 정지 기준: 줄무늬 거리 - `stopline_gap`. 정지선이 그 근처(±6 cm)에 보이면 정지선 거리 → 엔코더 누적 거리로 목표 고정,
  `v = sqrt(2·decel·남은거리)` 로 감속 → 앞바퀴를 정지선 `stop_before`(2 cm) 앞에 정지
- 다가가는 속도: 4번 서행 속도 그대로 (`/mission/slow/command_04`)
- 완전 정지(속도 < 0.02) 확인 시점부터 `hold_sec`(3.3초) 후 출발

상태: WAIT → APPROACH → HOLD → PASS → DONE. `/crosswalk/state` 로 확인.
튜닝: `stopline_gap` = 정지선 앞 가장자리 → 줄무늬 앞 가장자리 (도면 30 + 40 = 0.07 m), 실제 정지 위치를 재서 `stop_before`, ESC 브레이크에 맞게 `decel`.

## 빌드

```bash
cd ~/tofutofu/crosswalk_ws && source env.sh
colcon build --symlink-install && source env.sh
```
