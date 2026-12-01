# signal_ws — 신호등 정지·출발 (교수님 규칙 9·10번)

9번 흰 선부터 서행 → 신호등 앞 정지선 **5 cm 이내에 항상 완전 정지** (9번 점수) → 초록이 되면 5초 안에 출발
(늦으면 1초당 -2점). 이미 초록이어도 `min_stop_sec`(0.5초) 서고 출발합니다 (`always_stop`).

- 시작: 코스 8~10번 구간에서 신호등 횡단보도 정지선(줄무늬 - `stopline_gap`)이 `trigger_dist` 안에 올 때.
  빨간불을 먼저 봐도 여기까지는 9번 서행만 (선 진입 감속이 보이게). 코스 노드가 없으면 빨강/노랑을 보면 시작
- 정지: crosswalk 와 같은 엔코더 감속 프로파일, `stop_before` 2 cm
- 출발: 초록 `green_confirm` 회 연속 확인 (방해 모니터 오검출 대비). 빨강이 초록보다 우선
- 출발하면 코스가 11번 → parking 자동 시작

## 빌드

```bash
cd ~/tofutofu/signal_ws && source env.sh
colcon build --symlink-install && source env.sh
```
