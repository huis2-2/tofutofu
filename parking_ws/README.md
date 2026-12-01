# parking_ws — T자 주차 (교수님 규칙 11번, 윗줄 가운데 '주차' 칸)

목표 칸의 왼쪽·오른쪽 칸과 바로 아래 칸에 투명 박스(`parking_obstacle`) → 3면이 막힌 칸에 전면 진입. 선 하나 겹칠 때마다 -3점.

신호등 통과(코스 11번) → 자동 시작(ARMED): lane 따라 `approach_speed` + **차로 왼쪽으로 `pre_shift` 붙기** (`/lane/offset`) →
오른쪽 주차선 첫 가장자리 위치를 엔코더 거리로 고정 → 뒷바퀴가 `칸 중심 - turn_radius + turn_offset` 에 오면
오른쪽 최대 조향으로 90도 원호 → `enter_distance` 직진 (음수면 자동 계산) → 정지 유지.

왜 왼쪽으로 붙나: 최대 조향 반경 0.613 m 로 90도 돌면 차가 그만큼 칸 안쪽으로 들어간다. 차로 중앙에서 바로 돌면
앞 끝이 약 0.94 m 깊이 → 칸 끝(0.85 m) 넘어 **아래 칸 박스에 닿음**. 0.12 m 붙으면 0.82 m (여유 약 3 cm).
시작할 때 로그 `주차 기하: ... 앞 여유 / 뒤 여유` 를 꼭 확인. 여유가 없으면 후면 주차(후진)를 검토해야 합니다
(지금 drive/mux 는 후진을 막아 둠).

실측 필요: **`car_front`, `car_rear`** (뒷바퀴 축 → 앞/뒤 끝), `turn_radius` (최대 조향으로 원 그려 지름/2),
`slot_width`, `lane_to_slot`, `slot_depth`. 시험하면서 `turn_offset`, `turn_scale` 조정.

## 빌드

```bash
cd ~/tofutofu/parking_ws && source env.sh
colcon build --symlink-install && source env.sh
```
