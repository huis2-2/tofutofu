# map_ws — 트랙 지도 보조 (`map:=true` 일 때만)

트랙 도면으로 만든 지도와 엔코더 거리로 "지금 트랙 몇 m 지점, 앞에 어떤 코너" 를 알고, 카메라 차선 제어를 **보조만** 합니다.
코너 진입부터는 지도 곡률을 조향의 하한으로 쓸 수 있습니다.

```bash
ros2 launch autorace_bringup autorace.launch.py map:=true                    # 미션과 같이
ros2 launch autorace_bringup autorace.launch.py map:=true missions:=false     # 차선 주행 + 지도
```

- `map:=false` (기본): 이 노드가 없고 `/map/hint` 도 없어서 controller 는 예전과 **완전히 같습니다**
- 미션(course_ws)과 무관하게 동작합니다. 위치는 엔코더 거리 + **흰 가로선을 넘을 때 지도 선 위치로 다시 맞추기**

## 지도 (`config/map.yaml`)

트랙 중앙선을 출발선(체커)부터 잰 거리 s 로 펼친 것: 구간 순서(`seg_kind` 직선/오른쪽/왼쪽, `seg_value` 길이 또는 반지름, `seg_angle`)와
흰 가로선 위치(`line_name`, `line_s`). 지금 값은 **도면에서 읽은 대략값**이라 트랙에서 재서 고쳐야 합니다 (TODO 실측).
s 는 앞바퀴 기준, 출발할 때 앞바퀴를 체커 선 위에 두면 `start_s: 0`.

## 보조 기능 (`map.yaml`)

| 스위치 | 하는 일 | 제한 |
|---|---|---|
| `lost_follow` | 차선을 놓치면 지도 곡률대로 조금 더 가며 다시 찾기 (원래는 0.4초 뒤 정지) | `lost_max_dist` 0.8 m, `lost_speed` 0.3 m/s. 넘으면 예전처럼 정지 |
| `corner_slow` | 코너 전 미리 감속: √(`corner_a_lat` × 반지름), 남은 거리만큼 여유 | 속도를 **낮추기만** |
| `corner_steer` | 지도상 코너 진입부터 최소 `atan(축거 × 지도 곡률)`만큼 코너 방향으로 조향 | 유효한 차선 경로와 신선한 엔코더 필요. 기존 조향각 한계 적용 |
| `corner_line` | 코너 아웃-인-아웃: 코너 전 바깥 → 가운데 안쪽 → 나갈 때 바깥 (`/lane/offset`) | 최대 `corner_line_offset` 0.08 m. 켜진 동안 lane 의 커브 바깥 붙기는 자동으로 꺼짐 |
| `camera_check` | 카메라 곡률이 지도와 크게 다르면 (엉뚱한 선) 속도만 낮춤 | 조향은 그대로 |

현재 설정은 `corner_slow`, `corner_steer`를 켭니다. `lost_follow`는 트랙 안전 검증 전까지 끕니다.

지도 신뢰: 마지막으로 흰 선에 맞춘 뒤 `conf_full_dist`(5 m) 까지 1.0, `conf_zero_dist`(9 m) 에서 0. `min_conf`(0.5) 아래거나 엔코더 입력이 `encoder_timeout`(0.3초) 동안 끊기면 보조 기능 전부 끔.

## 트랙에서 맞추는 순서

1. **로그 모드** (보조 기능을 전부 false로 설정): `map:=true` 로 한 바퀴. 주행은 예전과 같고 로그만 나옵니다
   ```
   흰 선 맞춤: 3번 시작 (3.66 m), 추정 오차 +16 cm | 엔코더 2.31 m / 지도 2.15 m → 배율 1.075
   코너 접근: 0.99 m 앞 오른쪽 R0.62 (지도 7.07 m, 신뢰 0.74)
   ```
   - `코너 접근` 이 실제 코너 1 m 앞에서 나오는지 확인
   - `지도에서 못 찾음` 이 나오면 그 근처 `line_s` 가 틀린 것 → 실측해서 고치기
   - 지금 위치는 언제든: `ros2 topic echo /map/status`
2. 끝나면 (Ctrl+C) 로그에 **배율 요약**:
   ```
   엔코더 배율 (엔코더 거리 / 지도 거리):
     2번 시작→3번 시작   2.31 / 2.15 = 1.075
     ...
     평균 1.079 (흩어짐 ±0.002) → map.yaml encoder_scale 에 평균값
   ```
   평균을 `encoder_scale` 에 넣고 한 바퀴 더 → 배율이 1.00 근처, 추정 오차가 ±10 cm 정도면 OK.
   흩어짐이 크면 (구간마다 0.9, 1.2 ...) 엔코더 문제 (펄스 빠짐·미끄러짐) 또는 그 구간 지도 길이가 틀린 것.
   엔코더 자체(`meters_per_count`)는 안 바꿔서 다른 미션에는 영향 없음
3. 배율이 맞으면 `corner_slow`를 켜고 코너 입구 속도를 확인한 뒤, `corner_steer`를 켜서 실제 진입 위치와 조향 타이밍을 비교합니다.

## 토픽

| 토픽 | 내용 |
|---|---|
| `/map/hint` | Float32MultiArray `[유효, 속도 상한, 놓쳤을 때 조향, 놓쳤을 때 속도(0=끔), 놓쳤을 때 최대 거리, s, 신뢰, 지도 곡률, 조향용 지도 곡률(0=끔)]` → controller_node (0.5 초 안의 것만) |
| `/lane/offset` | `corner_line` 켜졌을 때 코너 근처에서만 |
| `/map/status` | 사람이 읽는 한 줄 |

## 빌드

```bash
cd ~/tofutofu && ./build_all.sh map_ws lane_ws bringup_ws
```
