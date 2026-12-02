# drive_ws — RC카 구동 (PCA9685 서보/ESC + 엔코더 속도 PID)

`/drive/cmd` (m/s, rad) → 조향: 좌/우 따로 선형 매핑 (`max_left_rad` ↔ `left_us`) / 속도: 피드포워드(`deadband_us + kff·v`) + PID (`/encoder/speed`).
배터리 전압이 떨어져도 PID 가 속도를 유지합니다. 정지 명령인데 아직 달리고 있으면 `brake_us` 로 브레이크.
하드웨어 값은 `drive_record.py` 에서 확인된 것: I2C 7번, 0x40, 300 Hz, CH8 조향, CH9 ESC, MUX SEL BOARD 15번.
`drive_record.py` 와 같은 `/drive/steering_us`, `/drive/throttle_us`, `/drive/steering` 을 발행해서 자율주행 rosbag 도 모방학습 데이터로 쓸 수 있습니다.

튜닝 순서: `open_loop: true` 로 `deadband_us`(바퀴가 막 도는 값), `kff`(0.5/1.0 m/s 에 필요한 µs) 를 맞춘 뒤 PID 켜기.

급발진 방지: 출력 µs 증가율 `throttle_slew`(300 µs/s), 목표 속도 증가율 `accel`(1.5 m/s²),
가속 중·출발 직후·상한에 걸린 동안은 적분 안 함(`i_band`). 그래도 튀면 거의 항상 **`kff` 가 실제보다 큰 것** →
아래처럼 재기. 처음 시험은 `max_forward_us: 1850` 으로 상한도 낮추기.

### kff 재기 (바닥에서, 앞에 직선 4 m 이상)

```bash
ros2 run encoder_node encoder_node --ros-args --params-file bringup_ws/src/autorace_bringup/config/sensors.yaml
ros2 run autorace_drive drive_node --ros-args --params-file drive_ws/src/autorace_drive/config/drive.yaml -p open_loop:=true
ros2 topic echo /encoder/speed
ros2 topic pub -r 20 /drive/cmd ackermann_msgs/msg/AckermannDriveStamped "{drive: {speed: 1.0, steering_angle: 0.0}}"   # Ctrl+C 로 정지
```

open_loop 에서 나가는 µs = 1765 + kff × speed (지금 kff 120 → speed 0.5 / 1.0 / 1.5 = 1825 / 1885 / 1945 µs).
측정 속도가 일정해지면 **kff = (µs − 1765) ÷ 측정 속도**. 세 번 재서 평균 (또는 1.0 값) → `kff` 에 넣고 `open_loop: false`.
안전: 명령 0.3초 끊기면 중립, 종료 시 중립 + 조향 중앙. `max_forward_us` 상한.

## 빌드

```bash
cd ~/tofutofu/drive_ws && source env.sh
colcon build --symlink-install && source env.sh
```
