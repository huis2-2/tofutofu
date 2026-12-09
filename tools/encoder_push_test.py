#!/usr/bin/env python3
"""엔코더 손 밀기 시험: 시작 이후 카운트 변화, 거꾸로 간 횟수를 실시간 표시. Ctrl+C 로 요약.

시작하면 PCA9685 로 조향 중앙(center_us + trim_us)·스로틀 중립(neutral_us)을 내보내고 끝날 때도 중립으로 둔다
(값은 drive.yaml). ESC 가 브레이크 PWM 을 붙잡고 있으면 바퀴가 잘 안 굴러 시험이 틀어짐.
drive_node 와 동시에 쓰지 말 것. --no-pwm: PWM 건드리지 않음.

조향 맞추기 (바퀴가 한쪽으로 꺾여 있을 때): 실행 중 입력 후 Enter
  l = 왼쪽으로 5 µs, r = 오른쪽으로 5 µs, 숫자(예: 1680) = 그 값으로. 끝날 때 맞춘 값을 알려줌.
  조향 끝값 찾기: 숫자로 1400 → 1350 → 1300 … (1200~2150 µs 까지 허용). 서보가 '지잉' 하며 버티면 그 전 값이 끝.
  --steer 1680 으로 시작 값을 줄 수도 있음.

  (터미널 1) ros2 run encoder_node encoder_node --ros-args --params-file \
               $(ros2 pkg prefix autorace_bringup)/share/autorace_bringup/config/sensors.yaml
  (터미널 2) python3 tools/encoder_push_test.py
"""
import os
import sys
import threading

import rclpy
import yaml
from rclpy.node import Node
from std_msgs.msg import Float64, Int64

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DRIVE_YAML = os.path.join(ROOT, 'drive_ws', 'src', 'autorace_drive', 'config', 'drive.yaml')


def neutral_output():
    """(출력, 조향 µs, 중립 µs). drive.yaml 값으로 PCA9685 를 열고 중립을 씀."""
    sys.path.insert(0, os.path.join(ROOT, 'drive_ws', 'src', 'autorace_drive'))
    from autorace_drive.hardware import PCA9685Output
    p = yaml.safe_load(open(DRIVE_YAML))['drive_node']['ros__parameters']
    out = PCA9685Output(bus=int(p.get('i2c_bus', 7)), address=int(p.get('pca_address', 0x40)),
                        freq=float(p.get('pwm_freq', 300.0)),
                        steering_ch=int(p.get('steering_channel', 8)),
                        throttle_ch=int(p.get('throttle_channel', 9)), mux_pin=int(p.get('mux_pin', 15)))
    steer = float(p.get('center_us', 1660.0)) + float(p.get('trim_us', 0.0))
    neutral = float(p.get('neutral_us', 1680.0))
    out.write(steer, neutral)
    return out, steer, neutral


class PushTest(Node):
    def __init__(self):
        super().__init__('encoder_push_test')
        self.start = self.last = None
        self.back = self.fwd = 0
        self.create_subscription(Int64, '/encoder/count', self.on_count, 50)
        self.p0 = self.p = None
        self.create_subscription(Int64, '/encoder/pulses', self.on_pulses, 50)
        self.a0 = self.a = self.d0 = self.d = None
        self.create_subscription(Int64, '/encoder/a_edges', self.on_a, 50)
        self.create_subscription(Float64, '/encoder/distance', self.on_dist, 50)
        self.create_timer(0.2, self.show)

    def on_count(self, msg):
        c = msg.data
        if self.start is None:
            self.start = self.last = c
        d = c - self.last
        if d > 0:
            self.fwd += 1
        elif d < 0:
            self.back += 1
        self.last = c

    def on_a(self, msg):
        if self.a0 is None:
            self.a0 = msg.data
        self.a = msg.data

    def on_dist(self, msg):
        if self.d0 is None:
            self.d0 = msg.data
        self.d = msg.data

    def extra(self):
        a = self.a - self.a0 if self.a is not None else 0
        d = self.d - self.d0 if self.d is not None else 0.0
        return a, d

    def on_pulses(self, msg):
        if self.p0 is None:
            self.p0 = msg.data
        self.p = msg.data

    def cancel(self):
        """(전체 에지, 상쇄 비율). 상쇄 = 앞뒤로 서로 지워진 에지 (정상이면 몇 % 이하)."""
        if self.p is None or self.start is None:
            return 0, 0.0
        e = self.p - self.p0
        return e, (e - abs(self.last - self.start)) / e if e else 0.0

    def show(self):
        if self.start is not None:
            n = self.last - self.start
            e, c = self.cancel()
            a, d = self.extra()
            print('\r[결과] 노드 거리 %.3f m | A 에지 %d | 카운트 %+d, 에지 %d, 상쇄 %.0f%%   ' % (
                d, a, n, e, 100 * c), end='', flush=True)


def main():
    out = None
    st = {}
    if '--no-pwm' not in sys.argv:
        out, steer, neutral = neutral_output()
        center = steer
        if '--steer' in sys.argv:
            try:
                steer = float(sys.argv[sys.argv.index('--steer') + 1])
                out.write(steer, neutral)
            except (IndexError, ValueError):
                print('--steer 뒤에 숫자(예: --steer 1675)를 넣어야 함 → drive.yaml 값 사용')
        st['v'] = steer
        print('바퀴 중립: 조향 %.0f µs, 스로틀 %.0f µs (drive.yaml 조향 중앙 %.0f)' % (steer, neutral, center))
        print('조향 맞추기: l=왼쪽 5µs, r=오른쪽 5µs, 숫자=그 값  (입력 후 Enter)')

        def keys():
            for line in sys.stdin:
                c = line.strip().lower()
                try:
                    v = float(c)
                except ValueError:
                    v = st['v'] + (5.0 if c == 'l' else -5.0 if c == 'r' else 0.0)
                st['v'] = max(1200.0, min(2150.0, v))   # 조향 끝값 찾기용으로 drive.yaml 범위(1400~2000)보다 넓게
                out.write(st['v'], neutral)
                print('\n조향 %.0f µs' % st['v'])
        threading.Thread(target=keys, daemon=True).start()
    rclpy.init()
    node = PushTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    print()
    if node.start is not None:
        n = node.last - node.start
        e, c = node.cancel()
        a, d = node.extra()
        print('최종: 노드 거리 %.3f m, A 에지 %d, 카운트 %+d, 에지 %d, 상쇄 %.0f%%' % (d, a, n, e, 100 * c))
        print('최종 카운트 변화 %+d, 거꾸로 %d번. 1 m 밀었다면 1 m 당 %d 카운트 → meters_per_count %.5f' % (
            n, node.back, abs(n), 1.0 / abs(n) if n else float('nan')))
    node.destroy_node()
    if out is not None:
        steer = st['v']
        out.close(steer, neutral)
        if steer != center:
            print('맞춘 조향 중앙 %.0f µs (drive.yaml center_us %.0f → trim_us %+.0f 에 해당)' % (
                steer, center, steer - center))
        print('끝: 조향 중앙·스로틀 중립으로 두고 PWM 해제')


if __name__ == '__main__':
    main()
