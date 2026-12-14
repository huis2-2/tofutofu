"""트랙 지도 보조 노드 (map:=true 일 때만 실행) → /map/hint, /lane/offset.

입력: /encoder/distance (Float64), /lane/target (Float32MultiArray: T_STOP 흰 선 거리, T_VALID, T_CURV)
출력: /map/hint (Float32MultiArray, core.H_* 인덱스, rate Hz)  — controller_node 가 0.5 초 안의 것만 사용
      /lane/offset (Float32) — corner_line 켜졌을 때 코너 근처에서만
      /map/status (String) — 사람이 읽는 한 줄 (구간 위치, 신뢰, 다음 코너)

map:=false 면 이 노드가 없고 /map/hint 도 없어서 controller 는 예전과 완전히 같다.
기능 스위치가 다 false 여도 위치 추정과 로그(선 맞춤, 엔코더 배율, 코너 접근)는 동작한다 = 로그 모드.
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Float64, String

from .core import (H_CONF, H_KAPPA, H_LOST_DIST, H_LOST_SPEED, H_LOST_STEER, H_S, H_SPEED_CAP,
                   H_VALID, HINT_LEN, NO_CAP, Progress, TrackMap, camera_disagrees, corner_offset,
                   corner_speed_cap, lost_steer)

T_VALID, T_CURV, T_STOP = 0, 3, 4


class MapNode(Node):

    def __init__(self):
        super().__init__('map_node')
        d = self.declare_parameter
        self.track = TrackMap(list(d('seg_kind', ['straight']).value),
                              [float(x) for x in d('seg_value', [10.0]).value],
                              [float(x) for x in d('seg_angle', [0.0]).value])
        self.prog = Progress(
            [float(x) for x in d('line_s', [0.0]).value], list(d('line_name', ['']).value),
            start_s=float(d('start_s', 0.0).value),
            encoder_scale=float(d('encoder_scale', 1.0).value),
            match_window=float(d('match_window', 0.6).value),
            window_growth=float(d('window_growth', 0.1).value),
            conf_full=float(d('conf_full_dist', 2.5).value),
            conf_zero=float(d('conf_zero_dist', 6.0).value))
        self.min_conf = float(d('min_conf', 0.5).value)
        self.f_lost = bool(d('lost_follow', False).value)
        self.f_slow = bool(d('corner_slow', False).value)
        self.f_line = bool(d('corner_line', False).value)
        self.f_check = bool(d('camera_check', False).value)
        self.wheelbase = float(d('wheelbase', 0.26).value)
        self.lost_speed = float(d('lost_speed', 0.3).value)
        self.lost_max_dist = float(d('lost_max_dist', 0.8).value)
        self.lost_lookahead = float(d('lost_lookahead', 0.3).value)
        self.a_lat = float(d('corner_a_lat', 1.0).value)
        self.decel = float(d('corner_decel', 1.5).value)
        self.slow_look = float(d('corner_slow_dist', 1.5).value)
        self.line_off = float(d('corner_line_offset', 0.08).value)
        self.line_entry = float(d('corner_line_entry', 0.8).value)
        self.line_exit = float(d('corner_line_exit', 0.5).value)
        self.check_tol = float(d('camera_check_tol', 1.0).value)
        self.check_ahead = float(d('camera_check_ahead', 0.3).value)
        self.check_window = float(d('camera_check_window', 0.3).value)
        self.check_speed = float(d('camera_check_speed', 0.5).value)
        self.cam_valid = False
        self.cam_kappa = 0.0
        self.announced = set()
        self.hint_pub = self.create_publisher(Float32MultiArray, '/map/hint', 10)
        self.offset_pub = self.create_publisher(Float32, '/lane/offset', 10)
        self.status_pub = self.create_publisher(String, '/map/status', 10)
        # 거리: 엔코더는 1 m/s 넘게 달리면 펄스를 놓쳐 덜 셈 (12-09 bag 190331: 2번 선 → 급커브 LiDAR 6.9 m, 엔코더 5.9 m
        # → 지도가 코너를 1 m 늦게 보고 신뢰도 0.47 로 꺼짐). lidar = /lidar/speed 가 lidar_timeout 안이면 그 속도 × 시간,
        # 아니면 엔코더 증가량. encoder = 예전처럼 엔코더만.
        self.dist_source = str(d('distance_source', 'lidar').value)
        self.lidar_timeout = float(d('lidar_timeout', 0.3).value)
        self.lidar_v, self.lidar_t = 0.0, -1e9
        self.odo, self.last_enc, self.last_enc_t = 0.0, None, None
        self.create_subscription(Float64, '/encoder/distance', self.on_distance, 10)
        self.create_subscription(Float32, '/lidar/speed', self.on_lidar_speed, 10)
        self.create_subscription(Float32MultiArray, '/lane/target', self.on_target, 10)
        self.create_timer(1.0 / float(d('rate', 20.0).value), self.tick)
        feats = [n for n, on in (('lost_follow', self.f_lost), ('corner_slow', self.f_slow),
                                 ('corner_line', self.f_line), ('camera_check', self.f_check)) if on]
        self.get_logger().info(
            f'지도 {self.track.length:.2f} m, 흰 선 {len(self.prog.lines)}개, encoder_scale '
            f'{self.prog.scale:.3f}, 보조 기능: {", ".join(feats) if feats else "없음 (로그 모드)"}')

    def on_lidar_speed(self, msg):
        self.lidar_v, self.lidar_t = max(0.0, float(msg.data)), self.get_clock().now().nanoseconds * 1e-9

    def on_distance(self, msg):
        if self.dist_source != 'lidar':
            self.prog.update_encoder(msg.data)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_enc is not None:
            d_enc = max(0.0, msg.data - self.last_enc)
            dt = min(0.2, max(0.0, now - self.last_enc_t))
            fresh = now - self.lidar_t < self.lidar_timeout
            self.odo += self.lidar_v * dt if fresh else d_enc
        self.last_enc, self.last_enc_t = msg.data, now
        self.prog.update_encoder(self.odo)

    def on_target(self, msg):
        if len(msg.data) <= T_STOP:
            return
        self.cam_valid = msg.data[T_VALID] > 0.5
        self.cam_kappa = msg.data[T_CURV]
        r = self.prog.observe_line(msg.data[T_STOP])
        if r is None:
            return
        if not r['matched']:
            self.get_logger().info(f'흰 선 통과, 지도에서 못 찾음 (예상 {r["s_pred"]:.2f} m, ±{r["window"]:.2f})')
            return
        msg = f'흰 선 맞춤: {r["name"]} ({r["line_s"]:.2f} m), 추정 오차 {100 * r["error"]:+.0f} cm'
        if 'ratio' in r:
            msg += f' | 엔코더 {r["enc_d"]:.2f} m / 지도 {r["map_d"]:.2f} m → 배율 {r["ratio"]:.3f}'
        self.get_logger().info(msg)

    def tick(self):
        if self.prog.enc is None:
            return
        s = self.prog.s()
        conf = self.prog.confidence()
        ok = conf >= self.min_conf
        cap = NO_CAP
        if ok and self.f_slow:
            cap = min(cap, corner_speed_cap(self.track, s, self.a_lat, self.decel, self.slow_look))
        if ok and self.f_check and self.cam_valid and camera_disagrees(
                self.track, s, self.cam_kappa, self.check_ahead, self.check_window, self.check_tol):
            cap = min(cap, self.check_speed)
        h = [0.0] * HINT_LEN
        h[H_VALID] = 1.0 if ok else 0.0
        h[H_SPEED_CAP] = float(cap if math.isfinite(cap) else NO_CAP)
        h[H_LOST_STEER] = lost_steer(self.track, s, self.lost_lookahead, self.wheelbase)
        h[H_LOST_SPEED] = self.lost_speed if (ok and self.f_lost) else 0.0
        h[H_LOST_DIST] = self.lost_max_dist
        h[H_S] = s
        h[H_CONF] = conf
        h[H_KAPPA] = self.track.kappa(s)
        self.hint_pub.publish(Float32MultiArray(data=[float(x) for x in h]))
        if ok and self.f_line:
            off = corner_offset(self.track, s, self.line_off, self.line_entry, self.line_exit)
            if abs(off) > 1e-3:
                self.offset_pub.publish(Float32(data=float(off)))
        self.announce(s, conf)

    def announce(self, s, conf):
        nc = self.track.next_corner(s)
        text = f'지도 {s:.2f} m, 신뢰 {conf:.2f}'
        if nc is not None:
            s0, s1, k = nc
            side = '왼쪽' if k > 0 else '오른쪽'
            text += f', 다음 코너 {max(0.0, s0 - s):.2f} m 앞 {side} R{1 / abs(k):.2f}'
            if 0 <= s0 - s <= 1.0 and s0 not in self.announced:
                self.announced.add(s0)
                self.get_logger().info(f'코너 접근: {s0 - s:.2f} m 앞 {side} R{1 / abs(k):.2f} '
                                       f'(지도 {s:.2f} m, 신뢰 {conf:.2f})')
        self.status_pub.publish(String(data=text))

    def destroy_node(self):
        summ = self.prog.scale_summary()
        if summ is not None:
            lines = ['엔코더 배율 (엔코더 거리 / 지도 거리):']
            lines += [f'  {n:24s} {e:6.2f} / {m:5.2f} = {r:.3f}' for n, e, m, r in self.prog.samples]
            lines.append(f'  평균 {summ[0]:.3f} (흩어짐 ±{summ[1]:.3f}) → map.yaml encoder_scale 에 평균값')
            self.get_logger().info('\n'.join(lines))
        if self.prog.unmatched:
            self.get_logger().info(f'지도에서 못 찾은 흰 선 {self.prog.unmatched}번')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MapNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
