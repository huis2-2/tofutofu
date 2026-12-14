"""차선 노드: /yolo/lane_mask → (왜곡 보정 + BEV LUT) → 좌/우 경계 → 중앙 경로.

입력
  /yolo/lane_mask    sensor_msgs/Image mono8 (값 = 클래스, yolo_ws 참고)
  /yolo/LR_sign      std_msgs/Int8   +1 A(왼쪽) / -1 B(오른쪽) → fork_hold_distance 동안 bias (use_fork_side: false 일 때)
  /fork/side         std_msgs/Int8   objavoid 가 확정한 A/B (use_fork_side: true 일 때 이것만 bias 로 씀)
  /lane/change       std_msgs/Int8   +1 왼쪽 / -1 오른쪽 차선 변경 (±2 = 두 차로), 0 현재 차로 재획득 (objavoid)
  /lane/offset       std_msgs/Float32 경로를 옆으로 옮김 (m, + 왼쪽, offset_timeout 동안 유효. parking)
  /course/stage      std_msgs/Int8   갈림길 표지는 fork_stages 에서만 사용
  /encoder/distance  std_msgs/Float64 (갈림길 bias 유지 거리 계산)
출력
  /lane/path         nav_msgs/Path    중앙 경로 (base_link, 뒷바퀴 원점)
  /lane/target       std_msgs/Float32MultiArray  (lane_core.T_* 인덱스, README 표 참고)
  /lane/zigzag       std_msgs/UInt8   0 없음 / 1 한쪽 / 2 양쪽
  /camera/pitch_trim std_msgs/Float32 카메라 각도 보정 (°, transient local. auto_pitch_trim 이면 출발~횡단보도에서 추정해 갱신)
  /lane/debug        sensor_msgs/Image (BEV 그림, publish_debug:=true)
"""

import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Float32MultiArray, Float64, Int8, UInt8

from .ground import GroundModel, estimate_pitch_trim, mask_boundary_uv
from .lane_core import LaneEstimator, LaneParams


class LaneNode(Node):

    def __init__(self):
        super().__init__('lane_node')
        d = self.declare_parameter
        lp = LaneParams()
        for name in lp.__dataclass_fields__:
            setattr(lp, name, type(getattr(lp, name))(d(name, getattr(lp, name)).value))
        self.params = lp
        self.calib_file = d('calib_file', '').value
        self.image_width = int(d('image_width', 640).value)
        self.image_height = int(d('image_height', 480).value)
        self.cam_x = float(d('cam_x', 0.33).value)
        self.cam_h = float(d('cam_h', 0.115).value)
        self.pitch_deg = float(d('pitch_deg', 40.0).value)
        self.hfov_deg = float(d('hfov_deg', 100.0).value)
        self.y_max = float(d('y_max', 1.5).value)
        self.stride = int(d('stride', 2).value)
        self.fork_hold_distance = float(d('fork_hold_distance', 3.0).value)
        self.fork_stages = [int(x) for x in d('fork_stages', [5, 6, 7]).value]
        self.offset_timeout = float(d('offset_timeout', 0.5).value)
        self.lr_confirm = int(d('lr_confirm', 3).value)
        # 이 시간(s)보다 떨어진 표지 메시지는 연속으로 안 셈. 12-10 bag 135651 58.55·59.56·59.73 초: 1 초씩 떨어진 B 오검출 3 번을
        # 연속으로 세 B 확정 → 그 뒤 계속 나온 A 무시하고 B 로 감 (objavoid 는 A). 0 = 간격 무시
        self.lr_max_gap = float(d('lr_max_gap', 0.5).value)
        self.lr_t = -1e9
        # objavoid 의 /fork/side 확정만 bias 로 씀 (12-10 bag 141146: lane 은 A, objavoid 는 B 로 따로 확정 → 가운데 차로로 표지판 충돌)
        self.use_fork_side = bool(d('use_fork_side', False).value)
        self.lr_run = 0
        self.lr_last = 0
        # 카메라 각도 자동 보정: 출발~횡단보도(auto_trim_stages) 직선 구간 마스크로 pitch_trim_deg 를 추정해 적용하고
        # /camera/pitch_trim 으로 objavoid·cone 에도 보냄. 12-10: 주행 사이에 3° 바뀜 (bag 145040 +2.5°, 145241 −0.7°)
        self.auto_trim = bool(d('auto_pitch_trim', False).value)
        # 좌우 바꿈(LaneParams.side_swap_margin)을 끄는 구간: 장애물·갈림길·라바콘은 차가 일부러 선을 넘는다
        self.side_swap_skip_stages = [int(x) for x in d('side_swap_skip_stages', [6, 7, 8]).value]
        self.auto_trim_stages = [int(x) for x in d('auto_trim_stages', [1, 2, 3, 4, 5]).value]
        self.auto_trim_period = float(d('auto_trim_period', 0.25).value)      # s, 샘플 간격
        self.auto_trim_every = int(d('auto_trim_every', 20).value)            # 새 샘플 이만큼마다 다시 추정
        self.auto_trim_min = int(d('auto_trim_min_samples', 16).value)
        self.auto_trim_max_dev = float(d('auto_trim_max_dev', 10.0).value)    # yaml 값과 이보다 다르면 버림
        self.auto_trim_warn = float(d('auto_trim_warn', 3.0).value)           # 이보다 다르면 거치대 확인 경고
        self.trim_samples = []
        self.trim_last_t = -1e9
        self.trim_since = 0
        self.trim_busy = False
        self.trim_result = None
        self.trim_done = False
        self.publish_debug = bool(d('publish_debug', False).value)
        self.frame_id = d('frame_id', 'base_link').value

        self.ground = GroundModel(self.image_width, self.image_height, self.calib_file,
                                  self.cam_x, 0.0, self.cam_h, self.pitch_deg, self.hfov_deg,
                                  float(d('pitch_trim_deg', 0.0).value))
        self.lut = None
        self.lut_shape = None
        self.trim_default = self.ground.pitch_trim_deg
        self.trim_pub = self.create_publisher(Float32, '/camera/pitch_trim', QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.trim_pub.publish(Float32(data=float(self.trim_default)))
        self.est = LaneEstimator(lp)

        self.distance = 0.0
        self.bias = 0
        self.bias_until = -1.0
        self.stage = -1
        self.offset = 0.0
        self.offset_t = -1e9

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, '/yolo/lane_mask', self.on_mask, qos)
        self.create_subscription(Int8, '/yolo/LR_sign', self.on_lr, 10)
        self.create_subscription(Int8, '/fork/side', self.on_fork_side, 10)
        self.create_subscription(Int8, '/lane/change', self.on_change, 10)
        self.create_subscription(Float32, '/lane/offset', self.on_offset, 10)
        self.create_subscription(Int8, '/course/stage', lambda m: setattr(self, 'stage', m.data), 10)
        self.create_subscription(Float64, '/encoder/distance', self.on_distance, 10)
        self.path_pub = self.create_publisher(Path, '/lane/path', 10)
        self.target_pub = self.create_publisher(Float32MultiArray, '/lane/target', 10)
        self.reacquired_pub = self.create_publisher(Float32MultiArray, '/lane/reacquired', 10)
        self.reacquiring = False
        self.zig_pub = self.create_publisher(UInt8, '/lane/zigzag', 10)
        self.debug_pub = self.create_publisher(Image, '/lane/debug', qos)
        self.t_sum = 0.0
        self.t_n = 0
        src = self.calib_file or f'pinhole h={self.cam_h} pitch={self.pitch_deg} fov={self.hfov_deg}'
        self.get_logger().info(f'lane_node 시작 (ground model: {src})')

    def on_distance(self, msg):
        self.distance = msg.data
        if self.bias != 0 and self.distance > self.bias_until:
            self.get_logger().info('갈림길 bias 해제')
            self.bias = 0

    def on_offset(self, msg):
        self.offset = float(msg.data)
        self.offset_t = time.monotonic()

    def on_fork_side(self, msg):
        if not self.use_fork_side or msg.data == 0:
            return
        b = 1 if msg.data > 0 else -1
        if b != self.bias:
            self.get_logger().info(f'갈림길 확정 (objavoid): {"A(왼쪽)" if b > 0 else "B(오른쪽)"}')
        self.bias = b
        self.bias_until = self.distance + self.fork_hold_distance

    def on_lr(self, msg):
        if self.use_fork_side:
            return
        if self.stage >= 0 and self.stage not in self.fork_stages:
            return  # 갈림길 구간 밖의 A/B 오검출 무시
        b = 1 if msg.data > 0 else -1
        if self.bias and b != self.bias:
            return   # 확정 뒤에는 bias 가 풀릴 때까지 반대 표지 무시 (12-08 3-C: bag 134415 A/B 깜빡임 → 이탈)
        if not self.bias:
            # 처음 확정은 같은 표지 lr_confirm 프레임 연속일 때만 (잠그므로 한 프레임 오검출로 정하지 않게)
            now = time.monotonic()
            fresh = self.lr_max_gap <= 0 or now - self.lr_t <= self.lr_max_gap
            self.lr_run = self.lr_run + 1 if (b == getattr(self, 'lr_last', 0) and fresh) else 1
            self.lr_last = b
            self.lr_t = now
            if self.lr_run < self.lr_confirm:
                return
        if b != self.bias:
            self.get_logger().info(f'갈림길 표지: {"A(왼쪽)" if b > 0 else "B(오른쪽)"}')
        self.bias = b
        self.bias_until = self.distance + (5.5 if b < 0 else self.fork_hold_distance)   # B 는 5.5 m 추종

    def on_change(self, msg):
        if msg.data == 0:
            self.est.reset()   # 실패한 상대 변경을 취소하고 다음 영상에서 현재 차로 재획득
            self.reacquiring = True
        else:
            for _ in range(min(2, abs(int(msg.data)))):   # ±2 = 두 차로 (objavoid 3차선)
                self.est.lane_change(1 if msg.data > 0 else -1)
            self.get_logger().info(f'차선 변경 요청 {msg.data:+d}')

    def _trim_step(self, mask, now):
        """카메라 각도 자동 보정: 샘플 모으기, 백그라운드 추정, 결과 적용 (모두 on_mask 스레드에서 적용)."""
        if self.trim_result is not None:
            trim, n = self.trim_result
            self.trim_result = None
            if trim is None:
                self.get_logger().info(f'카메라 각도 추정 실패 (직선 샘플 {n}) → pitch_trim {self.ground.pitch_trim_deg:+.2f}° 유지')
            elif abs(trim - self.trim_default) > self.auto_trim_max_dev:
                self.get_logger().warn(f'카메라 각도 추정 {trim:+.2f}° 가 설정 {self.trim_default:+.2f}° 와 너무 다름 → 무시')
            elif abs(trim - self.ground.pitch_trim_deg) >= 0.1:
                self.get_logger().info(f'카메라 각도 보정 {self.ground.pitch_trim_deg:+.2f}° → {trim:+.2f}° (샘플 {n})')
                if abs(trim - self.trim_default) > self.auto_trim_warn:
                    self.get_logger().warn(f'카메라가 설정({self.trim_default:+.1f}°)보다 {trim - self.trim_default:+.1f}° '
                                           f'{"더 숙여짐" if trim > self.trim_default else "덜 숙여짐"} → 거치대 확인 (보이는 거리 달라짐)')
                self.ground.H = self.ground.trimmed_H(trim)
                self.ground.pitch_trim_deg = trim
                self.lut = None
                self.trim_pub.publish(Float32(data=float(trim)))
        if not self.auto_trim or self.trim_done:
            return
        if self.stage not in self.auto_trim_stages:
            if self.stage > max(self.auto_trim_stages):
                self.trim_done = True   # 장애물 구간부터는 고정
            return
        if now - self.trim_last_t < self.auto_trim_period:
            return
        self.trim_last_t = now
        self.trim_samples.append(mask_boundary_uv(mask, self.ground))
        self.trim_since += 1
        if (len(self.trim_samples) >= self.auto_trim_min and self.trim_since >= self.auto_trim_every
                and not self.trim_busy):
            self.trim_since = 0
            self.trim_busy = True
            samples = list(self.trim_samples)

            def work():
                try:
                    trim, _ = estimate_pitch_trim(samples, self.ground)
                    self.trim_result = (trim, len(samples))
                finally:
                    self.trim_busy = False
            threading.Thread(target=work, daemon=True).start()

    def on_mask(self, msg):
        t0 = time.monotonic()
        mask = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        self._trim_step(mask, t0)
        if self.lut is None or self.lut_shape != mask.shape:
            p = self.params
            self.lut = self.ground.build_lut(msg.width, msg.height, p.x_min - 0.05,
                                             p.x_max + 0.05, self.y_max)
            self.lut_shape = mask.shape
        s = max(1, self.stride)
        sub = mask[::s, ::s]
        lut = self.lut[::s, ::s]
        vv, uu = np.nonzero(sub)
        xy = lut[vv, uu]
        cls = sub[vv, uu]
        ok = np.isfinite(xy[:, 0])
        xy, cls = xy[ok].astype(np.float64), cls[ok]

        offset = self.offset if time.monotonic() - self.offset_t < self.offset_timeout else 0.0
        self.est.side_swap_enabled = self.stage not in self.side_swap_skip_stages
        res = self.est.update(xy, cls, self.bias, offset, fork_zone=self.stage == 7)
        if res.side_swapped:
            self.get_logger().warn('한쪽 선이 차 반대편에 있음 → 좌우를 바꿔 붙임 (커브에서 선 놓친 뒤 오인식)',
                                   throttle_duration_sec=1.0)
        if res.flip_rejected:
            self.get_logger().warn('한쪽 선 횡오차 급변 → 반대편 선으로 잘못 잡은 것으로 보고 이 프레임 버림',
                                   throttle_duration_sec=1.0)

        path = Path()
        path.header.stamp = msg.header.stamp
        path.header.frame_id = self.frame_id
        for x, y in res.path:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)
        # 경로를 먼저 보내야 controller 가 target 받을 때 최신 경로를 쓴다
        tgt = Float32MultiArray()
        tgt.data = [float(v) for v in res.target_array(self.bias)]
        self.target_pub.publish(tgt)
        if self.reacquiring and res.valid:
            self.reacquired_pub.publish(tgt)
            self.reacquiring = False
        self.zig_pub.publish(UInt8(data=res.zigzag))

        if self.publish_debug:
            self._debug(xy, cls, res, msg.header)
        self.t_sum += time.monotonic() - t0
        self.t_n += 1
        if self.t_n >= 300:
            self.get_logger().info(f'lane 평균 {1000 * self.t_sum / self.t_n:.1f} ms')
            self.t_sum, self.t_n = 0.0, 0

    def _debug(self, xy, cls, res, header):
        """BEV 그림: 위 = 앞, 1px = 1cm."""
        p = self.params
        W, H = 300, int((p.x_max + 0.1) * 100)
        img = np.zeros((H, W, 3), np.uint8)
        colors = np.array([[0, 0, 0], [0, 220, 255], [255, 255, 255], [255, 0, 255],
                           [0, 128, 255], [255, 255, 0], [0, 255, 0], [255, 0, 0]], np.uint8)

        def px(x, y):
            return (H - 1 - (x * 100).astype(int)), (W // 2 - (y * 100).astype(int))

        r, c = px(xy[:, 0], xy[:, 1])
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        img[r[ok], c[ok]] = colors[np.clip(cls[ok], 0, 7)]
        xs = np.linspace(p.x_min, p.x_max, 40)
        for side, col in ((res.left, (0, 0, 255)), (res.right, (255, 0, 0))):
            if side.poly is not None:
                r, c = px(xs, np.polyval(side.poly, xs))
                ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
                img[r[ok], c[ok]] = col
        if res.valid:
            r, c = px(res.path[:, 0], res.path[:, 1])
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            img[r[ok], c[ok]] = (0, 255, 0)
        m = Image()
        m.header = header
        m.height, m.width = img.shape[:2]
        m.encoding = 'bgr8'
        m.step = m.width * 3
        m.data = img.tobytes()
        self.debug_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = LaneNode()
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
