"""ROS 없이 노드 코드를 돌리기 위한 가짜 rclpy / 메시지 모듈.

노드의 node.py 를 그대로 import 해서 콜백(feed)과 타이머(tick)를 직접 호출한다.
config/*.yaml 파라미터도 실제 launch 처럼 읽는다 (load_params).
"""

import glob
import os
import sys
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


class _Msg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _Header:
    def __init__(self):
        self.stamp = None
        self.frame_id = ''


class _Drive:
    def __init__(self):
        self.speed = 0.0
        self.steering_angle = 0.0


class AckermannDriveStamped:
    def __init__(self):
        self.header = _Header()
        self.drive = _Drive()


class Float32MultiArray:
    def __init__(self, data=None):
        self.data = list(data or [])


class Path:
    def __init__(self):
        self.header = _Header()
        self.poses = []


class PoseStamped:
    def __init__(self):
        self.header = None
        self.pose = types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0),
                                          orientation=types.SimpleNamespace(w=1.0))


def _simple(name):
    def init(self, data=None):
        self.data = data
    return type(name, (), {'__init__': init})


class Node:
    """rclpy.node.Node 대용. feed(topic, msg) 로 구독 콜백, tick() 으로 타이머 실행."""
    PARAMS = {}

    def __init__(self, name):
        self.name = name
        self.subs = {}
        self.pubs = {}
        self.timers = []
        self.log = []

    def declare_parameter(self, n, default):
        for sec in (self.name, '/**'):
            if n in Node.PARAMS.get(sec, {}):
                return types.SimpleNamespace(value=Node.PARAMS[sec][n])
        return types.SimpleNamespace(value=default)

    def create_publisher(self, _type, topic, _qos):
        pub = types.SimpleNamespace(topic=topic, msgs=[])
        pub.publish = pub.msgs.append
        self.pubs[topic] = pub
        return pub

    def create_subscription(self, _type, topic, cb, _qos):
        self.subs.setdefault(topic, []).append(cb)

    def create_timer(self, _dt, cb):
        self.timers.append(cb)

    def get_logger(self):
        node = self

        class L:
            def info(self, m, **k):
                node.log.append(m)
                if Node.VERBOSE:
                    print(f'  [{node.name}] {m}')
            warning = error = info
        return L()

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))

    def destroy_node(self):
        pass

    def feed(self, topic, msg):
        for cb in self.subs.get(topic, []):
            cb(msg)

    def tick(self):
        for cb in self.timers:
            cb()


Node.VERBOSE = False


def install():
    """sys.modules 에 가짜 ROS 모듈을 넣고 모든 autorace 패키지를 import 경로에 추가."""
    def mod(name):
        m = types.ModuleType(name)
        sys.modules[name] = m
        return m

    for pkg in ['rclpy', 'std_msgs', 'ackermann_msgs', 'sensor_msgs', 'nav_msgs', 'geometry_msgs']:
        mod(pkg)
    rclpy = sys.modules['rclpy']
    rclpy.init = lambda **k: None
    rclpy.ok = lambda: False
    rclpy.shutdown = lambda: None
    rclpy.spin = lambda n: None
    mod('rclpy.node').Node = Node
    mod('rclpy.executors').ExternalShutdownException = type('ExternalShutdownException', (Exception,), {})
    qos = mod('rclpy.qos')
    qos.qos_profile_sensor_data = None
    qos.QoSProfile = lambda **k: None
    qos.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    qos.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
    std = mod('std_msgs.msg')
    for c in ['Bool', 'Float32', 'Float64', 'Int8', 'Int32', 'UInt8', 'String']:
        setattr(std, c, _simple(c))
    std.Float32MultiArray = Float32MultiArray
    mod('ackermann_msgs.msg').AckermannDriveStamped = AckermannDriveStamped
    sens = mod('sensor_msgs.msg')
    for c in ['LaserScan', 'Image', 'CompressedImage']:
        setattr(sens, c, type(c, (_Msg,), {}))
    mod('nav_msgs.msg').Path = Path
    mod('geometry_msgs.msg').PoseStamped = PoseStamped
    for p in sorted(glob.glob(os.path.join(ROOT, '*_ws', 'src', 'autorace_*'))):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_params():
    """모든 패키지 config/*.yaml 을 launch 처럼 읽는다."""
    import yaml
    for f in glob.glob(os.path.join(ROOT, '*_ws', 'src', 'autorace_*', 'config', '*.yaml')):
        if 'camera_calib' in f:
            continue
        for sec, body in (yaml.safe_load(open(f)) or {}).items():
            if isinstance(body, dict) and 'ros__parameters' in body:
                Node.PARAMS.setdefault(sec, {}).update(body['ros__parameters'])
