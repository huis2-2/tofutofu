"""전체 실행: 센서 → YOLO → 차선/제어 → 미션 → mux → drive (+ rosbag 기록).

  ros2 launch autorace_bringup autorace.launch.py                 # 주행 + rosbag 기록 (기본, 모방학습용)
  ros2 launch autorace_bringup autorace.launch.py record:=false   # 기록 없이
  주행 후: ./tools/upload_bag.sh --all  (검사 → GitHub Release 업로드 → 목록 커밋)
  ros2 launch autorace_bringup autorace.launch.py drive:=false    # 바퀴 출력 없이 인식만 확인
  ros2 launch autorace_bringup autorace.launch.py missions:=false # 차선 주행만 (속도 튜닝)
  ros2 launch autorace_bringup autorace.launch.py wait_start:=true # 대회: 미리 띄워 두고 ./tools/start.sh 로 출발
  ros2 launch autorace_bringup autorace.launch.py start_stage:=8   # 8번(라바콘)부터 시험
  ros2 launch autorace_bringup autorace.launch.py map:=true        # 트랙 지도 보조 (map_ws/config/map.yaml 에서 기능별로 켬)

각 패키지 설정은 <패키지>/config/*.yaml. 이 launch 는 그 파일들을 그대로 쓴다.
"""

import os
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# yolo_node 는 ultralytics/torch 가 필요한데 시스템 python 에는 없다.
# ~/.venvs/yolo 의 site-packages 를 yolo_node 에만 붙인다 (다른 노드는 시스템 numpy 그대로).
YOLO_VENV_SITE = os.path.expanduser('~/.venvs/yolo/lib/python3.12/site-packages')


def yolo_env():
    paths = [YOLO_VENV_SITE] if os.path.isdir(YOLO_VENV_SITE) else []
    if os.environ.get('PYTHONPATH'):
        paths.append(os.environ['PYTHONPATH'])
    return {'PYTHONPATH': os.pathsep.join(paths)} if paths else {}


def cfg(pkg, name):
    return os.path.join(get_package_share_directory(pkg), 'config', name)


def cfg_optional(pkg, name):
    """map_ws 를 아직 빌드 안 했어도 map:=false 면 launch 가 돌게 (map:=true 면 노드 시작에서 에러)."""
    try:
        return cfg(pkg, name)
    except Exception:  # noqa: BLE001 (PackageNotFoundError)
        return {}


RECORD_TOPICS = [
    '/camera/image_raw/compressed',
    '/drive/cmd', '/drive/steering_us', '/drive/throttle_us', '/drive/steering',
    '/encoder/speed', '/encoder/distance', '/encoder/count', '/encoder/pulses', '/encoder/a_edges', '/encoder/b_edges',   # pulses: (12-09) 빠를 때 카운트 상쇄 비교용
    '/lidar/speed', '/lidar/odom_debug',   # (12-09) 엔코더 비교용 LiDAR 속도
    '/scan',
    '/yolo/detections', '/yolo/timing', '/yolo/signal', '/yolo/LR_sign',
    '/yolo/slow_sign', '/yolo/slow_down', '/yolo/no_speed_limit', '/yolo/parking_sign', '/yolo/cone', '/fork/side',
    '/camera/pitch_trim',
    '/yolo/lane_mask',   # (12-09) 320x240 mono8 ≈ 1.5 MB/s. 먼 장애물 차로 배정(화면 기준) 검증용
    '/lane/target', '/lane/path', '/lane/zigzag', '/lane/control_debug',
    '/mission/lane', '/mux/active_source', '/mux/speed_cap',
    '/crosswalk/state', '/signal/state', '/parking/state',
    '/slow/active', '/objavoid/active', '/cone/active',
    '/slow/state', '/objavoid/state', '/cone/debug',   # cone/debug: (12-09) 콘 판단 진단 JSON
    '/course/stage', '/course/name', '/lane/offset', '/lane/change',
    '/map/hint', '/map/status',
]


def generate_launch_description():
    record = LaunchConfiguration('record')
    drive = LaunchConfiguration('drive')
    missions = LaunchConfiguration('missions')
    lidar = LaunchConfiguration('lidar')
    debug = LaunchConfiguration('debug')
    yolo_debug = LaunchConfiguration('yolo_debug')
    bag_dir = LaunchConfiguration('bag_dir')
    wait_start = LaunchConfiguration('wait_start')
    start_stage = LaunchConfiguration('start_stage')
    use_map = LaunchConfiguration('map')
    sensors = cfg('autorace_bringup', 'sensors.yaml')

    def node(pkg, exe, config, condition=None, extra=None, env=None):
        params = (config if isinstance(config, list) else [config]) + ([extra] if extra else [])
        return Node(package=pkg, executable=exe, name=exe, output='screen',
                    parameters=params, condition=condition, additional_env=env)

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return LaunchDescription([
        DeclareLaunchArgument('record', default_value='true'),
        DeclareLaunchArgument('drive', default_value='true'),
        DeclareLaunchArgument('missions', default_value='true'),
        DeclareLaunchArgument('lidar', default_value='true'),
        DeclareLaunchArgument('debug', default_value='false',
                              description='YOLO/lane 디버그 영상 발행'),
        DeclareLaunchArgument('yolo_debug', default_value=debug,
                              description='YOLO 디버그 영상 발행 (기본값은 debug)'),
        DeclareLaunchArgument('bag_dir', default_value=os.path.expanduser(
            f'~/tofutofu/datasets/bags/run_{stamp}')),
        DeclareLaunchArgument('wait_start', default_value='false',
                              description='true: /mux/enable 받을 때까지 정지 (tools/start.sh)'),
        DeclareLaunchArgument('start_stage', default_value='1',
                              description='코스 구간 1~11 (그 구간부터 시험)'),
        DeclareLaunchArgument('map', default_value='false',
                              description='true: 트랙 지도 보조 노드 (map_ws). false 면 예전과 완전히 같음'),

        # sensor_ws
        node('camera_node', 'camera_node', sensors,
             extra={'publish_compressed': ParameterValue(record, value_type=bool)}),
        node('encoder_node', 'encoder_node', sensors),
        node('sllidar_ros2', 'sllidar_node', sensors, IfCondition(lidar)),
        # LiDAR 스캔 매칭 속도 (엔코더 검증용, 아직 제어에 안 씀)
        node('autorace_lidar_odom', 'lidar_odom_node', cfg('autorace_lidar_odom', 'lidar_odom.yaml'), IfCondition(lidar)),

        # yolo_ws, lane_ws
        node('autorace_yolo', 'yolo_node', cfg('autorace_yolo', 'yolo.yaml'),
             extra={'publish_debug': ParameterValue(yolo_debug, value_type=bool)}, env=yolo_env()),
        node('autorace_lane', 'lane_node', cfg('autorace_lane', 'lane.yaml'),
             extra={'publish_debug': ParameterValue(debug, value_type=bool)}),
        node('autorace_lane', 'controller_node', cfg('autorace_lane', 'lane.yaml')),

        # map_ws: 트랙 지도 + 위치 추정 → /map/hint (controller 보조), /lane/offset (코너 아웃-인-아웃)
        node('autorace_map', 'map_node', cfg_optional('autorace_map', 'map.yaml'), IfCondition(use_map)),

        # course_ws: 지금 몇 번 구간인지 → 미션마다 자기 구간에서만 동작
        node('autorace_course', 'course_node', cfg('autorace_course', 'course.yaml'),
             IfCondition(missions),
             extra={'start_stage': ParameterValue(start_stage, value_type=int)}),

        # 미션 ws
        node('autorace_crosswalk', 'crosswalk_node', cfg('autorace_crosswalk', 'crosswalk.yaml'),
             IfCondition(missions)),
        node('autorace_signal', 'signal_node', cfg('autorace_signal', 'signal.yaml'),
             IfCondition(missions)),
        node('autorace_parking', 'parking_node', cfg('autorace_parking', 'parking.yaml'),
             IfCondition(missions)),
        node('autorace_slow', 'slow_node', cfg('autorace_slow', 'slow.yaml'),
             IfCondition(missions)),
        node('autorace_objavoid', 'objavoid_node',
             [cfg('autorace_lane', 'lane.yaml'), cfg('autorace_slow', 'slow.yaml'),
              cfg('autorace_objavoid', 'objavoid.yaml')],
             IfCondition(missions)),
        node('autorace_cone', 'cone_node',   # 카메라 위주라 LiDAR 없어도 실행
             [cfg('autorace_lane', 'lane.yaml'), cfg('autorace_cone', 'cone.yaml')],
             IfCondition(missions)),

        # mux_ws, drive_ws
        node('autorace_mux', 'mux_node', cfg('autorace_mux', 'mux.yaml'),
             extra={'start_enabled': ParameterValue(
                 PythonExpression(["'false' if '", wait_start, "' == 'true' else 'true'"]), value_type=bool)}),
        node('autorace_drive', 'drive_node', cfg('autorace_drive', 'drive.yaml'), IfCondition(drive)),

        ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-s', 'mcap', '-o', bag_dir] + RECORD_TOPICS,
            output='screen', condition=IfCondition(record)),
    ])
