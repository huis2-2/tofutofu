import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('autorace_objavoid'), 'config', 'objavoid.yaml')
    # 카메라 설정(/** 블록)은 lane.yaml 에서 같이 읽는다
    lane_config = os.path.join(
        get_package_share_directory('autorace_lane'), 'config', 'lane.yaml')
    slow_config = os.path.join(get_package_share_directory('autorace_slow'), 'config', 'slow.yaml')
    config = LaunchConfiguration('config')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_config),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='autorace_objavoid', executable='objavoid_node', name='objavoid_node', output='screen',
            parameters=[lane_config, slow_config, config, {'use_sim_time': LaunchConfiguration('use_sim_time')}],
        ),
    ])
