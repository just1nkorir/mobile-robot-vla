import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    bringup = get_package_share_directory('yahboom_rosmaster_bringup')
    vla_pkg = get_package_share_directory('yahboom_rosmaster_vla')
    cfg     = os.path.join(vla_pkg, 'config', 'vla_config.yaml')

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup, 'launch',
                         'rosmaster_x3_gazebo.launch.py')),
        launch_arguments={
            'world_file':     'house.world',
            'use_rviz':       'false',
            'headless':       'False',
            'enable_odom_tf': 'true',
            'use_sim_time':   'true',
        }.items(),
    )

    collector = TimerAction(period=8.0, actions=[
        Node(
            package='yahboom_rosmaster_vla',
            executable='data_collector.py',
            name='vla_data_collector',
            parameters=[{'config_path': cfg}],
            output='screen',
        )
    ])

    episode_mgr = TimerAction(period=10.0, actions=[
        Node(
            package='yahboom_rosmaster_vla',
            executable='episode_manager.py',
            name='vla_episode_manager',
            arguments=[cfg],
            output='screen',
        )
    ])

    teleop = Node(
        package='teleop_twist_keyboard',
        executable='teleop_twist_keyboard',
        name='teleop',
        prefix='xterm -e',
        output='screen',
    )

    return LaunchDescription([sim, collector, episode_mgr, teleop])
