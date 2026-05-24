cmake_minimum_required(VERSION 3.8)
project(yahboom_rosmaster_vla)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  scripts/data_collector.py
  scripts/episode_manager.py
  scripts/scripted_policy.py
  scripts/vla_client.py
  scripts/verify_dataset.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
