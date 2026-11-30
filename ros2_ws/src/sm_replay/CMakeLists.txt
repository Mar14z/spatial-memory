cmake_minimum_required(VERSION 3.8)
project(sm_replay)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sm_msgs REQUIRED)

add_executable(replay_node src/replay_node.cpp)
ament_target_dependencies(replay_node rclcpp sm_msgs)

install(TARGETS replay_node DESTINATION lib/${PROJECT_NAME})

ament_package()