cmake_minimum_required(VERSION 3.16)
project(sm_memory)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sm_msgs REQUIRED)

# 引擎源码：工作区外的软链接，EXCLUDE_FROM_ALL 只构建被依赖的 sm 目标
set(SM_ENGINE_DIR "$ENV{HOME}/sm_engine")
if(NOT EXISTS "${SM_ENGINE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "找不到引擎源码，请先 ln -sfn <spatial_memory 路径> ~/sm_engine")
endif()
add_subdirectory(${SM_ENGINE_DIR} ${CMAKE_BINARY_DIR}/sm_engine EXCLUDE_FROM_ALL)

add_executable(memory_node src/memory_node.cpp)
ament_target_dependencies(memory_node rclcpp sm_msgs)
target_link_libraries(memory_node sm)

install(TARGETS memory_node DESTINATION lib/${PROJECT_NAME})

ament_package()