cmake_minimum_required(VERSION 3.8)
project(fm_gz_bridge)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(PkgConfig REQUIRED)

pkg_check_modules(GZ_MSGS REQUIRED gz-msgs10)
pkg_check_modules(GZ_TRANSPORT REQUIRED gz-transport13)

add_executable(joint_state_to_gz src/joint_state_to_gz.cpp)
target_include_directories(joint_state_to_gz PRIVATE
  ${GZ_MSGS_INCLUDE_DIRS}
  ${GZ_TRANSPORT_INCLUDE_DIRS}
)
target_link_libraries(joint_state_to_gz
  ${GZ_MSGS_LIBRARIES}
  ${GZ_TRANSPORT_LIBRARIES}
)
ament_target_dependencies(joint_state_to_gz
  geometry_msgs
  rclcpp
  sensor_msgs
  std_msgs
)

install(TARGETS joint_state_to_gz
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
