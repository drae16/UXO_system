cmake_minimum_required(VERSION 3.5)
project(nav_search)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rosidl_default_runtime REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(control_msgs REQUIRED)
#find_package(go2_robot_sdk REQUIRED)
find_package(go2_interfaces REQUIRED)
find_package(interbotix_xs_msgs REQUIRED)


# ---- Actions ----
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/DetectTarget.action"
  "action/ScanArea.action"
  "action/Reconstruct.action"
  "srv/TrackTarget.srv"
  DEPENDENCIES geometry_msgs
)

# ---- C++ nodes ----
add_executable(arm_search src/arm_search.cpp)
ament_target_dependencies(
  arm_search
  rclcpp
  rclcpp_action
  moveit_ros_planning_interface
  nav2_msgs
  nav_msgs
  tf2_ros
  tf2_geometry_msgs
  interbotix_xs_msgs
  go2_interfaces
)

rosidl_target_interfaces(arm_search
  ${PROJECT_NAME} "rosidl_typesupport_cpp")

add_executable(construct_target src/construct_target.cpp)
ament_target_dependencies(
  construct_target
  rclcpp
  rclcpp_action
  moveit_ros_planning_interface
  nav2_msgs
  nav_msgs
  tf2_ros
  tf2_geometry_msgs
  interbotix_xs_msgs
)

rosidl_target_interfaces(construct_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp")

add_executable(track_target src/track_target.cpp)
ament_target_dependencies(
  track_target
  rclcpp
  geometry_msgs
  control_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

rosidl_target_interfaces(track_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp")

add_executable(gps_gate_node src/gps_gate_node.cpp)
ament_target_dependencies(
  gps_gate_node
  rclcpp
  nav_msgs
  std_srvs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

add_executable(sar_scan src/sar_scan.cpp)
ament_target_dependencies(sar_scan
  rclcpp
  std_msgs
  geometry_msgs
  moveit_msgs
  moveit_core
  moveit_ros_planning_interface
  tf2
)

install(TARGETS
  arm_search
  track_target
  gps_gate_node
  construct_target
  sar_scan
  DESTINATION lib/${PROJECT_NAME})

install(
  DIRECTORY models/
  DESTINATION share/${PROJECT_NAME}/models
)

# ---- Python nodes (scripts) ----
install(PROGRAMS
  scripts/yolo_node.py
  scripts/arm_test.py
  scripts/construct_test.py
  scripts/run_task_tester.py
  DESTINATION lib/${PROJECT_NAME})

# Export action interfaces
ament_export_dependencies(rosidl_default_runtime geometry_msgs)

ament_package()