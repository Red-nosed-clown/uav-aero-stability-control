cmake_minimum_required(VERSION 3.0.2)
project(navrl_real_ros1)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  mavros_msgs
  message_generation
  nav_msgs
  rospy
  sensor_msgs
  std_msgs
)

add_message_files(
  FILES
  ObservationDebug.msg
  ControllerDebug.msg
  WallMetrics.msg
)

generate_messages(
  DEPENDENCIES
  geometry_msgs
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS geometry_msgs mavros_msgs message_runtime nav_msgs rospy sensor_msgs std_msgs
)

catkin_install_python(PROGRAMS
  scripts/run_controller_node.py
  scripts/state_logger_node.py
  scripts/export_identification_csv.py
  scripts/check_log_quality.py
  scripts/export_actor_onnx.py
  scripts/sanity_check_obs.py
  scripts/replay_log_inference.py
  scripts/preflight_check.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(PROGRAMS
  scripts/start_logging.sh
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  launch
  configs
  models
  docs
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
