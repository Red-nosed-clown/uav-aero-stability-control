# Real-Flight Data Collection

This package now carries its own identification-oriented data collection chain.

## What is included

- `scripts/state_logger_node.py`
  ROS1 logger node for synchronized raw CSV + rosbag + metadata export
- `scripts/export_identification_csv.py`
  post-process raw CSV into fixed-rate `*.id.csv`
- `scripts/check_log_quality.py`
  validate whether a run is usable for identification
- `configs/logger_real.yaml`
  default logger config for the current `navrl_real_ros1` real-flight topics

## Default topic mapping

The logger is configured to consume the topics already produced by this package:

- `/mavros/imu/data`
- `/mavros/local_position/pose`
- `/mavros/local_position/velocity_local`
- `/scan`
- `/navrl/debug/wall_metrics`
- `/navrl/debug/controller`
- `/mavros/state`
- `/mavros/battery`
- `/navrl/logger/event`
- `/navrl/logger/environment`

`/navrl/debug/controller` is used for both:

- reference logging: `x_ref, y_ref, z_ref, vx_ref, vy_ref, vz_ref, yaw_ref`
- nominal logging: `ax_nom, ay_nom, az_nom`

`/scan` is kept as the raw wall observation, while `/navrl/debug/wall_metrics`
overrides the processed wall-distance fields when available.

## Start logging

Standalone:

```bash
rosrun navrl_real_ros1 start_logging.sh \
  $(rospack find navrl_real_ros1)/configs/logger_real.yaml \
  --exp-id exp001 \
  --speed-level low \
  --trajectory-type centerline \
  --comment "first real-flight run"
```

Together with the controller:

```bash
roslaunch navrl_real_ros1 real_offboard.launch \
  mode:=offboard_hover \
  enable_logger:=true \
  logger_run_tag:=exp001_hover
```

## Event and environment labels

Recommended examples:

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=enter_corridor,segment_id=centerline'" -1

rostopic pub /navrl/logger/environment std_msgs/String \
  "data: 'wind_level=fan_low,door_state=closed,trajectory_type=left_wall'" -1
```

## Export and quality check

```bash
rosrun navrl_real_ros1 export_identification_csv.py \
  --raw-csv ~/navrl_real_logs/csv/<run>.raw.csv

rosrun navrl_real_ros1 check_log_quality.py \
  --csv ~/navrl_real_logs/csv/<run>.id.csv \
  --strict
```
