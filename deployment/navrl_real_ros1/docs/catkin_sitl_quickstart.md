# Catkin SITL Quickstart

This is the shortest practical path from source checkout to a first SITL run.

## 1. Put the Package Into a Catkin Workspace

```bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws/src
ln -s /home/pc/NavRL/isaac-training/navrl_real_ros1 .
```

If you already have a workspace, only the `ln -s` step is needed.

## 2. Build

With `catkin_make`:

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

With `catkin build`:

```bash
cd ~/catkin_ws
catkin build navrl_real_ros1
source devel/setup.bash
```

## 3. Check ROS Package Resolution

```bash
rospack find navrl_real_ros1
rosmsg show navrl_real_ros1/ObservationDebug
```

Both commands should resolve without errors.

## 4. Start PX4 SITL and MAVROS

Bring up your normal PX4 SITL + MAVROS stack first.

The controller expects these interfaces:

- `/mavros/state`
- `/mavros/local_position/odom`
- `/mavros/imu/data`
- `/mavros/set_mode`
- `/mavros/cmd/arming`
- optional `/scan`

## 5. Run the Preflight Checker

Strict check:

```bash
rosrun navrl_real_ros1 preflight_check.py --topics $(rospack find navrl_real_ros1)/configs/topics.yaml
```

Hover-only check without `/scan`:

```bash
rosrun navrl_real_ros1 preflight_check.py --topics $(rospack find navrl_real_ros1)/configs/topics.yaml --allow-missing-scan
```

## 6. Start the Safest Mode First

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover
```

If you want the node to request Offboard and arm automatically in SITL:

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover auto_request_offboard:=true auto_arm:=true
```

## 7. Verify Debug Topics

```bash
rostopic echo /navrl/debug/observation -n 1
rostopic echo /navrl/debug/controller -n 1
rostopic echo /navrl/debug/wall_metrics -n 1
```

Check these first:

- `ObservationDebug.state` length is 14
- `ControllerDebug.preview_pos` is changing or stable in a sensible way
- `ControllerDebug.fallback_reason` is empty or understandable
- `WallMetrics.dist_left` and `dist_right` are finite if scan input is enabled

## 8. Start Data Logging Early

Do this before serious tuning or policy tests.

Why:

- it keeps one synchronized raw CSV for fast inspection
- it keeps one rosbag for full replay or parser fixes later
- it writes metadata so the export script knows the geometry and resampling rules

The package now includes its own logging chain, so you do not need to go back to
the training workspace to collect identification data.

Start the logger in another terminal:

```bash
source ~/catkin_ws/devel/setup.bash

rosrun navrl_real_ros1 start_logging.sh \
  $(rospack find navrl_real_ros1)/configs/logger_real.yaml \
  --exp-id sitl001 \
  --speed-level low \
  --trajectory-type centerline \
  --comment "first sitl logger check"
```

By default this logger consumes:

- `/mavros/imu/data`
- `/mavros/local_position/pose`
- `/mavros/local_position/velocity_local`
- `/scan`
- `/navrl/debug/controller`
- `/navrl/debug/wall_metrics`
- `/mavros/state`
- `/mavros/battery` if available

What it writes:

- `~/navrl_real_logs/csv/<run>.raw.csv`
- `~/navrl_real_logs/rosbag/<run>.bag`
- `~/navrl_real_logs/meta/<run>.yaml`

The important point is that `/navrl/debug/controller` now carries both:

- reference data: `x_ref, y_ref, z_ref, vx_ref, vy_ref, vz_ref, yaw_ref`
- nominal controller output: `ax_nom, ay_nom, az_nom`

That means the exported dataset can directly support residual analysis instead of
only state replay.

Optional but strongly recommended label topics:

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=enter_corridor,segment_id=centerline'" -1

rostopic pub /navrl/logger/environment std_msgs/String \
  "data: 'wind_level=fan_low,door_state=closed,trajectory_type=centerline'" -1
```

Use event labels whenever a segment meaning changes:

- entering the corridor
- switching from centerline to left-wall or right-wall
- manual takeover
- invalid run section

After a run, convert raw CSV into fixed-rate identification CSV:

```bash
rosrun navrl_real_ros1 export_identification_csv.py \
  --raw-csv ~/navrl_real_logs/csv/<run>.raw.csv
```

Then check whether the exported file is usable for identification:

```bash
rosrun navrl_real_ros1 check_log_quality.py \
  --csv ~/navrl_real_logs/csv/<run>.id.csv \
  --strict
```

If this step fails, do not move on to large experiment batches yet. First fix the
missing topic, label, or nominal source while the setup is still small.

## 9. Move to Pure MPC

```bash
roslaunch navrl_real_ros1 pure_mpc.launch
```

What we want to see:

- no repeated fallback
- preview setpoint moves forward gradually
- `speed_scale` stays near `1.0` in benign conditions
- `safe_bias_y` stays small unless wall asymmetry appears

To send a dynamic local waypoint after `pure_mpc` is running:

```bash
rostopic pub -1 /navrl/goal geometry_msgs/PoseStamped "{header: {frame_id: 'map'}, pose: {position: {x: 5.0, y: 0.0, z: 1.5}, orientation: {w: 1.0}}}"
```

The waypoint is interpreted in the same local frame as `/mavros/local_position/odom`.
If `z <= 0`, the controller uses `hover_altitude_m` from `configs/deploy.yaml`.

## 10. Only Then Try MPC + RL

Install/check deployment-side inference dependencies in the same Python environment used by ROS:

```bash
python3 -c "import onnxruntime; print(onnxruntime.__version__)"
```

Make sure the model is not a placeholder:

```bash
ls -lh $(rospack find navrl_real_ros1)/models/actor.onnx
```

If `actor.onnx` is `0` bytes, export a real checkpoint first:

```bash
python3 /home/pc/NavRL/isaac-training/navrl_real_ros1/scripts/export_actor_onnx.py \
  --checkpoint /home/pc/NavRL/isaac-training/logs/your_run/checkpoint_xxx.pt \
  --output $(rospack find navrl_real_ros1)/models/actor.onnx \
  --normalization-output $(rospack find navrl_real_ros1)/models/normalization.json
```

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=mpc_rl
```

Before this step:

- `models/actor.onnx` must be a real exported model
- `models/normalization.json` must match training
- `pure_mpc` should already behave acceptably

After launch, confirm RL is actually active:

```bash
rostopic echo /navrl/debug/controller -n 5
```

Check:

- `mode` is `mpc_rl`
- `fallback_reason` is empty
- `cost_params` are not always all zeros

## 11. Recommended Order

1. `preflight_check.py`
2. `offboard_hover`
3. `start_logging.sh`
4. `pure_mpc`
5. `mpc_rl`
