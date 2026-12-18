# SITL Bring-Up Guide

This guide is the practical bring-up path for `navrl_real_ros1`.
Start conservative and only enable more autonomy after each lower-risk stage behaves correctly.

## 1. Build the Workspace

Example catkin workspace flow:

```bash
cd ~/catkin_ws/src
ln -s /home/pc/NavRL/isaac-training/navrl_real_ros1 .
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

If you use `catkin build`, the equivalent is fine.

## 2. Start PX4 SITL + MAVROS

Bring up PX4 SITL and MAVROS in your usual environment first.
The deployment node assumes these external interfaces exist:

- `/mavros/state`
- `/mavros/local_position/odom`
- `/mavros/imu/data`
- `/mavros/set_mode`
- `/mavros/cmd/arming`
- optional first-pass wall sensing: `/scan`

## 3. Run the Preflight Check

Before launching the controller, verify ROS master, MAVROS topics, and services:

```bash
rosrun navrl_real_ros1 preflight_check.py   --topics $(rospack find navrl_real_ros1)/configs/topics.yaml
```

If `/scan` is not available yet, you can allow that for hover-only tests:

```bash
rosrun navrl_real_ros1 preflight_check.py   --topics $(rospack find navrl_real_ros1)/configs/topics.yaml   --allow-missing-scan
```

## 4. First Launch: Hover Only

Start with the safest mode:

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover
```

Only use automatic Offboard request and arming in SITL after basic topic flow is confirmed:

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch   mode:=offboard_hover   auto_request_offboard:=true   auto_arm:=true
```

## 5. Inspect Debug Topics

Once the node is running, inspect the debug outputs:

```bash
rostopic echo /navrl/debug/observation -n 1
rostopic echo /navrl/debug/controller -n 1
rostopic echo /navrl/debug/wall_metrics -n 1
```

What to check:

- `ObservationDebug.state` has 14 values
- `ObservationDebug.risk_score` is finite
- `ControllerDebug.preview_pos` is updating
- `ControllerDebug.fallback_reason` is empty or expected
- `WallMetrics.dist_left/right` are finite if wall sensing is enabled

## 6. Move to Pure MPC

After hover is stable:

```bash
roslaunch navrl_real_ros1 pure_mpc.launch
```

Expected behavior:

- preview setpoints move forward gradually
- `speed_scale` stays near 1 in open space
- `safe_bias_y` stays small unless wall asymmetry appears
- no repeated fallback unless observation freshness is broken

You can also send a dynamic local waypoint:

```bash
rostopic pub -1 /navrl/goal geometry_msgs/PoseStamped "{header: {frame_id: 'map'}, pose: {position: {x: 5.0, y: 0.0, z: 1.5}, orientation: {w: 1.0}}}"
```

This overrides the default reference generated from `configs/deploy.yaml`.

## 7. Only Then Try MPC + RL

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=mpc_rl
```

Before doing this, make sure:

- `models/actor.onnx` is a real exported model
- `models/normalization.json` matches training normalization
- pure MPC has already tracked safely in SITL

## 8. Fast Failure Checks

If the node keeps falling back to hover:

- check `/mavros/local_position/odom` frequency
- check that timestamps are updating
- check `fallback_reason` in `/navrl/debug/controller`

If the node runs but Offboard is not accepted:

- make sure MAVROS is connected
- verify setpoint prestream happened before mode switch
- verify PX4 Offboard conditions in SITL

If observation looks wrong:

- run `rosrun navrl_real_ros1 sanity_check_obs.py`
- inspect `ObservationDebug.state`
- compare state order with the training definition in `src/observation/obs_builder.py`

## 9. Recommended Test Order

1. `offboard_hover`
2. `pure_mpc`
3. `mpc_rl` with ONNX model
4. only then move toward real-hardware bring-up
