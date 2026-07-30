# Troubleshooting

This file is the quick reference for the failures we are most likely to hit during bring-up.

## `rospack find navrl_real_ros1` Fails

Likely cause:

- the workspace is not sourced
- the package is not linked into `~/catkin_ws/src`
- the workspace has not been rebuilt after adding the package

Try:

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
rospack find navrl_real_ros1
```

## Message Types Are Missing

Symptom:

- `rosmsg show navrl_real_ros1/ObservationDebug` fails
- launch starts but message imports fail

Likely cause:

- `message_generation` ran before the package was rebuilt

Try:

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
rosmsg show navrl_real_ros1/ObservationDebug
```

## `preflight_check.py` Says ROS Master Is Not Reachable

Likely cause:

- `roscore` is not running
- the terminal does not have the correct ROS environment

Try:

```bash
echo $ROS_MASTER_URI
rosnode list
```

## `preflight_check.py` Reports Missing MAVROS Topics

Most important topics:

- `/mavros/state`
- `/mavros/local_position/odom`
- `/mavros/imu/data`

Likely cause:

- MAVROS is not started
- PX4 SITL is not connected to MAVROS
- topic names differ from `configs/topics.yaml`

Try:

```bash
rostopic list | grep mavros
rostopic hz /mavros/local_position/odom
```

If your MAVROS topic layout is different, update [topics.yaml](/home/pc/NavRL/isaac-training/navrl_real_ros1/configs/topics.yaml).

For the Mid-360 real-drone setup, [real_offboard.launch](/home/pc/NavRL/isaac-training/navrl_real_ros1/launch/real_offboard.launch) now defaults to [topics_mid360.yaml](/home/pc/NavRL/isaac-training/navrl_real_ros1/configs/topics_mid360.yaml).

## Offboard Is Not Accepted

Likely cause:

- setpoints were not streamed before requesting Offboard
- MAVROS is connected, but PX4 Offboard conditions are not satisfied

What to check:

- `auto_request_offboard`
- `offboard_prestream_count`
- `/mavros/state`

Useful commands:

```bash
rostopic echo /mavros/state -n 1
rostopic hz /mavros/setpoint_raw/local
```

## Real Drone Lifts Then Shoots Sideways

Likely cause:

- `real_offboard.launch` was started in a tracking mode instead of pure hover
- the controller is publishing `AttitudeTarget`, but PX4/MAVROS interprets attitude or thrust differently than expected
- `hover_thrust` or `/mavros/setpoint_raw/thrust_scaling` is badly mismatched, so a small tilt becomes a large lateral acceleration

Most important check first:

- [real_offboard.launch](/home/pc/NavRL/isaac-training/navrl_real_ros1/launch/real_offboard.launch) should start in `offboard_hover`
- `pure_mpc` and `mpc_rl` are not station-hold modes in this repo; once takeoff hold is released they will start tracking a forward reference

What to inspect:

```bash
rostopic echo /mavros/state -n 3
rostopic echo /navrl/debug/controller -n 5
rostopic echo /mavros/setpoint_raw/attitude -n 5
rosparam get /mavros/setpoint_raw/thrust_scaling
```

Look closely at:

- `mode`
- `target_yaw`
- `command_tilt_rad`
- `thrust_cmd`
- whether `desired_quat` is close to level during `offboard_hover`

Interpretation:

- if `mode` is `pure_mpc` or `mpc_rl`, the vehicle is expected to move after takeoff and this is not a hover test
- if `mode` is `offboard_hover` but `command_tilt_rad` is already large, the command generation side is wrong
- if `mode` is `offboard_hover`, `command_tilt_rad` is near zero, but the aircraft still tilts or slides hard, the problem is likely in the MAVROS/PX4 attitude/thrust interface or vehicle-side calibration rather than MPC

## The Node Keeps Falling Back to Hover

Likely cause:

- stale observation timestamps
- invalid odometry
- policy inference failure in `mpc_rl`
- safety filter rejection

What to inspect:

```bash
rostopic echo /navrl/debug/controller -n 5
rostopic echo /navrl/debug/observation -n 1
```

Look closely at:

- `fallback_reason`
- `risk_score`
- `preview_pos`
- `state`
- `external_goal_active`
- `active_goal_pos`

## Observation Looks Wrong

Likely cause:

- state order mismatch
- lidar shape mismatch
- wall distances not being estimated

Try:

```bash
rosrun navrl_real_ros1 sanity_check_obs.py
rostopic echo /navrl/debug/observation -n 1
```

State ordering is defined in [obs_builder.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/obs_builder.py).

## Mid-360 Has Pointcloud But No `/scan`

Likely cause:

- the `pointcloud_to_laserscan` node is not installed
- `real_offboard.launch` was started with `enable_pointcloud_to_scan:=false`
- `/cloud_registered_body` is not publishing or is in an unexpected frame
- the height slice is too narrow for your mounting position

Try:

```bash
rostopic hz /cloud_registered_body
rostopic echo /scan -n 1
roslaunch navrl_real_ros1 real_offboard.launch
```

If `/scan` is still empty, widen the height band:

```bash
roslaunch navrl_real_ros1 real_offboard.launch scan_min_height:=-0.30 scan_max_height:=0.30
```

## Dynamic Goal Is Not Used

The controller listens on:

- `/navrl/goal`

The expected message type is:

- `geometry_msgs/PoseStamped`

Try:

```bash
rostopic info /navrl/goal
rostopic pub -1 /navrl/goal geometry_msgs/PoseStamped "{header: {frame_id: 'map'}, pose: {position: {x: 5.0, y: 0.0, z: 1.5}, orientation: {w: 1.0}}}"
rostopic echo /navrl/debug/controller -n 5
```

If `preview_pos` does not move toward the requested goal, check that `pure_mpc` or `mpc_rl` is active.
After changing message fields, rebuild and source the catkin workspace before testing:

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

## `mpc_rl` Starts But RL Seems Inactive

Likely cause:

- `models/actor.onnx` is still a placeholder
- normalization does not match training
- node has fallen back to `pure_mpc`

What to inspect:

```bash
rostopic echo /navrl/debug/controller -n 5
```

Check:

- `mode`
- `rl_enabled`
- `cost_params`
- `fallback_reason`

## Good Minimal Validation Flow

1. Confirm `rospack find navrl_real_ros1`
2. Confirm `rosmsg show navrl_real_ros1/ObservationDebug`
3. Run `preflight_check.py`
4. Launch `offboard_hover`
5. Inspect debug topics
6. Move to `pure_mpc`
7. Move to `mpc_rl`
