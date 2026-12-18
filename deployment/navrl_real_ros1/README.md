# navrl_real_ros1

ROS1 + MAVROS + PX4 deployment scaffold for the NavRL project.

This package is a deployment-side rewrite of the current simulation training stack.
It keeps the high-level design of:

- RL actor: observation -> 7D `cost_params`
- MPC core: wall-risk aware adaptive target shaping and preview setpoint generation
- PX4 Offboard interface: high-level setpoints only, no direct motor commands

The first version is intentionally conservative:

- `offboard_hover`: safe hover mode
- `pure_mpc`: MPC only, RL disabled
- `mpc_rl`: MPC + RL cost-parameter adaptation

Safety rules:

- RL is never assumed valid by default.
- Any inference failure, stale observation, or invalid setpoint falls back to `pure_mpc`.
- PX4 Offboard is driven through high-level MAVROS setpoints only.

## Layout

```text
navrl_real_ros1/
├─ README.md
├─ requirements.txt
├─ package.xml
├─ CMakeLists.txt
├─ configs/
├─ launch/
├─ models/
├─ scripts/                  ROS and command-line entry points
├─ src/
│  ├─ controller_node.py     Controller loop
│  ├─ policy_runtime.py      ONNX policy inference
│  ├─ control/              MPC, mode manager, safety and attitude setpoints
│  ├─ observation/          Wall distance and policy observations
│  └─ ros_interface/        ROS state input and MAVROS setpoint output
└─ msg/
```

## Mapping From Training Project

- `training/scripts/control/batch_mpc.py` -> `src/control/mpc_core.py`
- `training/scripts/simulation/navigation_env.py` -> `src/observation/obs_builder.py`, `src/observation/wall_distance_estimator.py`, `src/controller_node.py`
- `training/scripts/learning/ppo.py` -> `src/policy_runtime.py`, `scripts/export_actor_onnx.py`

For the deployment-side RL integration path, see `docs/rl_mpc_dataflow.md`.
For a Chinese explanation of training vs deployment responsibilities, see `docs/training_to_deployment_zh.md`.

## Current Status

This package now includes:

- ROS package metadata
- launch files for hover, pure MPC, and SITL offboard bring-up
- deployment configs
- message definitions
- module skeletons with conservative fallback logic
- a usable pure-MPC control loop scaffold with debug-topic publishing
- placeholder model files for ONNX deployment wiring

It does not yet provide a fully flight-tested controller. The current emphasis is to get `offboard_hover` and `pure_mpc` structurally sound before enabling RL on a real vehicle.

## SITL Bring-Up

Recommended progression:

1. Build and source your catkin workspace.
2. Start PX4 SITL and MAVROS.
3. Run `rosrun navrl_real_ros1 preflight_check.py --topics $(rospack find navrl_real_ros1)/configs/topics.yaml`.
4. Launch this package in `offboard_hover` first.
5. Confirm debug topics update and Offboard prestream is stable.
6. Switch to `pure_mpc` only after hover is behaving correctly.
7. Enable `mpc_rl` only after pure MPC is stable.

Detailed step-by-step notes live in `docs/sitl_bringup.md`.
For a short operator-style checklist, use `docs/catkin_sitl_quickstart.md`.
For common bring-up failures, use `docs/troubleshooting.md`.

Example launch sequence:

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover
roslaunch navrl_real_ros1 pure_mpc.launch
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=mpc_rl
```

If you want the node to request Offboard mode and arm automatically in SITL:

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover auto_request_offboard:=true auto_arm:=true
```

If `/scan` is not available yet and you only want to verify hover bring-up, use:

```bash
rosrun navrl_real_ros1 preflight_check.py --topics $(rospack find navrl_real_ros1)/configs/topics.yaml --allow-missing-scan
```

## Useful Debug Topics

- `/navrl/debug/observation`
- `/navrl/debug/controller`
- `/navrl/debug/wall_metrics`

These are published by `controller_node.py` and are intended to make SITL bring-up less opaque. They let you inspect:

- the 14D state vector in training order
- the current wall-distance estimate
- `safe_bias_y`, `speed_scale`, `risk_score`
- the current preview setpoint sent to PX4
- fallback reasons when safety logic overrides the requested mode

## Python Dependencies

`requirements.txt` only lists non-ROS Python packages. ROS dependencies such as `rospy`, `sensor_msgs`, `nav_msgs`, and `mavros_msgs` are expected to come from the ROS1 installation.
