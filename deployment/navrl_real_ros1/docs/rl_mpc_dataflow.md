# RL-MPC-PX4 Data Flow

This note explains how RL is inserted into the deployment controller.

The most important point is:

**RL does not directly control motors or PX4 attitude loops.**
It only outputs a 7D adaptive parameter vector that modifies the MPC layer.

## 1. Runtime Flow

```text
ROS topics
  ├─ /mavros/local_position/odom
  ├─ /mavros/imu/data
  ├─ /scan (optional first-pass wall sensing)
  └─ /mavros/state
        │
        ▼
StateBridge + WallDistanceEstimator
        │
        ▼
ObservationBuilder
  ├─ state: 14D
  └─ lidar: (1, vbeams, hbeams)
        │
        ├─ pure_mpc mode: skip RL
        └─ mpc_rl mode: run ONNX actor
                  │
                  ▼
PolicyRuntime
  └─ cost_params[7]
        │
        ▼
MPCController
  ├─ adapt Q/R
  ├─ generate safe_bias_y
  ├─ generate speed_scale
  └─ compute preview_pos / preview_vel / accel_cmd
        │
        ▼
SafetyFilter
        │
        ▼
OffboardSender
  └─ mavros_msgs/PositionTarget
        │
        ▼
PX4 Offboard
```

## 2. RL Input

RL input is built in [obs_builder.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/obs_builder.py).

It has two parts.

### 2.1 Low-Dimensional State

The state is 14D and follows the training-side order exactly:

1. `rpos_unit_g_x`
2. `rpos_unit_g_y`
3. `rpos_unit_g_z`
4. `distance_2d`
5. `distance_z`
6. `vel_g_x`
7. `vel_g_y`
8. `vel_g_z`
9. `dist_left`
10. `dist_right`
11. `e_center`
12. `d_margin`
13. `current_speed`
14. `risk_score`

Meaning:

- `rpos_unit_g_*`: normalized relative position to reference in the local trajectory frame
- `vel_g_*`: velocity in the same local trajectory frame
- `dist_left/right`: current wall distance
- `e_center`: signed center offset
- `d_margin`: remaining safety margin to wall collision boundary
- `current_speed`: horizontal speed
- `risk_score`: wall-risk score derived from wall distance and speed

### 2.2 Lidar Tensor

The lidar part is shaped as:

```text
(1, lidar_vbeams, lidar_hbeams)
```

If no valid lidar is available, a filled default tensor is used.

## 3. RL Output

RL output is produced by [policy_runtime.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/policy_runtime.py).

It is a 7D vector:

1. `cost_delta_q_y`
2. `cost_delta_q_v`
3. `cost_delta_r_u`
4. `cost_w_left`
5. `cost_w_right`
6. `cost_w_emergency`
7. `cost_w_speed`

This vector is called `cost_params`.

Important:

- it is clipped by `action_limit`
- it is step-limited by `max_action_delta`
- it is low-pass filtered
- if ONNX runtime is unavailable, model file is missing, or inference times out, the action becomes all zeros

So deployment RL is intentionally conservative.

## 4. How RL Changes MPC

This happens in [mpc_core.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/mpc_core.py).

RL affects MPC in three ways.

### 4.1 Cost Adaptation

The first three action dimensions scale MPC weights:

- `cost_delta_q_y` changes lateral position penalty
- `cost_delta_q_v` changes velocity penalty
- `cost_delta_r_u` changes control effort penalty

This changes how aggressively MPC reacts to lateral errors, velocity errors, and control effort.

### 4.2 Emergency Lateral Bias

The next three wall-related dimensions contribute to:

- `left_weight`
- `right_weight`
- `emergency_weight`

These are used to compute:

```text
safe_bias_y
```

This does not directly command a lateral force.
Instead, it shifts the lateral component of the MPC target.

So RL can tell MPC:

- push the target slightly away from the more dangerous wall
- only do that more strongly in asymmetric near-wall situations

### 4.3 Risk-Dependent Speed Reduction

The last action dimension `cost_w_speed` affects:

```text
speed_scale
```

That scale reduces:

- `dynamic_max_speed_xy`
- `dynamic_max_acc_xy`

So RL can tell MPC:

- slow down when wall risk is high
- remain less conservative when risk is low

## 5. What MPC Outputs

After adaptation, MPC outputs:

- `adapted_target_pos`
- `adapted_target_vel`
- `accel_cmd`
- `preview_pos`
- `preview_vel`
- `safe_bias_y`
- `speed_scale`
- `risk_score`
- `dynamic_max_speed_xy`
- `dynamic_max_acc_xy`
- `target_yaw`

These are still high-level control outputs.

There is no motor mixing here.

## 6. What Is Sent To PX4

The final sending is done in [offboard_sender.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/offboard_sender.py).

The node publishes `mavros_msgs/PositionTarget` with:

- `position = preview_pos`
- `velocity = preview_vel`
- `acceleration_or_force = accel_cmd`
- `yaw = target_yaw`

So PX4 still owns the lower-level stabilization loops.

## 7. Mode Differences

### `offboard_hover`

- RL disabled
- MPC tracking disabled
- sends safe hover setpoint only

### `pure_mpc`

- RL disabled
- MPC active
- `cost_params = None`
- controller uses nominal MPC parameters only

### `mpc_rl`

- RL enabled
- MPC active
- RL outputs `cost_params`
- MPC uses those parameters to adapt weights, bias, and speed limits

## 8. Short Summary

The cleanest summary is:

```text
RL decides how MPC should behave.
MPC decides what high-level setpoint PX4 should track.
PX4 decides how the vehicle actually executes that setpoint.
```

So this project uses RL as an adaptive supervisory layer, not as a direct actuator controller.
