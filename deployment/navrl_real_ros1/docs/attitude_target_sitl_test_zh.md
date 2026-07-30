# AttitudeTarget 版本 SITL 测试手册

这份文档用于当前 `navrl_real_ros1` 从 `PositionTarget` 迁移到 `AttitudeTarget` 后的 SITL 测试。

目标不是一次把所有模式都跑通，而是按最稳的顺序，先确认：

- 新消息是否编译成功
- 新接口是否真的在发
- MAVROS / PX4 是否接受姿态 setpoint
- `offboard_hover` 是否稳定
- `pure_mpc` 是否能小速度前飞
- `mpc_rl` 是否能在此基础上正常工作

建议严格按本文顺序执行，不要直接跳到 `pure_mpc` 或 `mpc_rl`。

## 1. 测试前必须知道的变化

当前版本和之前最大的区别是：

- 以前发送的是 `/mavros/setpoint_raw/local`
- 现在发送的是 `/mavros/setpoint_raw/attitude`

也就是说，部署链路已经从：

```text
preview_pos / preview_vel / yaw
  -> PositionTarget
```

变成了：

```text
accel_cmd / target_yaw
  -> 姿态 + 推力转换
  -> AttitudeTarget
```

因此这次测试的重点接口也发生了变化。

## 2. 测试目标

这轮 SITL 测试主要回答 6 个问题：

1. 新增的 `ControllerDebug` 字段是否已经编译出来？
2. `/mavros/setpoint_raw/attitude` 是否存在并持续发布？
3. MAVROS thrust scaling 是否已配置，否则 thrust 是否会被忽略？
4. `offboard_hover` 模式下，姿态和推力是否合理？
5. `pure_mpc` 模式下，小速度跟踪是否稳定？
6. `mpc_rl` 模式下，RL 输出是否真实进入控制，而不是一直 fallback？

## 3. 必测接口清单

### 3.1 输入接口

- `/mavros/state`
- `/mavros/local_position/odom`
- `/mavros/imu/data`
- `/scan`，如果要测墙面逻辑

### 3.2 输出接口

- `/mavros/setpoint_raw/attitude`
- `/navrl/debug/controller`
- `/navrl/debug/observation`
- `/navrl/debug/wall_metrics`

### 3.3 服务接口

- `/mavros/set_mode`
- `/mavros/cmd/arming`

## 4. 第一步：重新编译并确认消息类型

因为这次改了 `ControllerDebug.msg`，所以必须先重新编译 catkin 工作空间。

### 4.1 编译

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

### 4.2 检查消息

```bash
rosmsg show navrl_real_ros1/ControllerDebug
```

### 4.3 通过标准

输出里至少应该包含这些新字段：

- `geometry_msgs/Quaternion desired_quat`
- `float32 thrust_cmd`
- `float32 command_tilt_rad`

如果看不到这些字段，说明你测试的还是旧消息，先不要继续往下跑。

## 5. 第二步：启动 PX4 SITL + MAVROS 后先跑 preflight

先启动你自己的 PX4 SITL 和 MAVROS。

然后运行：

```bash
rosrun navrl_real_ros1 preflight_check.py \
  --topics $(rospack find navrl_real_ros1)/configs/topics.yaml \
  --allow-missing-scan
```

### 5.1 这一阶段要确认

- `/mavros/state`
- `/mavros/local_position/odom`
- `/mavros/imu/data`
- `/mavros/set_mode`
- `/mavros/cmd/arming`

### 5.2 通过标准

`preflight_check.py` 输出 `checks passed.` 才能继续。

## 6. 第三步：检查新输出接口是否真的存在

这一步是为了确认当前控制器真的已经切到姿态接口。

### 6.1 查看 setpoint 相关 topic

```bash
rostopic list | grep setpoint_raw
```

### 6.2 查看姿态 topic 详情

```bash
rostopic info /mavros/setpoint_raw/attitude
```

### 6.3 通过标准

必须看到：

- `/mavros/setpoint_raw/attitude`
- 类型为 `mavros_msgs/AttitudeTarget`

如果只有 `/mavros/setpoint_raw/local` 而没有姿态 topic，说明新链路没有真正接上。

## 7. 第四步：检查 MAVROS thrust scaling

这是当前最容易漏掉的配置。

如果 `thrust_scaling` 没配，即使姿态 topic 在发，推力也可能不会按预期进入 PX4。

### 7.1 查看参数是否存在

```bash
rosparam list | grep thrust_scaling
```

### 7.2 查看参数值

例如：

```bash
rosparam get /mavros/setpoint_raw/thrust_scaling
```

### 7.3 通过标准

- 能确认 `thrust_scaling` 存在
- 能读到一个明确值

如果没有这项配置，建议先停下来补配置，不要继续测飞行行为。

## 8. 第五步：只测 `offboard_hover`

第一轮不要测 tracking，不要测 RL，只测 hover。

### 8.1 启动

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover
```

### 8.2 观察姿态输出频率

```bash
rostopic hz /mavros/setpoint_raw/attitude
```

### 8.3 查看 controller debug

```bash
rostopic echo /navrl/debug/controller -n 3
```

### 8.4 查看 PX4 状态

```bash
rostopic echo /mavros/state -n 3
```

### 8.5 重点观察字段

看 `/navrl/debug/controller`：

- `desired_quat`
- `thrust_cmd`
- `command_tilt_rad`
- `fallback_reason`

### 8.6 通过标准

#### 姿态

- `desired_quat` 基本接近水平姿态
- `command_tilt_rad` 接近 0

#### 推力

- `thrust_cmd` 稳定在 hover 附近
- 不应该长期打到上限或下限

#### 模式

- `fallback_reason` 为空或能解释
- `/mavros/state` 中连接和模式状态合理

如果在 hover 下 `desired_quat` 大幅跳变，或者 `thrust_cmd` 一直打满，这一轮先不要继续。

## 9. 第六步：做最小方向正确性测试

这一轮是专门防止姿态符号、坐标系方向和 ENU/NED 转换搞反。

### 9.1 要观察的接口

```bash
rostopic echo /navrl/debug/controller
rostopic echo /mavros/local_position/odom
```

### 9.2 重点检查

当控制器尝试前向运动时：

- 姿态是否表现为合理前倾
- 实际运动方向是否与期望方向一致

当控制器尝试侧向修正时：

- 姿态是否朝正确方向倾斜
- 实际 `y` 方向响应是否和期望一致

### 9.3 通过标准

只要出现下面任意一种现象，都先停：

- 期望前飞但机体明显后仰
- 期望向左修正却向右偏
- `command_tilt_rad` 明显变大，但实际运动方向完全相反

这类问题通常不是调参数能解决的，而是姿态构造或坐标系方向错误。

## 10. 第七步：再测 `pure_mpc`

hover 没问题以后，再开始测 `pure_mpc`。

### 10.1 启动

```bash
roslaunch navrl_real_ros1 pure_mpc.launch
```

### 10.2 观察控制器 debug

```bash
rostopic echo /navrl/debug/controller -n 5
```

### 10.3 观察观测和墙距

```bash
rostopic echo /navrl/debug/observation -n 1
rostopic echo /navrl/debug/wall_metrics -n 1
```

### 10.4 重点看什么

#### 推力相关

- `thrust_cmd` 是否经常顶到 `min_thrust` 或 `max_thrust`

#### 姿态相关

- `command_tilt_rad` 是否经常接近 `max_tilt_rad`

#### 风险和保守性

- `safe_bias_y`
- `speed_scale`
- `risk_score`

#### 现象

- 前飞时是否明显掉高
- 小幅前进是否平稳
- 是否有明显振荡

### 10.5 通过标准

- 小速度前飞稳定
- 没有明显掉高
- 推力和倾角不持续饱和
- debug 里的风险相关量变化可解释

## 11. 第八步：最后再测 `mpc_rl`

只有 `pure_mpc` 稳了，才有意义测 `mpc_rl`。

### 11.1 启动

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=mpc_rl
```

### 11.2 查看 controller debug

```bash
rostopic echo /navrl/debug/controller -n 5
```

### 11.3 重点检查

- `cost_params` 是否不是全零
- `fallback_reason` 是否频繁变成 `rl_invalid`
- RL 开启后姿态和推力是否明显比 `pure_mpc` 更激进
- `speed_scale` 是否合理变化

### 11.4 通过标准

- `cost_params` 能正常更新
- 不频繁 fallback
- RL 开启后行为有变化但不过猛

## 12. 测试顺序总结

请按下面顺序执行：

1. 重新编译消息
2. 跑 preflight
3. 确认 `/mavros/setpoint_raw/attitude`
4. 检查 `thrust_scaling`
5. 只测 `offboard_hover`
6. 做最小方向正确性检查
7. 测 `pure_mpc`
8. 最后测 `mpc_rl`

不要跳步。

## 13. 建议记录的观测项

每轮测试建议至少记录这些值：

- `desired_quat`
- `thrust_cmd`
- `command_tilt_rad`
- `fallback_reason`
- `safe_bias_y`
- `speed_scale`
- `risk_score`

这样后面一旦出现：

- 姿态方向反了
- 推力不够
- 前飞掉高
- RL 太激进

你能快速定位问题是在：

- 姿态构造层
- thrust 标定层
- MPC 参数层
- RL 调参层

## 14. 当前阶段的通过门槛

这轮 SITL 不要求一次做到“性能很好”，只要求先满足下面这些最低标准：

### 最低通过标准

- 新消息字段存在
- AttitudeTarget topic 正常发布
- thrust scaling 已确认
- `offboard_hover` 能稳定
- 姿态方向正确
- `pure_mpc` 小速度前飞不明显掉高

只要这些成立，后面才值得继续做：

- `hover_thrust` 标定
- `max_tilt_rad` 调整
- 推力映射优化
- `mpc_rl` 联调

## 15. 一句话总结

最短的测试思路就是：

```text
先确认接口和消息通了，
再确认 hover 稳了，
再确认姿态方向没反，
最后才去看 pure_mpc 和 mpc_rl 的性能。
```
