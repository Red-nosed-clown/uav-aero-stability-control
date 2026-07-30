# 实机数据采集操作手册

这份文档给当前 `navrl_real_ros1` 的实机数据采集使用。

目标不是一次把所有实验都采全，而是先用一套稳定、可复现、便于后处理的方式，把第一轮可用数据采起来。

当前文档默认基于下面这套仓库配置：

- 使用 `real_offboard.launch`
- 使用 `configs/deploy_real.yaml`
- 使用 `configs/topics_mid360.yaml`
- 使用 `configs/logger_real.yaml`
- `battery` 日志已关闭
- `cmd_topic` 已打开，指向 `/navrl/debug/controller`
- `rosbag_topics` 已显式固定，不再自动录所有 topic

## 1. 现在这套 logger 会采什么

当前默认采集这些 topic：

- `/mavros/imu/data`
- `/mavros/local_position/pose`
- `/mavros/local_position/velocity_local`
- `/scan`
- `/navrl/debug/controller`
- `/navrl/debug/wall_metrics`
- `/mavros/state`
- `/navrl/logger/event`
- `/navrl/logger/environment`

其中：

- `/scan` 用来保留原始墙面观测
- `/navrl/debug/wall_metrics` 用来记录处理后的左右墙距离
- `/navrl/debug/controller` 同时提供参考轨迹、nominal 加速度、推力命令等调试量

注意：

- 当前 `battery` 已不采
- CSV 结构里仍然保留 `battery_v / battery_i` 列，但会是空值

## 2. 采集前要先确认什么

正式采集前，至少先确认下面几个 topic 都是正常的：

```bash
rostopic echo -n 1 /scan
rostopic echo -n 1 /navrl/debug/controller
rostopic echo -n 1 /navrl/debug/wall_metrics
rostopic echo -n 1 /mavros/local_position/odom
rostopic echo -n 1 /mavros/imu/data
```

你希望看到的是：

- `/scan` 不是整圈 `inf`
- `/navrl/debug/controller` 在持续更新
- `/navrl/debug/wall_metrics` 的左右墙距离是有限值
- 位姿和 IMU 都在正常刷新

如果这一步没通过，不要急着开 logger。

## 3. 最推荐的启动方式

更推荐把 logger 单独放在一个终端里启动。

原因：

- 标签覆盖更灵活
- 出问题时更容易区分是控制器问题还是 logger 问题
- 可以在不重启控制器的情况下单独停/开日志

### 3.1 终端 1：启动你的飞控、MAVROS、雷达和点云链路

这一部分按你自己的现有流程启动。

### 3.2 终端 2：启动控制器

建议先从最稳的模式开始：

```bash
source ~/catkin_ws/devel/setup.bash

roslaunch navrl_real_ros1 real_offboard.launch \
  mode:=offboard_hover
```

如果已经确认 `offboard_hover` 稳，再切到：

```bash
roslaunch navrl_real_ros1 real_offboard.launch \
  mode:=pure_mpc
```

### 3.3 终端 3：启动 logger

```bash
source ~/catkin_ws/devel/setup.bash

rosrun navrl_real_ros1 start_logging.sh \
  $(rospack find navrl_real_ros1)/configs/logger_real.yaml \
  --exp-id exp001 \
  --speed-level low \
  --trajectory-type centerline \
  --segment-id hover \
  --comment "mid360 first real-flight run"
```

这条命令会自动使用当前 logger 配置，并开始写：

- `~/navrl_real_logs/csv/<run>.raw.csv`
- `~/navrl_real_logs/rosbag/<run>.bag`
- `~/navrl_real_logs/meta/<run>.yaml`

## 4. 如果想和控制器一起启动 logger

也可以直接在 `real_offboard.launch` 里把 logger 带起来：

```bash
roslaunch navrl_real_ros1 real_offboard.launch \
  mode:=offboard_hover \
  enable_logger:=true \
  logger_run_tag:=exp001_hover
```

这种方式更省事，但灵活性不如单独启动脚本高。

如果你要频繁改标签、换实验编号、单独停日志，更推荐上一节的独立 logger 方式。

## 5. 第一次实机采集建议顺序

不要一上来就采复杂工况。

建议按下面顺序：

1. 先采 `offboard_hover`
2. 再采 `pure_mpc` 低速直线
3. 再采靠墙通行
4. 再采不同风扰或不同速度级别

### 5.1 第一段：悬停数据

适合先验证：

- 时间戳是否正常
- IMU 和位姿是否同步
- logger 是否真的在写文件

启动 logger 后，先采一小段稳定悬停。

建议标签：

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=hover_start,segment_id=hover'" -1
```

### 5.2 第二段：低速直线数据

这一步主要采：

- 参考轨迹
- 位姿/速度跟踪
- nominal 加速度
- 推力命令

建议标签：

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=centerline_start,segment_id=centerline'" -1

rostopic pub /navrl/logger/environment std_msgs/String \
  "data: 'wind_level=calm,door_state=closed,trajectory_type=centerline'" -1
```

### 5.3 第三段：靠墙数据

这一步主要采：

- `/scan`
- 左右墙距离
- 风险和速度收缩行为
- 命令与实际响应差异

建议分别给左墙和右墙段打标签：

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=left_wall_start,segment_id=left_wall'" -1

rostopic pub /navrl/logger/environment std_msgs/String \
  "data: 'wind_level=calm,door_state=closed,trajectory_type=left_wall'" -1
```

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=right_wall_start,segment_id=right_wall'" -1

rostopic pub /navrl/logger/environment std_msgs/String \
  "data: 'wind_level=calm,door_state=closed,trajectory_type=right_wall'" -1
```

### 5.4 第四段：异常或人工接管

如果中间出现人工接管、避险、明显失控、传感器异常，也建议明确打标签：

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=manual_takeover,segment_id=invalid,comment=pilot override'" -1
```

这会让你后处理时更容易把无效片段剔掉。

## 6. 当前 `cmd_topic` 对你有什么用

你已经启用了：

- `cmd_topic: /navrl/debug/controller`

所以 logger 会尝试记录这些命令相关量：

- `thrust_cmd`
- `roll_cmd`
- `pitch_cmd`
- `yaw_cmd`
- `wx_cmd`
- `wy_cmd`
- `wz_cmd`

当前最稳会有数据的是：

- `thrust_cmd`

这对后面分析很有帮助：

- 看推力命令和垂向响应的关系
- 看命令与真实响应之间的延迟
- 看不同工况下命令是否出现饱和或明显变化

## 7. 当前 `rosbag_topics` 对你有什么用

你已经启用了显式白名单，所以 bag 里只会录这些核心 topic，而不会把所有已订阅内容全都打包进去。

这样做的好处是：

- 每次采集内容一致
- bag 更小
- 回放更快
- 后处理更稳定
- 不会把你已经关闭的 `battery` 又混进去

## 8. 采集结束后怎么处理

logger 结束时直接在 logger 终端按 `Ctrl+C` 即可。

结束后先找出本次 run 的原始 CSV：

```bash
ls ~/navrl_real_logs/csv
```

然后做导出：

```bash
rosrun navrl_real_ros1 export_identification_csv.py \
  --raw-csv ~/navrl_real_logs/csv/<run>.raw.csv
```

再做质量检查：

```bash
rosrun navrl_real_ros1 check_log_quality.py \
  --csv ~/navrl_real_logs/csv/<run>.id.csv \
  --strict
```

如果 `check_log_quality.py` 没过，不要马上继续批量采集，先回头修：

- 丢 topic
- 标签不清楚
- `/scan` 无效
- 墙距异常
- 控制器 debug 不完整

## 9. 第一轮采集最建议关注哪些字段

如果你是为了做第一轮有效残差辨识，而不是马上做完整底层物理辨识，最建议优先看：

- `x / y / z`
- `vx / vy / vz`
- `roll / pitch / yaw`
- `wx / wy / wz`
- `ax_imu / ay_imu / az_imu`
- `x_ref / y_ref / z_ref`
- `vx_ref / vy_ref / vz_ref`
- `ax_nom / ay_nom / az_nom`
- `thrust_cmd`
- `d_L_center / d_R_center`
- `d_min`
- `trajectory_type`
- `event_code`

## 10. 一份最小可用采集模板

下面是一套你可以直接照着跑的最小模板。

### 10.1 启动控制器

```bash
source ~/catkin_ws/devel/setup.bash

roslaunch navrl_real_ros1 real_offboard.launch \
  mode:=offboard_hover
```

### 10.2 启动 logger

```bash
source ~/catkin_ws/devel/setup.bash

rosrun navrl_real_ros1 start_logging.sh \
  $(rospack find navrl_real_ros1)/configs/logger_real.yaml \
  --exp-id exp001 \
  --speed-level low \
  --trajectory-type centerline \
  --segment-id hover \
  --comment "first real hover"
```

### 10.3 打开始标签

```bash
rostopic pub /navrl/logger/event std_msgs/String \
  "data: 'event_code=hover_start,segment_id=hover'" -1
```

### 10.4 采完结束 logger

在 logger 终端按：

```bash
Ctrl+C
```

### 10.5 导出和检查

```bash
rosrun navrl_real_ros1 export_identification_csv.py \
  --raw-csv ~/navrl_real_logs/csv/<run>.raw.csv

rosrun navrl_real_ros1 check_log_quality.py \
  --csv ~/navrl_real_logs/csv/<run>.id.csv \
  --strict
```

## 11. 当前阶段最实用的建议

当前最重要的不是一次采很多，而是先保证每一条数据都：

- topic 完整
- 标签清楚
- `/scan` 可用
- 墙距合理
- 控制器 debug 可解释

只要这几点成立，你后面再做：

- near-wall 残差分析
- 风扰建模
- 命令到响应的延迟估计
- real-to-sim 回标

都会轻松很多。

## 12. 当前版本控制链输出说明

这一节专门回答一个很容易混淆的问题：

```text
现在的 MPC 到底输出什么？
最终发给 PX4 的又是什么？
```

当前版本里，这两层已经不是一回事。

### 12.1 总体流程图

```text
状态输入
  /mavros/local_position/odom
  /mavros/imu/data
  /scan
        |
        v
StateBridge + WallDistanceEstimator
        |
        v
ObservationBuilder
        |
        +--> pure_mpc: 不走 RL
        |
        +--> mpc_rl: RL 输出 cost_params
                    |
                    v
               MPCController
                    |
                    v
           高层控制输出（不是电机命令）
           - adapted_target_pos
           - adapted_target_vel
           - accel_cmd
           - preview_pos
           - preview_vel
           - target_yaw
           - safe_bias_y
           - speed_scale
           - risk_score
                    |
                    v
               SafetyFilter
                    |
                    v
         AttitudeSetpointBuilder
         - desired_quat
         - thrust_cmd
         - command_tilt_rad
                    |
                    v
              OffboardSender
                    |
                    v
     /mavros/setpoint_raw/attitude
     mavros_msgs/AttitudeTarget
                    |
                    v
                   PX4
```

### 12.2 MPC 本体直接输出什么

MPC 本体输出的是一组高层控制量，不是电机转速，也不是最终 MAVROS 姿态消息。

最关键的是：

- `accel_cmd`
- `preview_pos`
- `preview_vel`
- `target_yaw`

另外还会带一些风险相关的调节量：

- `safe_bias_y`
- `speed_scale`
- `risk_score`
- `dynamic_max_speed_xy`
- `dynamic_max_acc_xy`

你可以把这一步理解成：

```text
MPC 先决定“现在应该往哪加速、短时应该往哪里预瞄、应该朝哪个 yaw 飞”
```

### 12.3 最终发给 PX4 的是什么

当前版本最终发给 PX4 的不是 `PositionTarget`，而是：

- `desired_quat`
- `thrust_cmd`

消息类型是：

- `mavros_msgs/AttitudeTarget`

也就是说，链路已经变成：

```text
accel_cmd + target_yaw
  -> 姿态/推力转换
  -> desired_quat + thrust_cmd
  -> PX4
```

### 12.4 `/navrl/debug/controller` 里能看到哪一层

当前 debug topic 里同时保留了这两层量，所以它对采集和后处理很有用。

你在 `/navrl/debug/controller` 里可以重点看：

- `preview_pos`
- `preview_vel`
- `accel_cmd`
- `desired_quat`
- `thrust_cmd`
- `command_tilt_rad`
- `fallback_reason`

可以这样理解：

- `preview_pos / preview_vel / accel_cmd` 更接近 MPC 本体输出
- `desired_quat / thrust_cmd` 更接近最终发给 PX4 的控制量

### 12.5 这对数据采集有什么意义

这意味着你采到的数据天然分成三层：

1. 状态与感知层  
   例如 `x/y/z`、`vx/vy/vz`、`IMU`、`/scan`、墙距

2. 高层控制层  
   例如 `x_ref/y_ref/z_ref`、`vx_ref/vy_ref/vz_ref`、`ax_nom/ay_nom/az_nom`

3. 姿态/推力执行层  
   例如 `thrust_cmd`，以及后续可继续扩展的姿态命令相关量

所以你后面做分析时，可以分开看：

- “高层输出 -> 姿态/推力命令”
- “参考轨迹 -> MPC 高层输出”
- “姿态/推力命令 -> 真机响应”

这样会比把所有误差都混在一起更清楚。
