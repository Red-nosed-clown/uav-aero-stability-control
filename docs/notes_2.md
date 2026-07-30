# 实机飞行项目状态采集与日志方案（修订稿）

> 用途：支持涵道式四旋翼近壁扰动的 **real-to-sim 参数辨识**，并直接服务于墙距激活参数、均值力/力矩增益、波动幅值参数和时域相关参数的回标。
>
> 本修订稿相较于初版，重点补充了：
> 1. 坐标系与符号约定
> 2. 墙距来源与定义
> 3. nominal 量来源
> 4. IMU 重力补偿说明
> 5. 控制链路分层记录
> 6. 事件标记
> 7. 统一重采样规则
> 8. 最低实验矩阵

---

## 1. 目标与适用范围

本说明文档用于在实机飞行项目中补充**状态采集与日志记录模块**，使飞行数据能够直接支持以下工作：

1. 近壁扰动包络参数辨识
2. real-to-sim 环境回标
3. 控制器 / 策略效果评估
4. 近壁风险与异常分析

本方案的目标不是一开始就精确重建真实流场，而是优先采集能够反推出以下量的数据：

- 墙距激活相关量
- 均值侧向扰动与附加力矩
- 波动幅值
- 时间相关性

---

## 2. 坐标系与符号约定（必须先统一）

这一节必须在项目里写清楚，否则后续残差计算很容易出错。

### 2.1 坐标系约定

建议统一采用以下约定：

- 世界坐标系：`W`
  - 用于位置、速度、参考轨迹
- 机体坐标系：`B`
  - 用于 IMU 原始测量、机体系外力 / 外力矩
- 走廊几何坐标系：`C`
  - 用于定义左墙、右墙、走廊中心线

### 2.2 必须明确说明的量

在文档和代码里，必须明确以下变量在哪个坐标系下：

- `x, y, z`
- `vx, vy, vz`
- `ax_imu, ay_imu, az_imu`
- `d_L_center, d_R_center`
- `g_L, g_R`
- `roll, pitch, yaw`
- `thrust_cmd`
- `motor_i`

### 2.3 建议的统一原则

- 用于**几何关系与墙距分析**的量，统一在走廊固定坐标系或世界坐标系表达。
- 用于**外扰辨识**的侧向力、附加力矩，可最终统一映射到机体系主导轴。
- 所有残差计算前，必须先完成坐标系统一。

---

## 3. 墙距定义与来源（必须明确）

你当前模型真正需要的是“**涵道外缘到墙面的净空**”，不是只要一个模糊的左/右距离。

### 3.1 原始墙距定义

建议日志中同时记录两类量：

1. **机体中心到墙距离**
   - `d_L_center`
   - `d_R_center`

2. **涵道外缘净空距离**（可在线算，也可离线算）
   - `g_L`
   - `g_R`

如果你的模型参数里：
- 横向力臂为 `l_a`
- 单桨半径为 `R`

则净空定义为：

```latex
g_L(t)=d_{L,\mathrm{center}}(t)-(l_a+R),\qquad g_R(t)=d_{R,\mathrm{center}}(t)-(l_a+R)
```

对应的无量纲墙距为：

```latex
\xi_L(t)=\frac{g_L(t)}{R},\qquad \xi_R(t)=\frac{g_R(t)}{R}
```

### 3.2 墙距来源必须记录

必须在日志说明中明确：

- `d_L_center, d_R_center` 来自什么传感器
  - 激光雷达
  - 深度相机
  - VIO / mocap + 已知地图
  - 离线几何重建
- 是在线处理结果，还是离线计算结果
- 若在线处理，是否同时保存原始观测

### 3.3 强烈建议

**同时保存原始墙距观测与处理后的墙距结果。**

这样后续若发现墙距算法有误，可以离线重算，而不是整批数据报废。

---

## 4. 必须采集的核心数据

### 4.1 机体状态（必须）

这些量是后续所有残差计算的基础。

- 位置：`x, y, z`
- 速度：`vx, vy, vz`
- 姿态：`roll, pitch, yaw` 或四元数 `qx, qy, qz, qw`
- 角速度：`wx, wy, wz`
- IMU 原始加速度：`ax_imu, ay_imu, az_imu`
- IMU 原始角速度：`gx_imu, gy_imu, gz_imu`

### 4.2 参考量（必须）

这些量用于区分“没跟上参考”与“外扰导致的偏差”。

- `x_ref, y_ref, z_ref`
- `vx_ref, vy_ref, vz_ref`
- `yaw_ref`
- 可选：`ax_ref, ay_ref, az_ref`

### 4.3 控制器输出量（必须）

这些量用于区分“控制器主动输出”与“外扰导致的额外负担”。

- `thrust_cmd`
- `roll_cmd, pitch_cmd, yaw_cmd`
- 或 `wx_cmd, wy_cmd, wz_cmd`
- 控制模式：`flight_mode`

### 4.4 执行器状态（强烈建议）

这些量用于判断实际执行能力，并估计平均旋翼转速。

- `motor_1, motor_2, motor_3, motor_4`
- 或 ESC 输出 / PWM 占空比
- 电池电压、电流：`battery_v, battery_i`

### 4.5 墙距与环境量（必须）

- `d_L_center, d_R_center`
- `g_L, g_R`（若在线可得）
- `d_min`
- `corridor_id`
- `wind_level`
- `door_state`
- `aircon_state`
- `fan_state`

### 4.6 标称模型输出（必须有来源）

后续辨识要构造残差，因此必须保证能获得 nominal 量。

两种实现方式任选其一：

#### 方案 A：在线直接记录（更推荐）

直接记录：

- `ay_nom`
- `az_nom`
- `alpha_x_nom`

当前提供的采集脚本支持直接订阅一个可选的 `nominal_topic`，如果你的控制器已经能在线发布 nominal 量，建议直接接入。

#### 方案 B：离线重建

若不在线记录，则必须保证日志里包含足够的信息用于离线重建：

- 姿态
- 推力指令
- 电机转速
- 机体质量
- 惯量参数
- 重力补偿方式
- 控制器输出

如果你做辨识，**更推荐方案 A**。

当前提供的导出脚本支持保留离线重建接口，但如果日志中完全没有 nominal 来源，则最终质量检查会把该数据标记为 `invalid_for_id`。

---

## 5. IMU 使用与重力补偿说明

仅记录 `ax_imu, ay_imu, az_imu` 还不够，必须说明这些量是什么。

### 5.1 必须明确以下问题

- IMU 输出的是原始比力，还是已经去重力后的线加速度？
- 数据是否已经滤波？
- 使用哪套姿态估计进行旋转变换？
- 最终用于残差辨识的加速度位于哪个坐标系？

### 5.2 推荐统一做法

建议在离线处理中统一恢复**世界系线加速度**，并在文档里明确说明：

- IMU 原始量保留不动
- 通过姿态估计完成机体系到世界系的旋转
- 去除重力项后得到 `a_meas`

后续残差可定义为：

```latex
a_y^{\mathrm{res}}(t)=a_y^{\mathrm{meas}}(t)-a_y^{\mathrm{nom}}(t)
```

```latex
a_z^{\mathrm{res}}(t)=a_z^{\mathrm{meas}}(t)-a_z^{\mathrm{nom}}(t)
```

```latex
\alpha_x^{\mathrm{res}}(t)=\alpha_x^{\mathrm{meas}}(t)-\alpha_x^{\mathrm{nom}}(t)
```

---

## 6. 控制链路必须分层记录

不要只记录一个“控制量”，而要分成三层。

### 6.1 上层参考量

- `x_ref, y_ref, z_ref`
- `vx_ref, vy_ref, vz_ref`
- `yaw_ref`

### 6.2 控制器输出命令

- `thrust_cmd`
- `roll_cmd, pitch_cmd, yaw_cmd`
- 或 `wx_cmd, wy_cmd, wz_cmd`

### 6.3 执行器实际状态

- `motor_1, motor_2, motor_3, motor_4`
- `battery_v, battery_i`

### 为什么必须分层

因为后续你要区分：

- 参考本来就是这样要求的
- 控制器已经给出纠正动作了
- 但执行器是否真的打出来了

如果不分层记录，后面很难判断“偏差来自气动扰动”还是“执行器没跟上”。

---

## 7. 事件标记（强烈建议新增）

建议新增一个事件流或事件字段，记录关键时刻。

至少应包含：

- 起飞时刻
- 进入走廊时刻
- 中线段开始
- 靠左段开始
- 靠右段开始
- 出走廊时刻
- 人工接管
- 急停
- 擦墙 / 碰撞
- 数据无效段

### 为什么需要事件标记

因为后面做参数辨识时，最怕把“过渡段”和“有效稳态段”混在一起。事件标记可以大幅提升数据切片效率。

---

## 8. 日志字段清单（修订版）

建议最终导出为 **rosbag + CSV 双份**：

- `rosbag`：原始完整数据
- `csv`：辨识直接需要的关键字段

### 8.1 CSV 推荐字段

```text
t,
frame_id,
exp_id,
segment_id,
event_code,
x,y,z,
vx,vy,vz,
roll,pitch,yaw,
qx,qy,qz,qw,
wx,wy,wz,
ax_imu,ay_imu,az_imu,
gx_imu,gy_imu,gz_imu,
ax_meas,ay_meas,az_meas,
alpha_x_meas,
x_ref,y_ref,z_ref,
vx_ref,vy_ref,vz_ref,
yaw_ref,
ax_nom,ay_nom,az_nom,
alpha_x_nom,
thrust_cmd,
roll_cmd,pitch_cmd,yaw_cmd,
wx_cmd,wy_cmd,wz_cmd,
motor_1,motor_2,motor_3,motor_4,
battery_v,battery_i,
d_L_center,d_R_center,
g_L,g_R,
d_min,
flight_mode,
corridor_id,
wind_level,
aircon_state,
fan_state,
door_state,
speed_level,
trajectory_type,
battery_level,
comment
```

说明：

- `*.raw.csv`：在线 logger 直接写出的原始同步快照
- `*.id.csv`：通过导出脚本统一重采样后的辨识 CSV
- 导出阶段会额外追加：
  - `g_min`
  - `xi_L`
  - `xi_R`

---

## 9. 采样频率建议

### 9.1 高频（100 Hz ~ 200 Hz）

- IMU
- 角速度
- 控制指令
- 电机转速 / ESC 输出

### 9.2 中频（50 Hz ~ 100 Hz）

- 位姿估计
- 速度估计
- 参考轨迹
- 墙距

### 9.3 低频（10 Hz ~ 20 Hz）

- 实验模式
- 环境标签
- 电池状态
- 备注 / 事件补充

---

## 10. 时间同步与统一重采样规则（必须写清楚）

### 10.1 时间同步要求

如果以下数据不同步，后面很难正确计算残差：

- IMU
- 位姿 / 速度估计
- 控制输入
- 电机转速
- 左右墙距离

### 10.2 最低要求

所有日志必须统一使用**同一个系统时间戳**。

### 10.3 更推荐做法

- 由飞控主循环时间戳驱动
- 每条数据写入时都带 `t`
- 所有模块最终同步到同一主时基

### 10.4 统一重采样规则（必须明确）

建议在导出辨识 CSV 时统一到单一主时基，例如：

- 主时基：`100 Hz`
- IMU：窗口平均到 `100 Hz`
- 位姿、速度、四元数、参考量、nominal 量：线性插值到 `100 Hz`
- 控制指令、电机、电池、墙距、标签：最近邻保持到 `100 Hz`

并在文档中明确：

- 哪些量用最近邻
- 哪些量用线性插值
- 哪些量做窗口平均

当前提供脚本的默认规则如下：

- 窗口平均：
  - `ax_imu, ay_imu, az_imu`
  - `gx_imu, gy_imu, gz_imu`
- 线性插值：
  - `x, y, z`
  - `vx, vy, vz`
  - `qx, qy, qz, qw`
  - `x_ref, y_ref, z_ref`
  - `vx_ref, vy_ref, vz_ref`
  - `yaw_ref`
  - `ax_nom, ay_nom, az_nom, alpha_x_nom`
- 最近邻保持：
  - `thrust_cmd`
  - `roll_cmd, pitch_cmd, yaw_cmd`
  - `wx_cmd, wy_cmd, wz_cmd`
  - `motor_1, motor_2, motor_3, motor_4`
  - `battery_v, battery_i`
  - `d_L_center, d_R_center`
  - `flight_mode`
  - `segment_id, event_code`
  - `wind_level, aircon_state, fan_state, door_state`
  - `speed_level, trajectory_type, battery_level`

### 10.5 不推荐做法

- 各模块各自记本地时间
- 事后只按序号对齐
- 每次导出 CSV 采用不同频率

---

## 11. 推荐的 ROS 工程接入方式

如果实机项目是 ROS / ROS1，建议新增一个独立日志节点，例如：

- `state_logger_node`

当前仓库中对应实现文件为：

- [scripts/state_logger_node.py](/home/pc/NavRL/isaac-training/training/scripts/state_logger_node.py:1)
- [config/logger_topics.yaml](/home/pc/NavRL/isaac-training/training/config/logger_topics.yaml:1)
- [scripts/export_identification_csv.py](/home/pc/NavRL/isaac-training/training/scripts/export_identification_csv.py:1)
- [scripts/check_log_quality.py](/home/pc/NavRL/isaac-training/training/scripts/check_log_quality.py:1)
- [scripts/start_logging.sh](/home/pc/NavRL/isaac-training/training/scripts/start_logging.sh:1)

它负责：

1. 订阅状态话题
2. 订阅参考与控制话题
3. 订阅墙距 / 环境话题
4. 做时间对齐
5. 同步写 CSV
6. 同时保留 rosbag 原始记录

### 11.1 推荐订阅的话题（示例）

```text
/mavros/local_position/pose
/mavros/local_position/velocity_local
/mavros/imu/data
/scan
/reference/trajectory
/controller/cmd
/motor_speed
/corridor/left_distance   # optional
/corridor/right_distance  # optional
/system/flight_mode
/system/battery
/system/event
/system/environment
/controller/nominal   # optional
```

说明：

- 如果你的墙距直接由雷达 `LaserScan` 估计，建议优先接 `/scan`
- 如果你已经有独立墙距节点，也可以直接接 `/corridor/left_distance` 和 `/corridor/right_distance`
- 如果两者同时存在，当前 logger 会优先以直接墙距 topic 为准

### 11.2 事件与环境标签消息约定

为了让现场使用尽量简单，建议优先用 `std_msgs/String` 发布键值对。

推荐事件消息格式：

```text
event_code=enter_corridor,segment_id=centerline
event_code=left_wall_start,segment_id=left_wall
event_code=manual_takeover,comment=pilot override
event_code=invalid_segment,segment_id=abort
```

推荐环境/标签消息格式：

```text
wind_level=fan_low,aircon_state=off,door_state=closed
speed_level=mid,trajectory_type=left_wall,battery_level=80_90
segment_id=centerline,comment=repeat_03
```

### 11.3 建议的目录输出

执行 logger 后，默认会生成：

```text
logs/
├── csv/
│   └── <run_name>.raw.csv
├── rosbag/
│   └── <run_name>.bag
└── meta/
    └── <run_name>.yaml
```

采集完成后，再通过导出脚本生成：

```text
logs/csv/<run_name>.id.csv
```

### 11.4 实机采集标准流程

建议现场严格按以下顺序执行：

1. 修改 [config/logger_topics.yaml](/home/pc/NavRL/isaac-training/training/config/logger_topics.yaml:1)
   - 对齐真实 topic 名
   - 填写 `arm_length_m`、`rotor_radius_m`
   - 填写本次实验标签：`exp_id`、`corridor_id`、`speed_level`、`trajectory_type`
2. 启动飞控、状态估计、控制节点、墙距节点
3. 启动 logger：

```bash
cd /home/pc/NavRL/isaac-training/training
bash scripts/start_logging.sh config/logger_topics.yaml \
  --exp-id exp023 \
  --corridor-id roomA \
  --speed-level mid \
  --trajectory-type centerline \
  --comment "baseline weak-wind"
```

4. 飞行过程中通过 `/system/event` 发布关键事件：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=enter_corridor,segment_id=centerline'" -1
```

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=manual_takeover,segment_id=abort,comment=safety takeover'" -1
```

5. 飞行结束后停止 logger
6. 导出辨识 CSV：

```bash
python3 scripts/export_identification_csv.py \
  --raw-csv logs/csv/<run_name>.raw.csv
```

7. 做质量检查：

```bash
python3 scripts/check_log_quality.py \
  --csv logs/csv/<run_name>.id.csv \
  --strict
```

8. 只有质量检查结果为 `valid_for_id` 的数据，才进入参数辨识

---

## 12. 为什么要采这些量

### 12.1 为了构造墙距激活量

后续要计算：

```latex
g_L(t)=d_{L,\mathrm{center}}(t)-(l_a+R),\qquad g_R(t)=d_{R,\mathrm{center}}(t)-(l_a+R)
```

```latex
\xi_L(t)=\frac{g_L(t)}{R},\qquad \xi_R(t)=\frac{g_R(t)}{R}
```

并进一步代入激活函数：

```latex
\phi(\xi)=
\begin{cases}
0, & \xi \ge \xi_{\mathrm{on}},\\[4pt]
\left(\dfrac{\xi_{\mathrm{on}}-\xi}{\xi_{\mathrm{on}}-\xi_{\min}}\right)^p, & \xi_{\min}<\xi<\xi_{\mathrm{on}},\\[8pt]
1, & \xi \le \xi_{\min}
\end{cases}
```

### 12.2 为了构造残差量

后续参数辨识不是直接看“飞偏了多少”，而是看：

- 横向加速度残差
- 垂向加速度残差
- 滚转角加速度残差

以及对应的等效外力 / 外力矩：

```latex
F_y^{\mathrm{res}}(t)\approx m\,a_y^{\mathrm{res}}(t)
```

```latex
M_x^{\mathrm{res}}(t)\approx I_{xx}\,\alpha_x^{\mathrm{res}}(t)
```

### 12.3 为了辨识时间相关参数

后续要估计有色扰动的 AR(1) 参数：

```latex
\eta_{k+1}=\rho\,\eta_k+\sigma\sqrt{1-\rho^2}\,\epsilon_k
```

因此必须有**连续、同步、固定主时基**的残差时间序列。

---

## 13. 最低实验矩阵（正式辨识前必须固定）

### 13.1 开阔区基线实验

目的：分离基础模型误差、执行器误差和状态估计底噪。

建议至少做：

- 悬停 20 s × 5 次
- 直线前飞 10 m × 5 次
- 横移 5 m × 5 次
- 小滚转激励 × 5 次

### 13.2 弱风走廊实验

目的：辨识墙距激活参数和墙距主导的均值项。

建议至少做：

- 中线飞：低速 / 中速 / 高速，各 5 次
- 靠左飞：低速 / 中速 / 高速，各 5 次
- 靠右飞：低速 / 中速 / 高速，各 5 次

### 13.3 风环境标签实验

目的：辨识横风项和风致波动增强项。

建议至少做：

- 空调关：中线 / 靠左 / 靠右
- 空调开：中线 / 靠左 / 靠右
- 风扇弱：中线 / 靠左 / 靠右
- 风扇强：中线 / 靠左 / 靠右

### 13.4 每次实验必须带标签

至少记录：

- `exp_id`
- `speed_level`
- `segment_id`
- `trajectory_type`
- `wind_level`
- `battery_level`

---

## 14. 采集完成后的最低可辨识目标

只要日志满足本修订稿要求，后续至少应能支持辨识以下最小参数集合：

- 墙距诱导侧向力增益 `A_F`
- 墙距诱导附加力矩增益 `A_M`
- 基础波动幅值参数
- 时间相关参数 `\rho`

如果风环境标签质量足够好，则可进一步辨识：

- 横风诱导侧向力增益 `A_C`
- 近壁横风放大系数 `\lambda`
- 横风诱导附加力矩增益 `A_{M\chi}`
- 风致波动增强项

---

## 15. 最终检查清单

在正式开始实机辨识前，必须确认以下 4 个问题的答案都是“能”：

1. 我能否从日志中唯一确定 `d_L_center, d_R_center, g_L, g_R, \xi_L, \xi_R`？
2. 我能否从日志中恢复 `a_y^{\mathrm{meas}}` 与 `a_y^{\mathrm{nom}}`？
3. 我能否根据事件标记切出中线段、靠左段、靠右段和无效段？
4. 我能否把所有变量统一到固定主时基上做辨识？

如果以上问题全部成立，则这套日志方案即可支撑正式的 near-wall 扰动参数辨识与 real-to-sim 回标工作。
