# Real2Sim 实机数据采集操作说明

本文件是现场执行版说明，目标不是解释理论，而是帮助你把当前仓库里的采集链真正稳定地跑起来，并把采回来的数据直接变成可用于 near-wall 扰动辨识的输入。

对应脚本和配置文件如下：

- [config/logger_topics.yaml](/home/pc/NavRL/isaac-training/training/config/logger_topics.yaml:1)
- [scripts/start_logging.sh](/home/pc/NavRL/isaac-training/training/scripts/start_logging.sh:1)
- [scripts/state_logger_node.py](/home/pc/NavRL/isaac-training/training/scripts/state_logger_node.py:1)
- [scripts/export_identification_csv.py](/home/pc/NavRL/isaac-training/training/scripts/export_identification_csv.py:1)
- [scripts/check_log_quality.py](/home/pc/NavRL/isaac-training/training/scripts/check_log_quality.py:1)
- [docs/2.md](/home/pc/NavRL/isaac-training/training/docs/2.md:1)

---

## 1. 这套流程最后会产出什么

一次完整采集完成后，你应该得到三类文件：

1. `rosbag`
   作用：保存原始 ROS 数据，后续如果墙距算法、标签逻辑或导出规则需要调整，可以重放和重算。

2. `*.raw.csv`
   作用：保存 logger 在线同步得到的原始快照。

3. `*.id.csv`
   作用：保存统一重采样后的辨识 CSV，是后续参数辨识真正直接使用的文件。

如果只有 `rosbag` 没有 `*.id.csv`，说明采集链还没有跑完。
如果有 `*.id.csv` 但质检结果是 `invalid_for_id`，说明这批数据不应该直接用于辨识。

---

## 2. 为什么流程要分成三段

这套链路刻意分成“在线采集”“离线导出”“质量检查”三步，不是为了复杂，而是为了把不同问题隔离开。

### 2.1 在线采集

在线 logger 的职责只有一件事：尽可能完整、稳定地把当时的状态、控制、墙距、标签和事件记下来。

为什么不在在线节点里把所有事情都做完：

- 实机飞行时最重要的是稳定，不适合在飞行主机上塞太多复杂后处理。
- 现场最怕“脚本逻辑改了一点，整批数据全废”。保留原始数据后，导出规则可以离线再改。

### 2.2 离线导出

导出脚本负责把不同频率、不同更新时间的量统一到同一个主时基。

为什么必须单独做这一步：

- 参数辨识依赖固定频率时间序列。
- IMU、位姿、墙距、控制、电机几乎不可能天然完美同频。
- 你修订稿里要求的 `g_L/g_R/xi_L/xi_R`、`a_meas` 等派生量，适合在离线时统一生成。

### 2.3 质量检查

质量检查负责回答一个很直接的问题：这批数据到底能不能进辨识。

为什么不能凭经验判断：

- 现场飞得“看起来不错”，不代表日志是同步的。
- 一次人工接管、一次墙距丢失、一次 nominal 量缺失，都可能让后面的辨识严重偏掉。

---

## 3. 开始之前必须满足的前提

正式采集前，请先确认下面这些条件已经成立。

### 3.1 软件环境

你需要已经安装并 source 好 ROS1 环境。最常见的是：

```bash
source /opt/ros/noetic/setup.bash
source /path/to/your/catkin_ws/devel/setup.bash
```

为什么：

- `state_logger_node.py` 运行时依赖 `rospy`、`roslib`、`rostopic`。
- 如果没有 source ROS，脚本无法真正启动订阅。

### 3.2 飞行链路

至少需要下列模块已经工作：

- 飞控 / MAVROS
- 状态估计
- 参考轨迹发布
- 控制指令发布
- 墙距估计或左右距离发布

为什么：

- logger 只能记录已经存在的话题。
- logger 不是“替你算墙距”的主模块，它只做订阅、缓存和写盘。

### 3.3 采集目标已经明确

在起飞前必须先确定这次实验属于哪一类：

- 开阔区基线
- 弱风走廊
- 风环境标签实验

为什么：

- `exp_id`、`speed_level`、`trajectory_type`、`segment_id` 必须和本次实验目的匹配。
- 如果飞完才想“这次算中线还是靠左”，数据标签通常会混乱。

### 3.4 nominal 量方案已经确定

必须在飞之前明确两件事：

1. 你是否在线发布 nominal 量
2. 如果不在线发，后续打算怎样离线重建 nominal 量

为什么：

- 当前质检脚本默认要求 `ay_nom` 有足够覆盖率。
- 如果 nominal 完全没有来源，最终会被判成 `invalid_for_id`。

---

## 4. 一次标准采集的总流程

建议把一次标准采集理解成 7 个阶段：

1. 飞前改配置
2. 飞前检查话题
3. 启动 logger
4. 起飞并打事件标签
5. 结束记录并保存原始文件
6. 导出辨识 CSV
7. 跑质量检查并决定是否入库

后面每一节都按“怎么做”和“为什么这么做”来写。

---

## 5. 第一步：修改配置文件

操作文件是 [config/logger_topics.yaml](/home/pc/NavRL/isaac-training/training/config/logger_topics.yaml:1)。

### 5.1 必改项

每次正式采集前，至少检查这些字段：

```yaml
exp_id:
corridor_id:
wind_level:
aircon_state:
fan_state:
door_state:
speed_level:
trajectory_type:
battery_level:
comment:
arm_length_m:
rotor_radius_m:
imu_topic:
pose_topic:
vel_topic:
ref_topic:
cmd_topic:
motor_topic:
left_wall_topic:
right_wall_topic:
scan_topic:
mode_topic:
battery_topic:
event_topic:
environment_topic:
```

### 5.2 这些字段分别是干什么的

`exp_id`
作用：这次实验的唯一编号。  
为什么重要：后续所有文件命名、统计分组、问题追溯都靠它。

`corridor_id`
作用：区分不同走廊或不同场地。  
为什么重要：不同场地的墙距、风环境和传感器布局可能不同，不能混成一组。

`speed_level`
作用：标记当前速度档位，如 `low/mid/high`。  
为什么重要：相同轨迹在不同速度下的扰动统计通常不一样。

`trajectory_type`
作用：标记中线、靠左、靠右等轨迹类型。  
为什么重要：辨识墙距效应时，这个标签几乎是最重要的分组维度之一。

`battery_level`
作用：标记本次电池区间，例如 `90_100` 或 `80_90`。  
为什么重要：执行器能力和电压下降会直接影响“控制输出是否打得出来”。

`arm_length_m` 和 `rotor_radius_m`
作用：用于计算 `g_L = d_L_center - (arm_length_m + rotor_radius_m)`。  
为什么重要：如果这两个几何参数错了，后面 `g_L/g_R/xi_L/xi_R` 全都会偏。

`scan_topic`
作用：直接订阅 2D 激光雷达 `LaserScan`，在线估计 `d_L_center` 和 `d_R_center`。  
为什么重要：如果你的墙距主要来自雷达，这是最直接的接法，不需要额外单独做一个左右墙距节点。

`imu_accel_mode`
作用：告诉导出脚本 IMU 的加速度是“含重力的 specific force”还是“已经去重力”。  
为什么重要：这决定 `ax_meas/ay_meas/az_meas` 如何恢复。设错了，残差方向会错。

### 5.3 墙距来源怎么选

当前 logger 支持两种墙距来源：

1. 直接墙距 topic
   - `left_wall_topic`
   - `right_wall_topic`
2. 雷达 `/scan` 在线估计
   - `scan_topic`

如果你的传感器就是 2D 激光雷达，建议优先使用 `scan_topic`。

为什么：

- 少一个中间节点，链路更短
- 原始 `LaserScan` 会直接保存在 rosbag 里，后续更容易重放
- 后面如果想调整墙距估计参数，不需要重飞

如果你已经有成熟的墙距节点，也可以继续使用左右墙距 topic。

注意：

- 如果 `scan_topic` 和 `left_wall_topic/right_wall_topic` 同时打开，当前 logger 会优先以直接墙距 topic 为准
- 也就是说，雷达估出来的墙距会被已有左右墙距覆盖

### 5.4 推荐做法

不要每次都直接覆盖一份总配置然后靠记忆改。更稳的做法是：

1. 保留一份基准配置
2. 每个场地或飞机单独拷一份
3. 每次实验只改标签和少数 topic

例如：

```bash
cp config/logger_topics.yaml config/logger_topics_roomA.yaml
```

为什么：

- 场地切换时，最容易错的是 topic 名和几何参数。
- 用单独配置文件能减少“改了这一场，影响下一场”的概率。

---

## 6. 第二步：飞前检查话题是否真的在线

改完配置后，不要急着起飞。先确认 topic 真在发。

### 6.1 查看是否存在

```bash
rostopic list | grep -E "mavros|corridor|controller|reference|system"
```

为什么：

- 如果 topic 名都不对，后面 logger 只会安静地跳过可选话题，或者直接因为必需话题不存在而启动失败。

### 6.2 查看消息类型

```bash
rostopic type /mavros/imu/data
rostopic type /scan
rostopic type /corridor/left_distance
rostopic type /system/event
```

为什么：

- 配置文件里写了 `*_topic_type`。
- 如果配置类型和真实类型不一致，logger 会在订阅阶段报错。

### 6.3 查看话题频率

```bash
rostopic hz /mavros/imu/data
rostopic hz /mavros/local_position/pose
rostopic hz /controller/cmd
rostopic hz /motor_speed
rostopic hz /scan
```

为什么：

- IMU、控制、电机最好高频。
- 位姿、参考和墙距至少要保持稳定更新。
- 如果雷达 `/scan` 或墙距 topic 只有 2 Hz 或经常断流，后面统一重采样会变成“拿旧值硬撑”，辨识价值会明显下降。

### 6.4 看一条真实内容

```bash
rostopic echo -n 1 /system/event
rostopic echo -n 1 /system/environment
rostopic echo -n 1 /system/battery
```

为什么：

- 很多问题不是“没这个 topic”，而是 topic 虽然存在，但字段名和脚本假设不一致。
- 尤其是 `event_topic` 和 `environment_topic`，建议你先确认自己发的是键值对字符串。

如果你用的是雷达直读墙距，还建议额外检查：

```bash
rostopic echo -n 1 /scan
```

为什么：

- 需要确认它真的是 `sensor_msgs/LaserScan`
- 需要确认 `ranges`、`angle_min`、`angle_increment` 都正常

---

## 7. 第三步：启动 logger

推荐使用包装脚本 [scripts/start_logging.sh](/home/pc/NavRL/isaac-training/training/scripts/start_logging.sh:1)，不要每次手打 Python 入口。

### 7.1 标准启动命令

```bash
cd /home/pc/NavRL/isaac-training/training

bash scripts/start_logging.sh config/logger_topics.yaml \
  --exp-id exp023 \
  --corridor-id roomA \
  --speed-level mid \
  --trajectory-type centerline \
  --battery-level 90_100 \
  --comment "baseline weak-wind"
```

### 7.2 为什么推荐命令行覆盖标签

原因有三个：

1. 配置文件保留默认值
2. 每次实验的标签更明确
3. 运行记录和文件命名更容易对应

### 7.3 启动成功后你应该看到什么

正常情况下，终端会打印：

- 订阅了哪些 topic
- 当前 run 名
- 是否开启 CSV
- 是否开启 rosbag
- 采样频率和主时钟来源

如果你配置了 `scan_topic`，还应该能看到 logger 成功订阅 `/scan`。

### 7.4 启动后会生成哪些文件

logger 启动后，默认会在 `logs/` 下写出：

```text
logs/
├── csv/<run_name>.raw.csv
├── rosbag/<run_name>.bag
└── meta/<run_name>.yaml
```

`meta.yaml` 特别重要，因为里面记录了：

- 这次 run 的字段列表
- 几何参数
- IMU 处理方式
- 导出规则
- 真正订阅到的 topic

为什么：

- 如果后面某次数据有问题，第一时间先看 meta，比回忆现场设置靠谱得多。

---

## 8. 第四步：飞行中如何打事件和标签

事件标签不是可有可无的装饰，而是后面切出有效稳态段的关键。

### 8.1 推荐必须打的事件

建议至少打以下事件：

- `takeoff`
- `enter_corridor`
- `centerline_start`
- `left_wall_start`
- `right_wall_start`
- `exit_corridor`
- `manual_takeover`
- `emergency_stop`
- `invalid_segment`
- `landing`

### 8.2 标准事件命令

进入走廊：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=enter_corridor,segment_id=centerline'" -1
```

开始靠左段：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=left_wall_start,segment_id=left_wall'" -1
```

人工接管：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=manual_takeover,segment_id=abort,comment=pilot override'" -1
```

标记无效段：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=invalid_segment,segment_id=abort,comment=wall distance lost'" -1
```

### 8.3 环境标签如何更新

如果实验过程中风环境切换了，也建议同步发环境消息：

```bash
rostopic pub /system/environment std_msgs/String \
  "data: 'wind_level=fan_high,aircon_state=off,door_state=closed'" -1
```

### 8.4 为什么事件一定要在飞行中实时打

不要想着飞完再补记，因为：

- 你很难精确回忆“进入走廊”的确切时刻
- 过渡段和稳态段混在一起，会直接污染辨识
- 人工接管、急停这类事件如果不即时标记，后面很容易被误当成正常数据

---

## 9. 第五步：结束记录

### 9.1 正确停止方式

飞行结束后，先确认飞机已经安全降落，再在 logger 终端按：

```bash
Ctrl-C
```

为什么：

- `state_logger_node.py` 会在退出时主动关闭 CSV 和 `rosbag record`
- 粗暴杀进程有概率导致 bag 没有正常收尾

### 9.2 结束后马上检查文件是否存在

```bash
ls -lh logs/csv | tail
ls -lh logs/rosbag | tail
ls -lh logs/meta | tail
```

至少确认这三类文件都生成了：

- `*.raw.csv`
- `*.bag`
- `*.yaml`

为什么：

- 如果这一步不检查，最糟糕的情况是你回去才发现 bag 写坏了或 csv 没生成。

---

## 10. 第六步：导出辨识 CSV

在线 logger 写出的 `*.raw.csv` 还不是最终辨识文件，必须再跑导出脚本。

### 10.1 标准命令

```bash
python3 scripts/export_identification_csv.py \
  --raw-csv logs/csv/<run_name>.raw.csv
```

如果 `meta.yaml` 和 `raw.csv` 用的是默认目录结构，脚本会自动找到 metadata。

### 10.2 导出脚本做了什么

这一步会完成以下工作：

1. 建立固定主时基
2. 按字段规则做窗口平均、线性插值、最近邻保持
3. 重算 `g_L/g_R`
4. 补 `g_min`
5. 计算 `xi_L/xi_R`
6. 根据 IMU 配置恢复 `ax_meas/ay_meas/az_meas`
7. 重新组织成辨识 CSV

### 10.3 为什么不能直接拿 raw.csv 去辨识

因为 raw.csv 只是“在线同步快照”，它不是严格意义上的固定主频数据。直接拿它去做时域辨识，很容易把采样不均匀误当成系统动态。

---

## 11. 第七步：做质量检查

导出完成后，必须跑质量检查，而不是靠肉眼看 csv。

### 11.1 标准命令

```bash
python3 scripts/check_log_quality.py \
  --csv logs/csv/<run_name>.id.csv \
  --strict
```

如果你想顺手保存一份检查报告：

```bash
python3 scripts/check_log_quality.py \
  --csv logs/csv/<run_name>.id.csv \
  --report-out logs/meta/<run_name>.quality.yaml
```

### 11.2 质量检查具体看什么

当前脚本重点检查四类问题：

1. 墙距几何是否可恢复
2. measured 和 nominal 量是否足够完整
3. 事件和 segment 是否足够支持切片
4. 时间轴是否单调、固定主频、没有大间断

### 11.3 结果怎么理解

`valid_for_id`
含义：这批数据可以进入辨识流程。

`invalid_for_id`
含义：这批数据不建议直接进入辨识。

注意：

- `invalid_for_id` 不代表要删数据
- 这类数据仍然应该保留 rosbag 和 raw.csv
- 它只表示“按当前信息，这批数据还不满足正式辨识要求”

### 11.4 最常见的 invalid 原因

原因一：没有 nominal 量  
表现：`nominal_core` 覆盖率低。  
后果：无法稳定构造残差。

原因二：没有有效事件或 segment  
表现：`event_or_segment` 很低。  
后果：难以切出中线段、靠左段、无效段。

原因三：墙距缺失或异常  
表现：`wall_core` 很低。  
后果：无法恢复 `g_L/g_R/xi_L/xi_R`。

原因四：时间轴不固定  
表现：`fixed_rate=False` 或 `max_gap_sec` 过大。  
后果：时域相关参数辨识不可靠。

---

## 12. 现场推荐的执行习惯

为了减少返工，建议形成下面这个习惯。

### 12.1 每次采集前

做这 5 件事：

1. 先改配置
2. 再看 topic
3. 再启动 logger
4. 确认输出目录开始写文件
5. 再起飞

### 12.2 每次采集中

做这 3 件事：

1. 每个关键段都打事件
2. 环境变化时更新环境标签
3. 一旦出现人工接管或墙距异常，立刻打 `invalid_segment`

### 12.3 每次采集后

做这 4 件事：

1. 检查 bag/raw/meta 是否都存在
2. 导出 `id.csv`
3. 跑质量检查
4. 把 `valid_for_id` 和 `invalid_for_id` 分开放

为什么要这么机械化：

- 实机数据最怕“飞的时候很认真，飞完以后管理混乱”
- 一旦累计几十架次，没有统一流程就很难回溯

---

## 13. 常见问题与处理建议

### 13.1 运行 logger 时提示没有 `rospy` 或 `roslib`

原因：没有 source ROS 环境。  
处理：先执行：

```bash
source /opt/ros/noetic/setup.bash
source /path/to/your/catkin_ws/devel/setup.bash
```

### 13.2 logger 能启动，但某些字段一直是空的

原因通常有三种：

1. topic 名写错
2. topic 类型写错
3. topic 虽然存在，但消息字段名和脚本默认解析规则不一致

处理建议：

```bash
rostopic type <topic>
rostopic echo -n 1 <topic>
```

先看真实消息，再决定是改配置还是补 parser。

### 13.3 `g_L/g_R` 明显不合理

原因通常是 `arm_length_m` 或 `rotor_radius_m` 填错。  
处理：回查 [config/logger_topics.yaml](/home/pc/NavRL/isaac-training/training/config/logger_topics.yaml:1) 中几何参数。

如果你是从雷达 `/scan` 直接估墙距，还要额外检查：

- 雷达是否安装在机体中心附近
- 左右墙是否真的落在 `scan_left_sector_deg` 和 `scan_right_sector_deg` 设定扇区内
- 是否存在门框、柱子、杂物先被雷达扫到

当前 logger 的雷达墙距估计是“扇区内近距离统计量”，不是完整建图，也不是高精度几何重建。

### 13.4 质检总是因为 nominal 量失败

说明当前链路没有真正提供 nominal 来源。  
处理有两个方向：

1. 在控制器里加 `nominal_topic`
2. 额外开发离线 nominal 重建脚本

在这两件事完成之前，不建议把这批数据直接拿去做正式残差辨识。

### 13.5 只有 rosbag，没有 raw.csv

说明 logger 可能启动异常或 CSV 写入权限有问题。  
处理：

1. 看终端报错
2. 检查 `output_root`
3. 检查磁盘权限和剩余空间

### 13.6 只有 raw.csv，没有 id.csv

说明你还没有跑导出脚本。  
raw.csv 不是最终辨识文件。

---

## 14. 一份建议的日常操作模板

如果你只是想照着做，可以按这个最短模板执行。

### 14.1 飞前

```bash
source /opt/ros/noetic/setup.bash
source /path/to/your/catkin_ws/devel/setup.bash
cd /home/pc/NavRL/isaac-training/training
```

检查 topic：

```bash
rostopic hz /mavros/imu/data
rostopic hz /corridor/left_distance
rostopic hz /controller/cmd
```

启动 logger：

```bash
bash scripts/start_logging.sh config/logger_topics.yaml \
  --exp-id exp023 \
  --corridor-id roomA \
  --speed-level mid \
  --trajectory-type centerline \
  --battery-level 90_100 \
  --comment "baseline weak-wind"
```

### 14.2 飞行中

进入走廊：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=enter_corridor,segment_id=centerline'" -1
```

开始靠左：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=left_wall_start,segment_id=left_wall'" -1
```

人工接管：

```bash
rostopic pub /system/event std_msgs/String \
  "data: 'event_code=manual_takeover,segment_id=abort,comment=pilot override'" -1
```

### 14.3 飞后

导出：

```bash
python3 scripts/export_identification_csv.py \
  --raw-csv logs/csv/<run_name>.raw.csv
```

质检：

```bash
python3 scripts/check_log_quality.py \
  --csv logs/csv/<run_name>.id.csv \
  --strict
```

---

## 15. 最后一句判断标准

如果你能稳定做到下面这四件事，这套链路就已经可以支持正式实机数据采集：

1. 每次起飞前都改对配置并检查 topic
2. 飞行中每个关键段都打事件
3. 飞完后每次都导出 `id.csv`
4. 只有 `valid_for_id` 的数据才进辨识

这四件事里，真正最容易被忽略、但对后面影响最大的，是第 2 件和第 4 件。
