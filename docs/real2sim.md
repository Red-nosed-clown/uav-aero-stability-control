
# 实机飞行项目状态采集与日志方案（用于 near-wall 扰动辨识 / real-to-sim）

## 1. 目的

本说明文档用于在实机飞行项目中补充**状态采集与日志记录模块**，使飞行数据能够直接服务于以下工作：

1. 近壁扰动包络参数辨识  
2. real-to-sim 环境回标  
3. 控制器/策略效果评估  
4. 故障与风险分析  

本方案不要求一开始就精确重建真实流场，而是优先采集能够反推出以下量的数据：

- 墙距激活相关量
- 均值侧向扰动与附加力矩
- 波动幅值
- 时间相关性

---

## 2. 本次必须补充采集的核心状态

### 2.1 机体状态（必须）
这些量是后续所有残差计算的基础。

- 位置：`x, y, z`
- 速度：`vx, vy, vz`
- 姿态：`roll, pitch, yaw` 或四元数 `qx, qy, qz, qw`
- 角速度：`wx, wy, wz`
- IMU 原始加速度：`ax_imu, ay_imu, az_imu`
- IMU 原始角速度：`gx_imu, gy_imu, gz_imu`

### 2.2 控制相关量（必须）
这些量用于区分“控制器主动输出”与“外扰导致的偏差”。

- 控制模式（手动 / 定高 / 定点 / MPC / RL）
- 推力指令或油门指令
- 期望姿态或期望角速度
- 参考轨迹：
  - `x_ref, y_ref, z_ref`
  - `vx_ref, vy_ref, vz_ref`
  - 可选：`yaw_ref`

### 2.3 执行器状态（强烈建议）
这些量用于估计真实执行能力，并用于构造横风比中的平均旋翼转速。

- 电机转速：`\Omega_1, \Omega_2, \Omega_3, \Omega_4`
- 或 ESC 输出 / PWM 占空比
- 电池电压、电流

### 2.4 环境与几何状态（必须）
这些量直接决定墙距激活函数是否可计算。

- 左墙距离：`d_L`
- 右墙距离：`d_R`
- 可选：前方距离、后方距离
- 可选：最小壁距 `d_min`
- 可选：走廊段编号 / 地图区域编号

### 2.5 实验标签（强烈建议）
这些量对于后续分组统计和参数回标非常重要。

- 实验编号
- 飞行速度档位
- 轨迹类型（中线 / 靠左 / 靠右）
- 空调状态
- 风扇状态
- 门窗状态
- 电池编号 / 电压区间
- 备注（异常、人工干预、碰撞、急停）

---

## 3. 建议的日志字段清单

建议最终导出为**CSV + rosbag 双份**：

- `rosbag`：保留原始完整数据
- `csv`：保留辨识直接需要的关键字段

### 3.1 CSV 推荐字段

```text
t,
x,y,z,
vx,vy,vz,
roll,pitch,yaw,
qx,qy,qz,qw,
wx,wy,wz,
ax_imu,ay_imu,az_imu,
gx_imu,gy_imu,gz_imu,
x_ref,y_ref,z_ref,
vx_ref,vy_ref,vz_ref,
yaw_ref,
thrust_cmd,
roll_cmd,pitch_cmd,yaw_cmd,
wx_cmd,wy_cmd,wz_cmd,
motor_1,motor_2,motor_3,motor_4,
battery_v,battery_i,
d_L,d_R,d_min,
flight_mode,
exp_id,
corridor_id,
wind_level,
comment
```

---

## 4. 采样频率建议

### 4.1 高频（100 Hz ~ 200 Hz）
这些量最好高频采集：

- IMU
- 角速度
- 控制指令
- 电机转速 / ESC 输出

### 4.2 中频（50 Hz ~ 100 Hz）
这些量至少保持中频：

- 位姿估计
- 速度估计
- 参考轨迹
- 墙距

### 4.3 低频（10 Hz ~ 20 Hz）
这些标签与状态可低频记录：

- 实验模式
- 风环境标签
- 电池状态
- 任务编号

---

## 5. 时间同步要求

这是整套方案最关键的工程点之一。

如果以下数据不同步，后面很难正确计算残差：

- IMU
- 位姿 / 速度估计
- 控制输入
- 电机转速
- 左右墙距离

### 5.1 最低要求
所有日志必须统一使用**同一个系统时间戳**。

### 5.2 更推荐做法
- 由飞控主循环时间戳驱动
- 每条数据写入时都带 `t`
- 同步到同一时基后再导出 CSV

### 5.3 不推荐做法
- 各模块各自记本地时间
- 事后只按序号对齐

---

## 6. 推荐的 ROS 工程接入方式

如果你的实机项目是 ROS/ROS1，建议新增一个独立日志节点，例如：

- `state_logger_node`

它负责：

1. 订阅状态话题
2. 订阅控制与参考话题
3. 订阅墙距 / 环境话题
4. 做时间对齐
5. 同步写 CSV
6. 同时保留 rosbag 原始记录

### 6.1 推荐订阅的话题（示例）
下面是示例命名，具体按你的工程改。

```text
/mavros/local_position/pose
/mavros/local_position/velocity_local
/mavros/imu/data
/reference/trajectory
/controller/cmd
/motor_speed
/corridor/left_distance
/corridor/right_distance
/system/flight_mode
/system/battery
```

### 6.2 推荐的消息同步方式
- 高频状态：以 IMU 或主控循环为主时钟
- 其余量：取最近时间戳数据
- 写日志前统一打包成一个 `sample`

---

## 7. 在实机上为什么要采这些量

### 7.1 为了算残差
后续 near-wall 扰动辨识不是直接看“轨迹偏了多少”，而是看：

- 横向加速度残差
- 垂向加速度残差
- 滚转角加速度残差

对应定义可以写成：

```latex
a_y^{\mathrm{res}}(t)=a_y^{\mathrm{meas}}(t)-a_y^{\mathrm{nom}}(t)
```

```latex
a_z^{\mathrm{res}}(t)=a_z^{\mathrm{meas}}(t)-a_z^{\mathrm{nom}}(t)
```

```latex
\alpha_x^{\mathrm{res}}(t)=\alpha_x^{\mathrm{meas}}(t)-\alpha_x^{\mathrm{nom}}(t)
```

其中：

- `a_y^{\mathrm{meas}}(t)`：实测横向加速度
- `a_y^{\mathrm{nom}}(t)`：标称模型下的横向加速度
- `\alpha_x^{\mathrm{meas}}(t)`：实测滚转角加速度
- `\alpha_x^{\mathrm{nom}}(t)`：标称模型下的滚转角加速度

### 7.2 为了算墙距激活量
你的模型需要无量纲墙距，因此必须采左右墙距离。

如果机体中心到左右墙的距离分别为 `d_L(t)` 和 `d_R(t)`，横向力臂为 `l_a`，单桨半径为 `R`，则净空为：

```latex
g_L(t)=d_L(t)-(l_a+R),\qquad g_R(t)=d_R(t)-(l_a+R)
```

无量纲墙距为：

```latex
\xi_L(t)=\frac{g_L(t)}{R},\qquad \xi_R(t)=\frac{g_R(t)}{R}
```

如果没有左右墙距离，就无法构造后续的激活函数。

### 7.3 为了估计横风比
如果你后续要保留横风项，则需要电机转速来计算平均特征转速：

```latex
\chi(t)=\frac{v_c(t)}{\Omega(t)R}
```

其中：

- `v_c(t)`：特征横风速度
- `\Omega(t)`：特征旋翼角速度

即使暂时没有风速计，也建议先把 `\Omega(t)` 采下来，后面至少可以支持“有风标签”分组。

---

## 8. 建议新增的在线派生量

日志里除了原始状态，还建议你在 logger 里直接在线计算几个派生量，后续分析会方便很多。

### 8.1 最小壁距
```latex
d_{\min}(t)=\min(d_L(t),d_R(t))
```

### 8.2 总体近壁强度
如果后面你实现了激活函数，可以直接记：

```latex
w(t)=\max(\phi_L(t),\phi_R(t))
```

### 8.3 跟踪误差
```latex
e_p(t)=p(t)-p_{\mathrm{ref}}(t)
```

```latex
e_v(t)=v(t)-v_{\mathrm{ref}}(t)
```

### 8.4 电机平均转速
```latex
\Omega(t)=\frac{1}{4}\sum_{i=1}^{4}\Omega_i(t)
```

---

## 9. 推荐的实验顺序

### 阶段 A：开阔区基线
目的：分离基础残差底噪

建议做：
- 悬停
- 直线匀速
- 横移
- 小角度滚转激励

### 阶段 B：弱风走廊实验
目的：先辨识墙距相关参数

建议做：
- 中线飞
- 靠左飞
- 靠右飞
- 每组 3 个速度，重复 5 次以上

### 阶段 C：带风标签实验
目的：辨识横风相关参数

建议做：
- 空调关 / 开
- 风扇弱 / 强
- 门关 / 开

---

## 10. 数据采集执行方案

前面的内容解决的是“采什么”，这一节补充“具体怎么采、怎么组织、采完怎么判断能不能用于辨识”。

### 10.1 采集前准备清单
每次正式飞行前，建议固定检查以下项目：

- 确认 `state_logger_node`、控制节点、参考轨迹节点都已启动
- 确认左右墙距离话题已正常发布：
  - `/corridor/left_distance`
  - `/corridor/right_distance`
- 确认所有模块使用同一时间基
- 确认本次实验 `exp_id`、速度档位、轨迹类型、风环境标签已填写
- 确认电池编号、电压区间、载荷配置已记录
- 确认走廊宽度、地图区域编号、起点位置与参考轨迹版本已记录
- 确认安全员、飞手、上位机记录员分工明确

如果左右墙距离不是现成话题，建议先由 `wall_distance_estimator` 在线发布，再由 logger 直接订阅，不要把墙距放到离线脚本里事后硬算。

### 10.2 单架次采集流程
建议每一架次都采用统一流程，避免后处理时不同实验段落难以切分：

1. 启动 rosbag 和 CSV 记录，先静止记录 `3 s ~ 5 s`
2. 起飞后在安全高度短暂停留，记录一段稳态悬停
3. 执行当次参考轨迹，保持单一实验目的：
   - 要么测基线
   - 要么测近壁
   - 要么测风标签
4. 轨迹结束后再次悬停 `3 s ~ 5 s`
5. 降落后先停止控制，再停止 logger
6. 立刻补录备注：
   - 是否有人工接管
   - 是否出现碰撞/擦墙
   - 是否存在定位跳变、墙距丢失、控制饱和

这种“静止段 + 悬停段 + 任务段 + 悬停段”的结构，对后面做时间切片、零偏估计和异常剔除都很有帮助。

### 10.3 推荐的首轮采集矩阵
如果当前目标是尽快支持 near-wall 参数辨识，第一轮建议优先采以下组合：

| 阶段 | 轨迹/位置 | 速度档位 | 风标签 | 重复次数 |
| --- | --- | --- | --- | --- |
| A | 开阔区悬停 | 0 | 关风 | 5 |
| A | 开阔区直线匀速 | 低 / 中 / 高 | 关风 | 各 5 |
| A | 开阔区横移 | 低 / 中 | 关风 | 各 5 |
| B | 走廊中线 | 低 / 中 / 高 | 弱风或无风 | 各 5 |
| B | 靠左通行 | 低 / 中 / 高 | 弱风或无风 | 各 5 |
| B | 靠右通行 | 低 / 中 / 高 | 弱风或无风 | 各 5 |
| C | 中线 / 靠左 / 靠右 | 中速优先 | 风扇弱 / 强、空调开 / 关 | 各 3~5 |

如果时间有限，建议至少先完成：

- 阶段 A 全部
- 阶段 B 的中线、靠左、靠右三组

只做这两阶段，通常就已经足够开始拟合墙距激活和均值扰动项。

### 10.4 单次采集建议时长
为了兼顾统计稳定性和飞行风险，建议：

- 单次稳态悬停：`15 s ~ 30 s`
- 单次直线通行：覆盖完整走廊一趟，最好包含进场、稳态、出场
- 单次实验总时长：`20 s ~ 60 s`
- 每种条件下至少保留 `5` 架次有效样本

相比做很长的一次飞行，更推荐做多次短而干净的重复实验，因为后续辨识更依赖“同条件重复统计”，而不是单条长轨迹。

### 10.5 文件命名与元数据
建议每次飞行生成统一命名的 bag、csv 和元数据文件，例如：

```text
20260413_roomA_exp023_stageB_left_v0.8_windLow_bat03_take02.bag
20260413_roomA_exp023_stageB_left_v0.8_windLow_bat03_take02.csv
20260413_roomA_exp023_stageB_left_v0.8_windLow_bat03_take02.yaml
```

其中建议至少编码以下信息：

- 日期
- 场地编号
- `exp_id`
- 实验阶段 `stageA/B/C`
- 轨迹类型或贴墙侧
- 速度档位或目标速度
- 风环境标签
- 电池编号
- 第几次重复

元数据文件中建议额外补充：

- 飞手/记录员
- 参考轨迹版本
- 控制模式
- 是否人工接管
- 是否有效样本
- 异常说明

### 10.6 数据质检规则
不是所有飞行数据都应该直接进入辨识。建议导出后先跑一轮质量检查，至少检查：

- 时间戳是否单调递增
- IMU、位姿、控制输入、墙距是否存在长时间缺失
- 左右墙距离是否落在合理范围内，是否频繁跳变
- 电机转速或 ESC 是否存在持续饱和
- 参考轨迹是否完整，是否能对齐到任务段
- 是否发生人工接管、碰撞、急停

建议的处理原则：

- 发生碰撞、急停、人工接管的样本不要删除，保留 bag，但标记为 `invalid_for_id`
- 仅局部缺测但主任务段完整的样本，可标记为 `usable_with_care`
- 只有时间同步完整、墙距可靠、控制链闭环完整的样本，才标记为 `valid_for_id`

### 10.7 数据采集相关工程工作拆解
如果要把这一块真正落地，建议按下面顺序推进：

1. `state_bridge`：统一桥接位姿、速度、IMU、飞控模式、电池等基础状态
2. `wall_distance_estimator`：在线输出 `d_L`、`d_R`、`d_min`、`e_center`
3. `state_logger_node`：完成多话题同步、CSV 写盘、rosbag 保留
4. `start_logging.sh`：自动生成 `exp_id`、目录、文件名
5. `export_csv.py`：把原始 bag 导出成辨识可直接使用的字段表
6. `check_log_quality.py`：自动检查缺失率、时间同步、范围异常，并输出 `valid/invalid` 标签

建议先不要把“高保真后处理”塞进第一版。第一版最重要的是把采集链路稳定下来，确保每一架次都能留下结构一致、可对齐、可筛选的数据。

---

## 11. 建议的项目目录结构

```text
flight_project/
├── src/
│   ├── controller/
│   ├── estimator/
│   ├── corridor_distance/
│   └── state_logger/
├── logs/
│   ├── rosbag/
│   ├── csv/
│   └── meta/
├── config/
│   └── logger_topics.yaml
└── scripts/
    ├── start_logging.sh
    ├── export_csv.py
    └── check_log_quality.py
```

---

## 12. logger_topics.yaml 示例

```yaml
imu_topic: /mavros/imu/data
pose_topic: /mavros/local_position/pose
vel_topic: /mavros/local_position/velocity_local
ref_topic: /reference/trajectory
cmd_topic: /controller/cmd
motor_topic: /motor_speed
left_wall_topic: /corridor/left_distance
right_wall_topic: /corridor/right_distance
mode_topic: /system/flight_mode
battery_topic: /system/battery
log_rate_hz: 100
save_csv: true
save_rosbag: true
```

---

## 13. 最低可行版本（先把这些接进去）

如果你现在时间紧，最少先保证接入以下 8 类数据：

1. 位置  
2. 速度  
3. 姿态  
4. 角速度  
5. 控制输入  
6. 电机转速或 ESC 输出  
7. 左右墙距离  
8. 参考轨迹  

只要这 8 类量有了，后面就已经能做：

- 墙距激活相关分析
- 横向残差计算
- 滚转力矩残差估计
- 时间相关性估计

---

## 14. 验收标准

状态采集模块加进去以后，至少要满足下面这几条：

- 每条日志都有统一时间戳
- IMU、位姿、控制、墙距能在同一时间轴上对齐
- 单次飞行结束后能自动生成：
  - rosbag
  - csv
- csv 中能直接恢复：
  - `d_L`
  - `d_R`
  - `p,v,R,\omega`
  - `u`
  - `\Omega_i`
  - `p_{\mathrm{ref}},v_{\mathrm{ref}}`

---

## 15. 这一步加进去以后，后面能做什么

状态采集模块完成后，下一步就可以做：

1. 基线残差提取  
2. 墙距激活参数辨识  
3. 均值侧向力增益 `A_F` 辨识  
4. 均值附加力矩增益 `A_M` 辨识  
5. 波动标准差辨识  
6. 时域相关参数 `\rho` 辨识  
7. 回仿真更新扰动环境  

---

## 16. 一句话总结

这套状态采集模块的目标不是“多记录点数据”，而是：

**把实机飞行过程变成一个可用于 near-wall 扰动辨识的可回放、可分解、可统计的数据源。**

只要你把上面这些状态采集完整，后面 real-to-sim 的闭环就能真正建立起来。
