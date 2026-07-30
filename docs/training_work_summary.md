# NavRL 实机部署项目说明（给 Codex 的开发规范）

## 1. 目标

基于当前 `scripts/` 目录中的仿真训练工程，新建一个**独立的 ROS1 + MAVROS + PX4 实机项目**，用于把现有的 **MPC + RL 调参** 架构安全迁移到实机。

当前策略不是直接输出电机命令，而是输出 **7 维 cost_params** 去调节 MPC。这个设计要保留，因为它比端到端电机控制更安全、更可解释。

新项目的核心目标是：

- 保留现有 RL actor 的功能：输入观测，输出 7 维 `cost_params`
- 保留现有 MPC 的核心逻辑：风险评估、安全偏置、速度缩放、MPC 加速度求解、preview reference 构造
- **不要**把仿真执行器链路原样搬过去
- 在实机项目中，MPC 最终输出应为 **PX4 Offboard 可接收的高层 setpoint**，而不是电机推力
- 支持三种模式：
  - `offboard_hover`
  - `pure_mpc`
  - `mpc_rl`
- 任何异常都必须能立即回退到 `pure_mpc` 或人工接管

---

## 2. 当前工程中必须继承的内容

当前代码位于 `scripts/`，关键文件如下：

- `scripts/batch_mpc.py`
  - 当前包含 `BatchIPC_MPC`
  - 包含安全风险评估、safe_bias_y、speed_scale、dynamic_max_acc_xy、preview_pos/preview_vel、MPC acceleration 计算
  - 当前最后还调用了 `LeePositionController` 输出 `motor_cmd`
- `scripts/env.py`
  - 当前定义了训练环境、状态构造、解析 LiDAR、奖励、done 逻辑
  - 当前 observation 由：
    - `state`（14维）
    - `lidar`（1 x vbeams x hbeams）
  - 当前 action 为 7 维 `cost_params`
- `scripts/ppo.py`
  - 当前 PPO/actor 网络定义
  - actor 使用 `state + lidar cnn feature` 输出 7 维 action
- `scripts/train.py`
  - 当前训练入口
- `scripts/eval.py`
  - 可参考其推理调用方式

---

## 3. 当前仿真工程里不能直接照搬到实机的部分

以下逻辑**不能直接进实机主链路**：

1. `LeePositionController`
2. `drone.apply_action(...)`
3. OmniDrones / Isaac Sim / TorchRL 依赖
4. 解析走廊 LiDAR 的仿真几何实现
5. 仿真 root_state 真值直接读取方式

原因：

- 实机是 PX4 控制内环和电机，不应由伴随计算机直接下发仿真电机命令
- 实机观测来自 ROS topic，不来自 Isaac Sim 真值
- LiDAR 必须来自真实传感器或真实点云处理结果

---

## 4. 实机项目的总架构

新项目建议命名为：

- `navrl_real_ros1`

推荐目录结构：

```text
navrl_real_ros1/
├─ README.md
├─ requirements.txt
├─ configs/
│  ├─ deploy.yaml
│  ├─ topics.yaml
│  └─ safety.yaml
├─ launch/
│  ├─ sitl_offboard.launch
│  ├─ real_offboard.launch
│  └─ pure_mpc.launch
├─ models/
│  ├─ actor.onnx
│  └─ normalization.json
├─ scripts/
│  ├─ export_actor_onnx.py
│  ├─ sanity_check_obs.py
│  └─ replay_log_inference.py
├─ src/
│  ├─ state_bridge.py
│  ├─ wall_distance_estimator.py
│  ├─ obs_builder.py
│  ├─ policy_runtime.py
│  ├─ mpc_core.py
│  ├─ controller_node.py
│  ├─ offboard_sender.py
│  ├─ mode_manager.py
│  └─ safety_filter.py
└─ msg/
   ├─ ObservationDebug.msg
   ├─ ControllerDebug.msg
   └─ WallMetrics.msg
```

---

## 5. 新项目中每个模块的职责

### 5.1 state_bridge.py

职责：

- 订阅 ROS1 / MAVROS / 传感器状态
- 统一成控制器可读的内部状态

建议订阅的 topic：

- `/mavros/state`
- `/mavros/local_position/odom`
- `/mavros/imu/data`
- `/scan` 或 `/points_raw` 或已有墙距估计 topic
- 可选：`/mavros/local_position/pose`
- 可选：`/mavros/local_position/velocity_local`

输出内部数据：

- position
- velocity
- attitude (roll/pitch/yaw)
- body rates 或 angular velocity
- 当前飞控模式、解锁状态
- 左右墙距离 / 最小墙距 / 中线偏差相关中间量

---

### 5.2 wall_distance_estimator.py

职责：

- 从真实 LiDAR/点云中估计：
  - `dist_left`
  - `dist_right`
  - `min_wall_distance`
  - `e_center`
- 第一版允许实现成简单稳健版本，不追求复杂感知

要求：

- 不依赖仿真几何真值
- 有缺失值保护
- 有上下界裁剪
- 支持调试可视化输出

---

### 5.3 obs_builder.py

职责：

- 根据当前真实状态和参考轨迹构造 RL observation
- 尽量复用当前 `env.py` 中的状态定义顺序

当前仿真中的 14 维 `state` 为：

1. `rpos_unit_g[0]`
2. `rpos_unit_g[1]`
3. `rpos_unit_g[2]`
4. `distance_2d`
5. `distance_z`
6. `vel_g[0]`
7. `vel_g[1]`
8. `vel_g[2]`
9. `dist_left`
10. `dist_right`
11. `e_center`
12. `d_margin`
13. `current_speed`
14. `risk_score`

要求：

- 顺序必须和训练时一致
- 单位必须清晰
- 必须支持归一化
- 必须提供 debug 输出，打印/发布每一维的值

对于 `lidar`：

- 如果第一版要复用当前 actor 网络，则必须把真实激光数据转换成与训练时同形状的 tensor：
  - shape = `(1, lidar_vbeams, lidar_hbeams)`
- 如果短期难以做好 LiDAR 对齐，可实现一个 `state_only` 的 fallback 版本，允许先跑纯 MPC 或后续替换策略

---

### 5.4 policy_runtime.py

职责：

- 加载导出的 actor 模型（优先 ONNX）
- 输入 obs，输出 7 维 `cost_params`
- 对输出做：
  - clamp
  - 变化率限制
  - 低通滤波

要求：

- 不引入训练框架依赖
- 只保留推理所需最小依赖
- 有超时保护
- 推理失败时返回安全默认值（例如全零 action）

输出 action 命名：

1. `cost_delta_q_y`
2. `cost_delta_q_v`
3. `cost_delta_r_u`
4. `cost_w_left`
5. `cost_w_right`
6. `cost_w_emergency`
7. `cost_w_speed`

---

### 5.5 mpc_core.py

职责：

- 从当前 `scripts/batch_mpc.py` 中抽取**与实机有关的核心控制逻辑**
- 必须保留：
  - `compute_wall_risk(...)`
  - `_compute_adaptive_targets(...)`
  - `_compute_mpc_acceleration(...)`
  - `_build_preview_reference(...)`
- 必须去掉：
  - `LeePositionController`
  - 电机推力输出
  - Isaac Sim / OmniDrones 依赖

新的 `MPCController.forward(...)` 目标输出改为：

```python
{
  "adapted_target_pos": ...,
  "adapted_target_vel": ...,
  "accel_cmd": ...,
  "preview_pos": ...,
  "preview_vel": ...,
  "safe_bias_y": ...,
  "speed_scale": ...,
  "risk_score": ...,
  "dynamic_max_speed_xy": ...,
  "dynamic_max_acc_xy": ...,
}
```

不要返回电机命令。

---

### 5.6 safety_filter.py

职责：

- 对 controller 输出进行最终保护

至少包含：

- setpoint 位置/速度/加速度限幅
- 变化率限幅
- 近墙时额外保守策略
- 观测丢失保护
- RL 推理失败保护
- 超时保护

要求：

- 一旦保护触发，必须有日志输出
- 能把系统切回 `pure_mpc`

---

### 5.7 mode_manager.py

职责：

- 管理模式切换：
  - `offboard_hover`
  - `pure_mpc`
  - `mpc_rl`
- 提供服务或参数接口切换模式
- 支持：
  - 启动默认纯安全模式
  - 禁用 RL
  - 恢复 RL

---

### 5.8 offboard_sender.py

职责：

- 通过 MAVROS 持续发送 Offboard setpoint
- 管理 arm / mode 切换
- 监控 PX4 状态

第一版推荐发送：

- `PositionTarget`（local NED / local frame）
- 优先采用：
  - 位置 setpoint
  - 速度前馈
- 暂不建议第一版直接发电机、角速度或过底层控制指令

要求：

- 按固定频率持续发送 setpoint
- 支持 arm 前预发送 setpoint
- 有清晰的状态日志

---

## 6. 从当前文件到新项目的映射关系

### 当前 `scripts/batch_mpc.py`

拆分为：

- `src/mpc_core.py`
- 少量公共函数可放 `src/utils/` 或同文件内

保留逻辑：

- 风险计算
- 目标自适应偏置
- 动态速度/动态加速度限制
- preview reference
- MPC acceleration 计算

删除逻辑：

- `LeePositionController`
- `motor_cmd` 输出

---

### 当前 `scripts/env.py`

拆分职责到：

- `src/obs_builder.py`
- `src/wall_distance_estimator.py`
- `src/controller_node.py`

保留/复用内容：

- 14维 observation 的构造逻辑
- 风险分数构造思路
- 参考轨迹相关逻辑（如果适用于实机）

删除内容：

- IsaacEnv
- reward / done / reset
- drone.apply_action
- 仿真特有的解析雷达和随机扰动注入

---

### 当前 `scripts/ppo.py`

拆分为：

- `scripts/export_actor_onnx.py`
- `src/policy_runtime.py`

保留：

- actor 网络结构
- lidar feature extractor（如果继续使用）
- 输出动作顺序

删除：

- critic
- PPO update
- optimizer
- loss
- 训练逻辑

---

### 当前 `scripts/train.py`

不直接迁移。

只参考：

- checkpoint 加载方式
- actor/feature_extractor 的 state_dict 组织方式

---

## 7. controller_node.py 的核心行为

`controller_node.py` 是整个实机项目的大脑。

职责：

1. 从 `state_bridge` 获取当前状态
2. 从 `obs_builder` 获取 obs
3. 若模式为 `pure_mpc`：
   - 直接给 `cost_params = None` 或全零
4. 若模式为 `mpc_rl`：
   - 调 `policy_runtime` 得到 7 维 `cost_params`
5. 调 `mpc_core.forward(...)` 生成：
   - `preview_pos`
   - `preview_vel`
   - `accel_cmd`
   - `safe_bias_y`
   - `speed_scale`
   - `risk_score`
6. 调 `safety_filter` 做限幅和容错
7. 把最终 setpoint 交给 `offboard_sender`
8. 发布 debug topic

要求：

- 支持固定频率循环，如 20Hz / 30Hz
- 支持推理耗时统计
- 支持当 RL 输出异常时自动切回纯 MPC

---

## 8. 推荐开发阶段

### 阶段 A：最小可运行骨架

目标：

- 建立 ROS1 包
- 建立 launch
- 能订阅 MAVROS 状态
- 能持续发送一个固定悬停点

验收：

- SITL 能切到 Offboard
- 能起飞/悬停
- 能切回手动/Position 模式

---

### 阶段 B：纯 MPC 版本

目标：

- 不接 RL
- 实现 `mpc_core.py`
- 实现 `controller_node.py`
- 控制器输出 `preview_pos + preview_vel`
- 通过 `offboard_sender` 发送

验收：

- SITL 下能稳定跟踪简单参考轨迹
- 真实机体在开阔环境可低速飞行
- 全程可回退

---

### 阶段 C：MPC + RL 小增益版本

目标：

- 接入 `policy_runtime`
- RL 输出仅做轻量调参
- action 先缩放到较小幅值，例如 `0.2 ~ 0.3`

验收：

- RL 不会导致大幅抖动
- RL 关闭/开启行为可观测
- 任何异常能自动回 pure_mpc

---

### 阶段 D：真实 LiDAR 对齐

目标：

- 将真实 LiDAR 数据变成与训练同形状的输入
- 检查 sim2real 差异
- 如需要，可增加滤波、重采样、遮挡补偿

验收：

- 真实输入 shape/范围 与训练一致
- actor 输出不过度异常

---

## 9. 安全要求（必须实现）

必须实现以下安全功能：

1. RC 人工接管
2. Offboard 独立开关
3. setpoint 持续发送与掉线保护
4. RL 输出 clamp
5. RL 输出 slew rate limit
6. 观测异常时禁用 RL
7. 推理异常时禁用 RL
8. 一键切 pure_mpc
9. 模式切换日志
10. 起飞前先在 SITL 和台架验证

---

## 10. 第一版推荐接口策略

第一版请采用：

- **MPC 输出 `preview_pos + preview_vel`**
- 通过 MAVROS 发送高层 setpoint
- 不直接输出电机命令
- 不直接替换 PX4 内环

这是当前项目最安全的落地方式。

---

## 11. 需要 Codex 执行的具体任务

请按照以下顺序开发：

### 任务 1：新建项目骨架

- 新建 ROS1 工程目录 `navrl_real_ros1`
- 按本文档的目录结构创建文件
- 写基础 `README.md`
- 写基础 `requirements.txt`
- 写 `launch/` 文件

### 任务 2：抽取 `mpc_core.py`

- 从 `scripts/batch_mpc.py` 中复制必要逻辑
- 删除所有 Isaac/OmniDrones 依赖
- 删除 `LeePositionController`
- 修改 forward 输出为高层 setpoint 相关量

### 任务 3：实现 `policy_runtime.py`

- 设计 actor 导出接口
- 支持 ONNX 推理
- 支持 action clamp / low-pass / slew-rate-limit

### 任务 4：实现 `obs_builder.py`

- 复现当前 14 维 observation 的顺序
- 提供清晰的 debug 输出
- 预留真实 LiDAR tensor 构造接口

### 任务 5：实现 `controller_node.py`

- 集成 obs_builder / policy_runtime / mpc_core / safety_filter / offboard_sender
- 支持 `offboard_hover / pure_mpc / mpc_rl`
- 加入日志、超时、保护逻辑

### 任务 6：实现 `offboard_sender.py`

- 基于 MAVROS 发布 setpoint
- 支持固定频率持续发送
- 支持模式切换
- 支持 arm 和 Offboard 预发送流程

### 任务 7：实现最小 launch 和 SITL 验证链路

- 先能悬停
- 再能 pure_mpc
- 最后再预留 RL

---

## 12. 编码要求

请遵循以下要求：

- Python 代码尽量清晰、模块化
- 每个文件开头写明职责
- 对关键函数写 docstring
- 所有 topic / 参数 / 阈值尽量配置化
- 不要把所有逻辑塞到一个文件里
- 任何异常都不要 silent fail
- 任何涉及安全回退的逻辑都必须有 warn/error 日志

---

## 13. 明确禁止事项

禁止 Codex 做以下事情：

1. 不要把 `drone.apply_action()` 或电机推力输出逻辑搬进实机项目
2. 不要继续依赖 Isaac Sim runtime
3. 不要在第一版实机中直接输出电机控制
4. 不要把训练框架整个带到部署项目里
5. 不要默认 RL 永远开启
6. 不要省略 safety filter 和模式回退

---

## 14. 给 Codex 的直接执行提示词

请基于当前工作区已有的 `scripts/` 文件，新建一个独立项目 `navrl_real_ros1`，目标是把现有的仿真架构迁移为 ROS1 + MAVROS + PX4 的实机部署项目。

请重点执行以下原则：

- 保留当前“RL 输出 7 维 cost_params 调节 MPC”的总体设计
- 从 `scripts/batch_mpc.py` 中抽取 MPC 核心逻辑，但删除 `LeePositionController` 和任何电机命令输出
- 从 `scripts/env.py` 中提取 14 维 observation 构造逻辑，但删除 reward、done、reset、IsaacEnv、`apply_action`
- 从 `scripts/ppo.py` 中抽取 actor 推理需要的最小部分，做成 `policy_runtime.py`
- 新项目必须包含：`state_bridge.py`、`wall_distance_estimator.py`、`obs_builder.py`、`policy_runtime.py`、`mpc_core.py`、`controller_node.py`、`offboard_sender.py`、`mode_manager.py`、`safety_filter.py`
- 第一版控制输出必须是 PX4 Offboard 可接收的高层 setpoint，不允许直接输出电机命令
- 默认先完成 `offboard_hover` 和 `pure_mpc`，`mpc_rl` 作为可切换模式保留
- 所有安全保护必须显式实现并写日志
- 先保证结构正确、接口清晰、能够 SITL 跑通，再逐步补足实机细节

请先生成目录结构、基础文件和每个模块的代码骨架，再逐步填充核心逻辑。

---

## 15. 额外建议

如果第一版真实 LiDAR 对齐难度过大，可先：

- 做纯 MPC 版本先飞
- 或做一个不依赖 LiDAR CNN 的简化控制版本
- 等基础链路跑通后，再补真实 LiDAR tensor 对齐和 RL actor 实机验证

这比第一次就把完整感知 + RL + 近壁飞行全部塞上去更稳妥。
