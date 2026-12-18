# UAV Aero Stability Control

面向近壁飞行气动干扰下的无人机稳定性控制项目。该仓库从原始 NavRL 工程中精简出本人完成无人机气动扰动建模、RL 增强 MPC 控制、训练评估和 ROS1/PX4 端到端部署所需的核心文件。

## 项目定位

本项目不是通用导航项目，核心目标是提升无人机在近壁飞行、横流和随机气动力/力矩扰动下的稳定性与轨迹保持能力。

训练侧基于 Isaac Sim / OmniDrones 构建并行仿真环境，在窄通道内模拟：

- 近壁气动包络效应
- 横流与阵风扰动
- AR(1) 时间相关气动力/力矩噪声
- 传感噪声和初始状态扰动

控制侧对比三类方案：

- `nominal MPC`：无 RL 的基线控制器
- `RL residual force`：第一代方案，RL 对 nominal 控制输出做残差补偿
- `RL-MPC cost adaptation`：第二代方案，RL 输出 7 维 MPC 参数，在线调整控制器权重、安全偏置和速度约束

部署侧将训练得到的策略导出为 ONNX，并接入 ROS1 + MAVROS + PX4 Offboard 链路，实现从仿真训练到实机验证的闭环。

## 主要工作

- 构建近壁气动扰动仿真模型，根据墙距、桨盘半径、横流速度和桨尖速度计算无量纲气动强度，并生成外部气动力和力矩。
- 实现批量 MPC 控制器，支持轨迹预瞄、速度/加速度限幅、近壁风险评估和安全横向偏置。
- 基于 PPO 训练 RL 策略，输入 14 维低维状态与 LiDAR 特征，输出控制增强动作。
- 完成两代 RL 控制方案对比：残差力补偿方案追求扰动抑制性能，参数自适应方案强调安全性、可解释性和实机部署可控性。
- 搭建 ROS1 实机部署包，支持状态桥接、观测构造、ONNX 推理、MPC setpoint 生成、安全过滤和 MAVROS Offboard 发布。
- 实现 `offboard_hover`、`pure_mpc`、`mpc_rl` 三种运行模式，支持从悬停验证到 RL-MPC 的逐级上线。
- 建立 preflight check、debug topic、rosbag/CSV/meta 日志采集工具链，用于 sim2real 分析和实机调参。

## 量化结果

以气动扰动下的 nominal MPC 为 baseline：

- RL 残差补偿在正式评估中将平均横向偏差从 `0.120 m` 降至 `0.106 m`，降低约 `11.6%`。
- RL 残差补偿在正式评估中将最大横向偏差从 `0.185 m` 降至 `0.168 m`，降低约 `9.0%`。
- RL 残差补偿在训练后期 episode 统计中将平均横向偏差从 `0.123 m` 降至 `0.025 m`，降低约 `79.5%`。
- RL-MPC 参数自适应在训练后期 episode 统计中将平均横向偏差从 `0.123 m` 降至 `0.053 m`，降低约 `57.3%`。
- RL-MPC 参数自适应在训练后期 episode 统计中将最大横向偏差从 `0.185 m` 降至 `0.084 m`，降低约 `54.3%`。

更完整的实验对比见 [experiments/baseline_comparison.md](experiments/baseline_comparison.md)。

## 仓库结构

```text
.
├── training/
│   ├── cfg/                         # Isaac Sim 训练配置
│   ├── config/                      # 数据记录 topic 配置
│   └── scripts/
│       ├── simulation/              # 走廊环境、近壁气动力和坐标变换
│       ├── control/                 # 仿真批量 MPC
│       ├── learning/                # PPO 与训练组件
│       ├── evaluation/              # 仿真评估和飞行指标
│       └── telemetry/               # 日志采集、导出和质量检查
├── deployment/
│   └── navrl_real_ros1/             # ROS1 + MAVROS + PX4 部署包
├── docs/                            # real2sim、部署和工作总结文档
├── experiments/                     # 四组 baseline 对比结果
├── SC-MPC/                          # 独立的 ROS1 吸力补偿 MPC 项目
├── patches/                         # 第三方依赖的轻量补丁
└── setup/                           # 环境安装脚本
```

训练、评估、热重载和日志工具的命令行入口仍位于 `training/scripts/`。实机源码目录见 [ROS1 部署说明](deployment/navrl_real_ros1/README.md#layout)。

[SC-MPC](SC-MPC/README.md) 来自 [RoboticsPolyu/SC-MPC](https://github.com/RoboticsPolyu/SC-MPC)，导入版本为 [`b548076`](https://github.com/RoboticsPolyu/SC-MPC/commit/b548076b492b500180a8024a48dd0a09866e33fc)。该目录保留上游源码和构建说明。

## 多机协作

每台机器单独克隆一份工作副本。

```bash
git clone https://github.com/Red-nosed-clown/uav-aero-stability-control.git
cd uav-aero-stability-control
```

开始新任务前同步 `main`，再为该任务创建分支。

```bash
git switch main
git pull --ff-only
git switch -c update-training-docs
```

提交改动后用 `git push -u origin update-training-docs` 上传分支，在 GitHub 上发起合并请求。合并后，各工作副本切回 `main` 并运行 `git pull --ff-only`。

## 运行说明

训练入口：

```bash
cd training
python scripts/train.py
```

导出 ONNX：

```bash
python deployment/navrl_real_ros1/scripts/export_actor_onnx.py \
  --checkpoint logs/your_run/checkpoint_xxx.pt \
  --output deployment/navrl_real_ros1/models/actor.onnx \
  --normalization-output deployment/navrl_real_ros1/models/normalization.json
```

ROS1/PX4 部署：

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=offboard_hover
roslaunch navrl_real_ros1 pure_mpc.launch
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=mpc_rl
```

## 第三方依赖说明

本仓库没有上传完整 `third_party/` 目录。训练依赖 Isaac Sim、OmniDrones、Orbit、TorchRL/TensorDict 等原始依赖。本人对第三方代码的少量适配改动保存在：

```text
patches/third_party_uav_overrides.patch
```

复现时请先按原 NavRL/OmniDrones 环境安装依赖，再应用该 patch。

## License

本项目基于原 NavRL 工程整理，保留原 MIT License。

`SC-MPC/` 按上游的 [GNU GPL 第 3 版许可证](SC-MPC/LICENSE) 分发。
