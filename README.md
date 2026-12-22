# UAV Aero Stability Control

无人机贴墙巡检时，近壁吸力会把机体拉向墙面。模型预测控制（MPC）能否根据墙距提前补偿吸力？当真实吸力与模型不一致时，能否用最近的飞行响应修正预测？本仓库用单墙飞行实验比较这两种方法。

**从单墙实验开始**。先用 CPU 检查轨迹和坐标，再用 Isaac Sim 比较普通 MPC、SC-MPC 和两种残差方案。只想看结果，可直接查看[闭环统计](experiments/sc_mpc/comparison.csv)、[同轨迹力预测误差](experiments/sc_mpc/force_replay.csv)和[实验设计与假设](docs/sc_mpc_ai_improvement_design.md)。

| 想做什么 | 入口 | 用途 |
| --- | --- | --- |
| 快速查看论文轨迹 | [sc_mpc_paper.py](training/scripts/evaluation/sc_mpc_paper.py) | CPU 三维简化模型，支持沿墙圆和上下巡检 |
| 在 Isaac 中比较四种控制器 | [sc_mpc_native.py](training/scripts/evaluation/sc_mpc_native.py) | **主实验**，每个控制周期调用上游单点因子图和 GTSAM 求解器 |
| 理解吸力和控制方向 | [sc_mpc_single_wall.py](training/scripts/evaluation/sc_mpc_single_wall.py) | CPU 上的 Y–Z 平面简化实验 |
| 单独检查 PhysX 场景与内环 | [sc_mpc_isaac.py](training/scripts/evaluation/sc_mpc_isaac.py) | 使用预计算的线性反馈增益，结果单独统计 |
| 查看原作者的 ROS 工程 | [SC-MPC/](SC-MPC/README.md) | 上游源码、配置与构建说明，已随仓库收录 |
| 继续原 NavRL 走廊训练与部署 | [训练入口](training/scripts/train.py) · [ROS1 部署说明](deployment/navrl_real_ros1/README.md) | 独立的 PPO 训练、ONNX 导出和 PX4 接口 |

## 1. 先用 CPU 检查轨迹

克隆后进入 `training/`。第 1～4 节命令均在这里运行。已有 NavRL 环境可直接使用。只跑 CPU 示例时，Python 环境装好 NumPy、SciPy 和 Matplotlib 即可。

```bash
git clone https://github.com/Red-nosed-clown/uav-aero-stability-control.git
cd uav-aero-stability-control/training
export ISAACSIM_PATH="$HOME/isaac-sim"
conda activate NavRL
python -B scripts/evaluation/sc_mpc_paper.py --trajectory circle
```

打开 `logs/paper_circle/trajectory_3d.png` 查看轨迹，打开 `tracking.png` 查看跟踪误差。将 `circle` 改成 `vertical` 可运行按论文图 10(c) 关键点近似的上下巡检轨迹。两种 CPU 示例都使用简化控制器。

圆轨迹按论文图 6 重建，位于 X–Z 平面，圆心高度 1.2 m，半径 0.5 m。实验设定 8 s 一圈。参考质心在 Y = 0，墙面在 Y = 0.21 m，吸力沿 +Y 指向墙。水平机体半宽约 0.16 m，因此 **5 cm 指涵道外缘到墙的净空**。跟踪误差衡量质心偏离参考值的程度，碰墙判定还要考虑机体倾斜。

## 2. 构建 SC-MPC 求解器和残差策略

已验证环境为 Linux、Conda 环境 `NavRL`、Python 3.10 和 Isaac Sim 2023.1.0。运行主实验需要可供 Isaac Sim 使用的 NVIDIA GPU。刚体仿真使用 PhysX CPU 求解器。

- 系统工具需要 Git、G++、`/usr/bin/cmake`、Ninja、Boost 和 Eigen3 开发文件。
- Python 需要 NumPy、SciPy、Matplotlib、PyYAML 和 PyTorch。单墙实验可独立运行，无需启动 ROS 或安装完整的 OmniDrones 训练工程。
- 首次构建需要联网下载固定版本 GTSAM 4.0.3。脚本将它安装在 `training/logs/gtsam403/`。已有该版本的本地构建时会跳过安装。

```bash
bash scripts/evaluation/native_scmpc/install_gtsam.sh
python -B scripts/evaluation/native_scmpc/build.py
python -B scripts/evaluation/native_scmpc/residual.py
(cd scripts/evaluation && python -B -m native_scmpc.check)
```

构建和训练分别生成 `logs/native_scmpc/solver` 和 `logs/native_scmpc/actor.npz`。最后一条命令应显示 `PASS 24 组零残差`，检查残差为零时控制量和下一步速度能否与基线一致。换机器后请重新构建，仓库不包含编译产物和模型权重。

### 四组控制器有什么区别

| 日志中的名称 | MPC 预测中的近壁作用 |
| --- | --- |
| `MPC` | 预测中关闭吸力，仿真环境仍施加吸力 |
| `SC-MPC` | 根据预测墙距计算标称吸力 |
| `SC + mean` | 在标称模型上加最近 8 帧法向力残差的均值 |
| `SC + PPO` | 用相同 8 帧历史，通过 PPO 策略估计一个法向力残差 |

[残差估计器](training/scripts/evaluation/native_scmpc/residual.py)用带噪的仿真 IMU 比力、姿态和已知墙面估算法向扰动，扣除标称值。历史不足 8 帧时输出零。两组残差均限幅至 ±0.75 N。[求解器](training/scripts/evaluation/native_scmpc/solver.cpp)把这一个数用于本次预测窗口内各步的速度因子，电机端不再叠加补偿。

PPO 在低阶模拟器中训练，随机化吸力强度、范围、滞后、横风和噪声。Isaac 评估时固定策略参数。当前使用仿真真值位姿和已知墙面，尚未接入真实 MID360 点云或激光惯性里程计。文档中的 15 维机载观测仍是后续方案。

## 3. 在 Isaac Sim 运行单墙实验

在新终端进入本仓库的 `training/`，按实际安装位置设置 `ISAACSIM_PATH`。若 NavRL 的激活脚本已加载 Isaac 环境，跳过下面注释中的手动加载命令。

```bash
export ISAACSIM_PATH="$HOME/isaac-sim"
conda activate NavRL
# 若激活环境时没有加载 Isaac Sim，请取消下一行注释
# source "$ISAACSIM_PATH/setup_conda_env.sh"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$ISAACSIM_PATH/kit/testlibs"

LD_PRELOAD="$ISAACSIM_PATH/kit/libcarb.so" python -B -u scripts/evaluation/sc_mpc_native.py \
  --profile paper --horizons 60 --scales 1.3 --seeds 0
```

这条命令运行一个强吸力条件下的四组对照。默认无界面，追加 `--gui` 可打开视窗。查看 `logs/isaac_native/paper_N60_gain1.3_seed0/` 中的 `summary.json`、`tracking.csv` 和 `tracking.png`。每组条件的首个种子还会保存 `replay.usda`，可用 Isaac Sim 打开并播放时间轴。

本机复跑示例时，MPC 和 SC-MPC 分别在第 39、65 步终止，两种残差方案都完成了 800 步。可先检查 `summary.json` 中各组的 `completed` 和 `steps`，再比较误差。

| 参数 | 含义 |
| --- | --- |
| `--profile vicon` | 读取[原 MPC 配置](SC-MPC/config/ctrl_param_fpv_MPC_vicon.yaml)，质量 0.979 kg，质心起效距离 0.33 m，平移坐标使墙面对齐 |
| `--profile paper` | 图 6 重建条件，质量 1 kg，外缘起效距离 0.10 m，折算为质心距离 0.26 m |
| `--horizons 20 60` | 控制周期 0.01 s，原配置 20 步预看 0.2 s，扩展实验 60 步预看 0.6 s |
| `--scales 0.7 1 1.3` | 仅缩放环境吸力增益，控制器和策略看不到该倍率 |
| `--seeds 0 1 2` | 三组随机种子，同一条件下四种方法共用扰动序列 |
| `--gap 0.05 --period 8` | 水平姿态参考外缘净空（m）和圆轨迹周期（s） |

**复现范围**　[构建脚本](training/scripts/evaluation/native_scmpc/build.py)从上游 [JPCM.cpp](SC-MPC/GTSAMIntegration/JPCM.cpp) 提取单点建图函数，编译[原动力学因子](SC-MPC/GTSAMIntegration/factors.cpp)，读取 [controller.cpp](SC-MPC/src/controller.cpp) 中的优化参数。Isaac 侧提供未来参考序列、真值状态和独立的推力与角速度内环。实验覆盖求解核心与重建场景，未运行原 ROS 参考缓冲、融合定位、PX4 油门映射或实飞链路。

## 4. 重跑全部对照并核对结果

沿用第 3 节的终端环境。下列命令共运行 96 回合。同名条件会覆盖上一次输出，汇总脚本会读取结果目录内所有条件。若保留过其他实验，请给仿真和两个汇总命令指定相同的绝对路径 `--out`，使用空目录。

```bash
LD_PRELOAD="$ISAACSIM_PATH/kit/libcarb.so" python -B -u scripts/evaluation/sc_mpc_native.py \
  --profile vicon --horizons 20 --scales 1 1.3 --seeds 0 1 2
LD_PRELOAD="$ISAACSIM_PATH/kit/libcarb.so" python -B -u scripts/evaluation/sc_mpc_native.py \
  --profile paper --horizons 20 60 --scales 1 1.3 0.7 --seeds 0 1 2
(cd scripts/evaluation && python -B -m native_scmpc.summarize && python -B -m native_scmpc.replay)
```

**原配置 20 步**下，`vicon` 和 `paper` 的所有测试都提前终止。标称吸力下，SC-MPC 平均分别在 0.28 s 和 0.43 s 终止。两种残差都未解决这一问题。这一结果仅适用于当前重建的闭环。

**延长至 60 步**后，`paper` 组得到下表结果。数值是三个种子的整圈 Y 方向跟踪 RMSE 均值，单位 cm，越小越好。仅三次全部完成才报告均值。净空非正或接触力超过 0.0001 N 即终止该回合。

| 环境吸力倍率 | MPC | SC-MPC | SC + mean | SC + PPO |
| --- | ---: | ---: | ---: | ---: |
| 0.7 | 0/3 完成 | 1.284 | **0.692** | 0.782 |
| 1.0 | 0/3 完成 | 1.274 | 1.029 | **1.014** |
| 1.3 | 0/3 完成 | 0/3 完成 | 1.451 | **1.267** |

![强吸力下四种控制器的跟踪曲线，图 6 重建条件，60 步，倍率 1.3，种子 0](experiments/sc_mpc/paper_N60_gain1.3_seed0.png)

强吸力下，两种残差都完成了三次整圈，PPO 的平均跟踪误差更小。再把两种估计器放在同一批轨迹上逐帧比较，历史均值在三种倍率下的力预测误差都更小。**整圈跟踪精度和力预测精度需分别评价**。

运行后在 `logs/isaac_native/` 下对照 [comparison.csv](experiments/sc_mpc/comparison.csv) 和 [force_replay.csv](experiments/sc_mpc/force_replay.csv)。前者记录完成数、时长、跟踪误差和净空，后者记录 14,400 个同轨迹样本的法向力预测 RMSE（N）。仓库只保存汇总表和上图，逐步日志与回放在本地生成。

## 5. NavRL 走廊训练与 ROS1 部署

走廊任务使用 [Isaac 环境](training/scripts/simulation/)、[批量 MPC](training/scripts/control/) 和 [PPO](training/scripts/learning/)，模拟近壁气动力、横流、阵风与时序噪声。早期方案直接补偿控制输出，参数自适应方案使用 14 维状态与 LiDAR 特征，输出 7 个代价、安全偏置和速度相关参数。两者的训练指标见[走廊基线对比](experiments/baseline_comparison.md)，与上面的单墙实验分开统计。

完整训练依赖 Isaac Sim、OmniDrones、Orbit、TorchRL 和 TensorDict。仓库省略了完整 `third_party/`，需先配置原 NavRL 依赖，再按[补丁说明](patches/README.md)应用适配修改。以下命令从仓库根目录运行，导出前将检查点路径换成实际文件。

```bash
(cd training && python scripts/train.py)
python deployment/navrl_real_ros1/scripts/export_actor_onnx.py \
  --checkpoint training/logs/your_run/checkpoint_xxx.pt \
  --output deployment/navrl_real_ros1/models/actor.onnx \
  --normalization-output deployment/navrl_real_ros1/models/normalization.json
```

[ROS1 部署包](deployment/navrl_real_ros1/README.md)提供 `offboard_hover`、`pure_mpc` 和 `mpc_rl` 模式，包含 MAVROS 接口、安全过滤和飞行前检查。请按部署文档配置并验证 SITL。单墙实验的 `actor.npz` 与这里的 ONNX 策略接口不同，不能直接互换。数据采集与回放见 [real2sim 操作指南](docs/real2sim_operation_guide.md)。

## 6. 多机协作与许可证

每台机器各自克隆仓库，按第 2 节构建本地依赖。开始新任务前，在工作区干净的情况下同步主分支，再创建任务分支。

```bash
git switch main
git pull --ff-only
git switch -c update-wall-model
# 修改、检查并提交后上传该分支
git push -u origin update-wall-model
```

通过 GitHub 合并后，在其他机器上切回 `main` 并执行 `git pull --ff-only`。更新记录见 [CHANGELOG.md](CHANGELOG.md)。

原 NavRL 工程保留 [MIT License](LICENSE)。[SC-MPC](SC-MPC/README.md) 收录自 [RoboticsPolyu/SC-MPC 的 b548076](https://github.com/RoboticsPolyu/SC-MPC/commit/b548076b492b500180a8024a48dd0a09866e33fc)，上游源码采用 [GNU GPL v3](SC-MPC/LICENSE)。
