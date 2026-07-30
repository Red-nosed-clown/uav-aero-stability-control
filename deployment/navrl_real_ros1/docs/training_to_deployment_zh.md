# NavRL 训练到部署中文说明

这份说明回答一个最容易混淆的问题：

**`navrl_real_ros1` 里的 RL 还要不要训练？**

答案是：

**要训练，但训练不在这个 ROS 包里做。**

这个 ROS 包只负责部署推理，不负责 PPO 训练。

## 1. 先说结论

现在整个项目分成两部分：

### 1.1 仿真训练侧

位置在原来的训练工程里：

- [env.py](/home/pc/NavRL/isaac-training/training/scripts/env.py)
- [ppo.py](/home/pc/NavRL/isaac-training/training/scripts/ppo.py)
- [train.py](/home/pc/NavRL/isaac-training/training/scripts/train.py)

这一部分负责：

- 搭建 Isaac 仿真环境
- 跑 PPO 训练
- 学出 RL actor
- 保存 checkpoint

### 1.2 ROS 部署侧

位置在这个新包里：

- [policy_runtime.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/policy_runtime.py)
- [controller_node.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/controller_node.py)
- [mpc_core.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/mpc_core.py)

这一部分负责：

- 读取传感器和 MAVROS 状态
- 构造与训练一致的 observation
- 加载训练好的 ONNX actor
- 在线推理出 7 维 `cost_params`
- 交给 MPC 使用
- 把高层 setpoint 发给 PX4 Offboard

所以：

**训练在旧工程里，部署在新工程里。**

## 2. 为什么这里不训练

从代码就能看出来。

在 [policy_runtime.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/policy_runtime.py) 里，只有：

- `infer()`
- `safe_zero_action()`
- ONNX 加载
- 动作限幅、低通、步长限制

没有这些训练组件：

- optimizer
- loss
- backward
- update
- replay buffer

也就是说，这里只有**推理 runtime**，没有**训练 loop**。

## 3. 这套 RL 在部署里是怎么介入的

当前部署侧不是“RL 直接控电机”，而是：

```text
观测 -> RL actor -> 7维 cost_params -> MPC -> 高层 setpoint -> PX4
```

RL 输出的是 7 维参数：

1. `cost_delta_q_y`
2. `cost_delta_q_v`
3. `cost_delta_r_u`
4. `cost_w_left`
5. `cost_w_right`
6. `cost_w_emergency`
7. `cost_w_speed`

这些参数会在 [mpc_core.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/mpc_core.py) 里影响：

- MPC 的 `Q/R` 权重
- `safe_bias_y`
- `speed_scale`
- `dynamic_max_speed_xy`
- `dynamic_max_acc_xy`

所以 RL 在这里的角色是：

**在线调 MPC 行为，而不是替代 MPC。**

更完整的说明可以看：

- [rl_mpc_dataflow.md](/home/pc/NavRL/isaac-training/navrl_real_ros1/docs/rl_mpc_dataflow.md)

## 4. 当前正确的工程流程

现在最合理的流程是下面这四步。

### 第一步：在仿真里训练 RL

在原来的训练工程里训练：

```bash
python3 training/scripts/train.py
```

或者用你已有的训练脚本、配置和 checkpoint 恢复方式继续训练。

目标是得到一个训练好的 actor。

### 第二步：导出 actor

把训练好的 actor 导出成 ONNX，用于 ROS 部署。

当前导出脚本是：

- [export_actor_onnx.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/scripts/export_actor_onnx.py)

现在它已经支持当前这版 PPO actor 的真实导出逻辑：

- 读取训练 checkpoint
- 提取 `policy_state_dict`
- 重建训练侧的 LiDAR 编码器、特征 MLP 和 actor head
- 导出成部署侧使用的 ONNX
- 同时写出 `normalization.json`

但这里仍然有一个边界要注意：

- 当前训练流程里没有单独保存 `state_mean/state_std`
- 所以导出脚本写出的 `normalization.json` 默认是 **identity normalization**

这不是 bug，而是因为当前训练 actor 本来就是直接吃原始 14 维状态。

可以直接用的示例命令是：

```bash
python3 navrl_real_ros1/scripts/export_actor_onnx.py \
  --checkpoint logs/your_run/checkpoint_xxx.pt \
  --output navrl_real_ros1/models/actor.onnx \
  --normalization-output navrl_real_ros1/models/normalization.json
```

导出环境还需要安装：

- `onnx`

否则脚本会直接提示无法导出。

### 第三步：把导出结果放到部署包

部署时模型文件放在：

- [actor.onnx](/home/pc/NavRL/isaac-training/navrl_real_ros1/models/actor.onnx)
- [normalization.json](/home/pc/NavRL/isaac-training/navrl_real_ros1/models/normalization.json)

其中：

- `actor.onnx` 是推理模型
- `normalization.json` 是状态归一化参数

### 第四步：在 ROS 包里运行部署

例如：

```bash
roslaunch navrl_real_ros1 sitl_offboard.launch mode:=mpc_rl
```

此时才会真正启用 RL 推理。

## 5. 如果现在不训练 RL，会发生什么

如果你现在不训练，部署侧还是能跑，但分两种情况。

### 5.1 跑 `pure_mpc`

这时完全不用 RL。

控制链路就是：

```text
观测 -> MPC -> PX4
```

### 5.2 跑 `mpc_rl`

这时表面上启用了 RL 模式，但如果下面任意一个条件不满足：

- `onnxruntime` 没装好
- `actor.onnx` 不存在
- `actor.onnx` 是空文件
- 推理超时
- 推理报错

那么 [policy_runtime.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/policy_runtime.py) 会自动回退成：

```text
cost_params = [0, 0, 0, 0, 0, 0, 0]
```

这时效果上就接近：

**RL 名义上打开了，但实际上没有真正参与控制。**

## 6. 你现在最应该怎么理解这个包

这个新包不是“训练项目”，而是“部署项目”。

它解决的是这些问题：

- 如何在 ROS1/MAVROS/PX4 环境里复现训练时的 observation
- 如何把训练好的 actor 放进来推理
- 如何让 RL 安全地作为 MPC 上层调参器工作
- 如何在推理失效时自动回退到 `pure_mpc`

它不解决的是：

- PPO 在哪里训练
- PPO loss 怎么设计
- checkpoint 在仿真里怎么继续优化

这些还在原来的训练工程里完成。

## 7. 现在最现实的下一步

如果你想把这条链完全打通，最关键的下一步不是继续改 ROS 控制循环，而是：

**用真实 checkpoint 导出一个可部署的 ONNX，并在 SITL 里先跑通 `mpc_rl`。**

也就是把：

```text
训练侧 checkpoint -> ONNX 导出 -> 部署侧加载 -> SITL 验证
```

完整走一遍。

## 8. 一句话总结

最简洁的理解就是：

```text
原工程负责把 RL 训练出来，
新 ROS 包负责把训练好的 RL 用起来。
```
