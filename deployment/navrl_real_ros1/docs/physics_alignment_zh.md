# NavRL 训练侧机体参数、部署侧 MPC 与参数辨识说明

这份说明回答几个容易混在一起的问题：

- 训练侧的机体物理参数到底在哪里定义，真正影响了什么？
- 部署侧的 MPC 控制器和训练侧的机体物理参数之间，到底是什么关系？
- 为什么 `navrl_real_ros1` 里又单独放了一份部署参数，看起来像把物理参数“隔离”了？
- 如果目标是实机落地，到底要不要先做完整机体物理参数辨识？
- 部署侧的日志链能不能用于参数辨识，适合辨识什么，不适合辨识什么？

这份文档的目标不是只给一个结论，而是把当前仓库里的代码边界讲清楚，让你后面改参数、做辨识、调训练和部署时知道应该动哪一层。

## 1. 先说结论

最重要的结论可以先压缩成 6 句话：

1. 训练侧的机体物理参数是存在的，而且已经真正接入了训练环境和训练内环控制。
2. 这些参数的主入口在 [training/cfg/drone.yaml](/home/pc/NavRL/isaac-training/training/cfg/drone.yaml)。
3. 部署侧当前的 `mpc_core.py` 是一个高层双积分预览控制器，不是完整刚体动力学控制器。
4. 所以训练侧机体物理参数与部署侧 MPC 的关系，目前主要是**间接关系**，不是自动共享同一动力学模型。
5. 对当前项目，第一阶段更重要的是“高敏感参数对齐 + 部署侧有效残差辨识”，而不是一上来做完整机体动力学全辨识。
6. `navrl_real_ros1` 里把参数单独放一层，更多是**训练/部署工程解耦**，不是说物理参数不重要。

## 2. 当前工程是怎么分层的

当前项目大体可以分成两部分：

### 2.1 仿真训练侧

主要位置：

- [training/scripts/env.py](/home/pc/NavRL/isaac-training/training/scripts/env.py)
- [training/scripts/batch_mpc.py](/home/pc/NavRL/isaac-training/training/scripts/batch_mpc.py)
- [training/scripts/ppo.py](/home/pc/NavRL/isaac-training/training/scripts/ppo.py)
- [training/cfg/drone.yaml](/home/pc/NavRL/isaac-training/training/cfg/drone.yaml)

这一侧负责：

- 创建 Isaac/OmniDrones 仿真环境
- 定义机体参数和环境参数
- 运行标称控制器、内环控制器和仿真动力学
- 用 PPO 训练 actor

### 2.2 ROS 部署侧

主要位置：

- [src/controller_node.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/controller_node.py)
- [src/mpc_core.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/mpc_core.py)
- [src/policy_runtime.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/policy_runtime.py)
- [src/offboard_sender.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/offboard_sender.py)
- [configs/deploy_real.yaml](/home/pc/NavRL/isaac-training/navrl_real_ros1/configs/deploy_real.yaml)

这一侧负责：

- 读取 MAVROS / ROS 状态
- 构造和训练一致的 observation
- 加载训练好的 ONNX actor
- 在线生成 7 维 `cost_params`
- 用部署侧 MPC 生成高层参考
- 通过 MAVROS 把高层 setpoint 发给 PX4

## 3. 训练侧机体物理参数在哪里

当前训练侧机体参数的直接入口在 [training/cfg/drone.yaml](/home/pc/NavRL/isaac-training/training/cfg/drone.yaml)：

```yaml
drone:
  model_name: "hummingbird"
  mass_kg: 1.08
  axis_distance_m: 0.15
  rotor_radius_m: 0.045
  inertia_override: []
```

这些字段的含义可以简单理解成：

- `mass_kg`
  整机质量。
- `axis_distance_m`
  机体尺度和力臂尺度。
- `rotor_radius_m`
  单桨半径，主要用于近壁相关无量纲量。
- `inertia_override`
  如果已有真实惯量，可直接覆盖默认惯量。

### 3.1 这些参数如何进入训练环境

在 [training/scripts/env.py](/home/pc/NavRL/isaac-training/training/scripts/env.py) 里，`_apply_drone_param_overrides()` 会把这些值真正写进 `self.drone.params`：

- 覆盖 `mass`
- 覆盖 `l`
- 按比例修改 `rotor_configuration.arm_lengths`
- 覆盖或估算 `inertia`

也就是说，这些参数不是只存在于配置文件里，它们会真正改变仿真机体。

### 3.2 训练侧默认底层资产是什么

如果你只看 `drone.yaml`，会看到 `model_name: "hummingbird"`。这说明训练底层依然使用 OmniDrones 的 `hummingbird` 资产作为起点：

- [third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.yaml](/home/pc/NavRL/isaac-training/third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.yaml)

这个资产里默认带了：

- `mass`
- `inertia`
- `drag_coef`
- `rotor_configuration.arm_lengths`
- `force_constants`
- `moment_constants`
- `max_rotation_velocities`

因此，当前训练侧的真实情况不是“完全从零定义一架真机”，而是：

```text
OmniDrones 默认 hummingbird 资产
  + training/cfg/drone.yaml 的覆盖项
```

这也是为什么现在你虽然已经能对齐 `mass / axis_distance / inertia`，但电机和桨盘相关参数未必已经完全对齐真机。

## 4. 训练侧机体参数实际影响了什么

这是最重要的部分之一。

### 4.1 影响训练环境中的机体动力学

质量、惯量、力臂这些参数首先会改变仿真机体本身的动态响应。

这包括：

- 垂向推力需求
- 姿态变化快慢
- 横滚/俯仰修正能力
- 同样控制量下的实际加速度响应

### 4.2 影响训练中的标称控制器和内环控制器

训练侧这条控制链并不是只有一个高层 MPC，而是：

```text
参考轨迹
  -> BatchIPC_MPC
  -> LeePositionController / AttitudeController
  -> 电机命令
  -> 仿真动力学
```

其中：

- [training/scripts/batch_mpc.py](/home/pc/NavRL/isaac-training/training/scripts/batch_mpc.py) 接收 `mass` 和 `uav_params`
- [third_party/OmniDrones/omni_drones/controllers/lee_position_controller.py](/home/pc/NavRL/isaac-training/third_party/OmniDrones/omni_drones/controllers/lee_position_controller.py) 会直接使用：
  - `mass`
  - `inertia`
  - `rotor_configuration`
  - `force_constants`
  - `max_rotation_velocities`

换句话说，训练侧的机体物理参数不仅影响仿真世界，还影响控制器本身看到的“可控性”和“机动性”。

### 4.3 影响近壁相关观测和无量纲量

在 [training/scripts/env.py](/home/pc/NavRL/isaac-training/training/scripts/env.py) 中，`arm_length` 和 `rotor_radius_m` 还会影响：

- 机体到墙面的净空
- `xi = g / R` 这类近壁无量纲量

所以 `rotor_radius_m` 不只是一个视觉上“看起来次要”的参数，它会改变 near-wall 观测和扰动建模中的几何尺度。

## 5. 部署侧 MPC 当前到底是什么

当前部署侧的主控制器在 [src/mpc_core.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/mpc_core.py)。

这份代码有几个关键特征：

### 5.1 它是高层双积分模型

当前部署侧的状态模型大体是：

```text
state = [position, velocity]
control = [ax, ay, az]
```

它使用的离散矩阵只由 `dt` 构成，没有显式刚体动力学项。

### 5.2 它有 `mass` 字段，但当前并未真正进入控制计算

在 [configs/deploy_real.yaml](/home/pc/NavRL/isaac-training/navrl_real_ros1/configs/deploy_real.yaml) 和 [src/mpc_core.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/mpc_core.py) 里都能看到 `mass: 1.08`。

但就当前实现而言：

- `mass` 没有进入 `A/B` 矩阵
- 没有进入推力映射
- 没有进入姿态或力矩分配

所以当前部署侧 `MPCController` 更像是：

```text
高层参考整形器 / 预览控制器
```

而不是：

```text
完整四旋翼刚体动力学控制器
```

### 5.3 它的核心功能是什么

部署侧 MPC 当前主要做这几件事：

- 生成 `preview_pos / preview_vel`
- 根据 RL 的 `cost_params` 调节 `Q/R`
- 在近壁情况下生成 `safe_bias_y`
- 根据风险生成 `speed_scale`
- 输出高层预览指令

### 5.4 最后发给 PX4 的是什么

在 [src/offboard_sender.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/src/offboard_sender.py) 里，最终通过 MAVROS 发送的是：

- `position`
- `velocity`
- `yaw`

加速度字段在当前发送逻辑里被忽略。

这意味着当前真机执行链更像：

```text
部署侧高层 MPC
  -> MAVROS PositionTarget
  -> PX4 内环
  -> 真机
```

而不是：

```text
部署侧直接输出推力/力矩/电机命令
```

## 6. 训练侧机体参数和部署侧 MPC 的关系是什么

这个问题最容易混淆，所以这里单独拆开讲。

### 6.1 直接关系：当前比较弱

如果你问的是：

**“训练侧把 `mass / inertia / arm_length` 改了，部署侧 `mpc_core.py` 的动力学模型会不会自动跟着变？”**

当前答案是：

**不会。**

原因很简单：

- 训练侧使用的是仿真机体参数 + 训练内环 + 电机级执行
- 部署侧使用的是高层双积分 MPC + PX4 内环

这两条链路不是一套共享的低层动力学模型。

### 6.2 间接关系：当前很强

如果你问的是：

**“训练侧机体参数会不会影响部署效果？”**

当前答案是：

**会，尤其会影响 `mpc_rl` 模式。**

因为 RL actor 是在训练侧学出来的。它学到的不是“真理”，而是：

```text
在这套训练机体参数 + 训练内环响应 + 训练环境扰动下，
哪一组 7 维 cost_params 更有利
```

所以训练机体如果和真机偏差很大，actor 学到的“调 MPC 习惯”就可能不适合真机。

### 6.3 对不同部署模式的影响程度不同

#### `pure_mpc`

影响较小。

因为 `pure_mpc` 根本不走 RL actor，只使用部署侧手写 MPC 和部署参数。

这时训练侧机体参数不会直接决定部署控制结果。

#### `mpc_rl`

影响明显。

因为 RL actor 输出的 `cost_params` 是训练出来的，而这些参数会继续作用到部署侧 MPC。

所以这里的关系是：

```text
训练机体参数
  -> 影响 actor 学到的 cost_params 习惯
  -> 影响部署时 cost_params 是否适合真机
```

## 7. 为什么 `navrl_real_ros1` 要单独放一套参数

这不是说训练侧物理参数不重要，而是工程边界不同。

### 7.1 部署包需要独立运行

`navrl_real_ros1` 是 ROS 部署包，它的运行环境是：

- ROS1
- MAVROS
- PX4
- 真机或 SITL

它不应该依赖 Isaac 仿真和 OmniDrones 内部结构才能工作。

因此部署侧必须单独保存：

- 话题名
- 安全限幅
- 运行模式
- 调试开关
- 日志几何参数
- 部署 MPC 参数

### 7.2 部署侧当前控制层级比训练侧更高

训练侧当前控制更深入到底层执行和动力学。

部署侧当前更多负责：

- 高层 setpoint 生成
- 风险自适应
- 与 PX4 Offboard 接口对接

因此部署侧配置里就算出现了 `mass`，也不代表它已经是完整物理控制器那种“必须精确共享整机参数”的状态。

### 7.3 参数隔离更多是工程解耦，不是物理解耦

更准确地说：

- 训练侧参数决定“你是按什么飞机训练出来的”
- 部署侧参数决定“训练出来的东西在 PX4/ROS 这边怎么接和怎么保护”

这两边应该关联，但当前代码并不是自动共用一份动力学实现。

## 8. 现在有没有必要做完整机体物理参数辨识

当前阶段不一定有必要。

### 8.1 为什么不建议一开始就追求完整辨识

如果你当前部署侧还停留在：

- 高层 `PositionTarget`
- PX4 内环接管姿态和推力
- RL 只输出 `cost_params`

那么很多底层参数即使你辨识出来，也不会直接映射到当前部署控制公式里。

例如：

- `kf`
- `km`
- 电机时间常数
- 更细的桨盘气动参数

这些对“完整动力学模型”很重要，但对“当前高层部署控制器”未必是第一优先级。

### 8.2 当前更适合做什么

当前更适合的做法是：

1. 先把高敏感骨架参数尽量对齐
2. 再在部署侧辨识有效残差和外扰

这里的“高敏感骨架参数”通常包括：

- `mass`
- `axis_distance / arm_length`
- `inertia` 量级
- `rotor_radius`

### 8.3 什么叫“有效残差”

在当前部署链路下，部署侧看到的残差往往不是“纯空气动力残差”，而是这些东西的合成：

- 未建模外扰
- 机体参数失配
- PX4 内环闭环效应
- 命令延迟和响应限幅

这类残差未必适合直接还原成“唯一真实物理参数”，但对控制落地仍然很有价值。

## 9. 部署侧日志链能不能做参数辨识

可以，但要明确它更擅长什么。

### 9.1 当前已经支持的辨识采集链

当前部署包里已经包含了：

- [scripts/state_logger_node.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/scripts/state_logger_node.py)
- [scripts/export_identification_csv.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/scripts/export_identification_csv.py)
- [scripts/check_log_quality.py](/home/pc/NavRL/isaac-training/navrl_real_ros1/scripts/check_log_quality.py)
- [docs/data_collection.md](/home/pc/NavRL/isaac-training/navrl_real_ros1/docs/data_collection.md)

也就是说，部署侧不是完全不考虑辨识，相反，它已经具备了“辨识导向的数据采集能力”。

### 9.2 它更适合辨识什么

当前更适合辨识：

- 近壁扰动包络
- 风扰模型
- 有效侧向附加力
- 有效附加力矩
- 有效时间相关参数
- 标称模型与真机之间的有效残差

### 9.3 它不太适合直接辨识什么

在当前默认部署链路里，不太适合直接、稳定地辨识：

- 完整 `Ixx/Iyy/Izz`
- `kf / km`
- 电机时间常数
- 真实混控矩阵

原因是当前部署侧并不直接控制这些底层量，PX4 内环把中间很多动力学细节吸收掉了。

## 10. 当前最值得优先对齐的参数

下面这张表更适合实际操作。

| 参数 | 当前优先级 | 原因 |
|---|---|---|
| `mass` | 很高 | 直接影响垂向平衡、可达加速度、训练闭环响应 |
| `axis_distance / arm_length` | 很高 | 影响机体尺度、力臂、惯量缩放和近壁几何关系 |
| `inertia_override` | 高 | 影响姿态响应快慢和训练内环表现 |
| `rotor_radius_m` | 高 | 影响 near-wall 几何无量纲量 `xi` |
| `force_constants / moment_constants / max_rotation_velocities` | 中 | 对底层动力学重要，但当前部署侧不会直接使用 |
| `drag_coef` | 中到低 | 会影响高速段和阻尼，但在当前阶段通常可先 lump 到残差里 |

## 11. 推荐的工程路线

这部分是最实用的建议。

### 阶段 A：先对齐训练侧骨架参数

优先把训练侧 [training/cfg/drone.yaml](/home/pc/NavRL/isaac-training/training/cfg/drone.yaml) 对齐到真机：

- `mass_kg`
- `axis_distance_m`
- `rotor_radius_m`
- `inertia_override`（如果已有可信数据）

这一步的目标不是完美复刻真机，而是避免训练 actor 建立在一架“尺度都不对”的飞机上。

### 阶段 B：先把部署侧 `pure_mpc` 调顺

先不要急着打开 `mpc_rl`。

先用 [configs/deploy_real.yaml](/home/pc/NavRL/isaac-training/navrl_real_ros1/configs/deploy_real.yaml) 调顺：

- `preview_time`
- `max_speed_xy / max_speed_z`
- `max_acc_xy / max_acc_z`
- `q_pos_* / q_vel_* / r_acc_*`
- 起飞缓升和 tracking ramp 相关参数

目标是：

- `offboard_hover` 稳
- `pure_mpc` 稳
- 基础高层参考和 PX4 闭环配合合理

### 阶段 C：用部署侧日志链采集数据

等 `pure_mpc` 稳定后，再用部署侧 logger 采：

- IMU
- 位置、速度、姿态
- 墙距
- nominal 量
- 可选的 thrust / motor / body-rate 相关量

这一步的目标是为残差辨识和 real-to-sim 回标提供实机数据基础。

### 阶段 D：先做有效残差辨识

这一步更现实，也更适合当前链路。

重点不是先恢复完整刚体模型，而是先得到：

- near-wall 有效扰动模型
- 风扰模型
- 延迟和限幅
- 标称模型与真机之间的有效误差项

### 阶段 E：只有在更低层控制时，再推进完整物理辨识

如果后面你准备把部署控制往下沉，例如：

- 发 `AttitudeTarget`
- 自己管 thrust / attitude
- 甚至研究电机级或姿态级控制

那么这时完整物理参数辨识的重要性会迅速上升。

## 12. 什么时候必须做更完整的物理参数辨识

下面几种情况会明显推动你往“完整机体参数辨识”走：

### 12.1 你要做更低层的物理一致控制

例如：

- 几何控制
- 基于 thrust + attitude 的控制
- body-rate 控制
- 推力/力矩级控制

### 12.2 你发现同一个残差模型不泛化

例如：

- 换速度范围后失效
- 换载荷后失效
- 换电池电压后失效
- 换姿态机动强度后失效

这通常说明“残差里 lump 进去的东西太多了”，需要把底层物理参数分离出来。

### 12.3 你想提升 sim-to-real 可解释性

如果你的目标不只是“能飞”，还包括：

- 明确知道为什么真机和仿真不同
- 能把辨识结果回标到仿真资产
- 能解释不同工况下的差异来源

那就要逐步走向更细的动力学参数辨识。

## 13. 一句话回答几个常见疑问

### 13.1 训练侧机体物理参数和部署侧 MPC 有关联吗

有，但当前主要是**间接关联**。

- 对 `pure_mpc`，关联较弱
- 对 `mpc_rl`，关联明显

### 13.2 部署侧去辨识参数是否不可行

不是不可行。

更准确地说：

- 适合做有效残差/扰动辨识
- 不太适合在当前默认链路下直接恢复完整机体底层物理参数

### 13.3 是否有必要一开始就辨识完整机体物理参数

当前阶段通常没有必要。

更推荐先做：

```text
高敏感参数对齐
  + 部署侧有效残差辨识
```

### 13.4 如果不做完整辨识，残差会不会不准

残差可能不是“纯扰动”，而是：

- 扰动
- 参数失配
- PX4 闭环效应
- 延迟/限幅

的混合项。

但对于当前控制落地目标，这类“有效残差”仍然是有价值的。

## 14. 当前最实用的落地建议

如果现在要推进项目，我建议按下面顺序做：

1. 对齐训练侧 `mass_kg / axis_distance_m / rotor_radius_m`
2. 如果可能，补上 `inertia_override`
3. 先把部署侧 `pure_mpc` 调稳
4. 跑部署侧 logger，采 near-wall 与风扰数据
5. 先做有效残差辨识，不急着恢复完整刚体参数
6. 等真正开始做更低层控制时，再补完整物理辨识链

## 15. 最简短总结

最简洁的理解可以写成下面这句话：

```text
训练侧机体参数决定 RL 是按什么飞机学出来的，
部署侧参数决定这个 actor 和 MPC 在真机/PX4 上怎么被安全地用起来。
当前阶段最值得做的是骨架参数对齐和有效残差辨识，
而不是一开始就追求完整机体物理参数全辨识。
```
