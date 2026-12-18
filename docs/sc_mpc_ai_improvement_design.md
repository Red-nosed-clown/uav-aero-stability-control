# 基于实时雷达与 AI 混合补偿的 SC-MPC 改进技术方案

**实机观测约束**。机载传感器为 IMU 和 Livox MID360。拟训练的近壁补偿策略只读取这两路测量及其因果处理结果，字段顺序见第 3.5.1 节。SC-MPC 另需状态估计和轨迹参考。下文为设计方案，当前仓库的 14 维策略仍使用里程计和参考轨迹。

## 1. 背景与改进目标

### 1.1 原版 `SC-MPC` 方案剖析与核心痛点

原版 `SC-MPC`（代码包名 `jpcm`，基于 GTSAM 4 非线性因子图优化实现 $SE(3)$ 模型预测控制）通过在因子图动力学因子 `DynamicsFactorTGyro`（`SC-MPC/GTSAMIntegration/factors.cpp`）中嵌入近壁吸力项，并以 100 Hz 求解未来 15 步（$\Delta t = 0.01\text{ s}$）的总推力与机体系三轴角速度 $U_i = [T_i, \omega_{x,i}, \omega_{y,i}, \omega_{z,i}]^T$ 下发给 PX4 `/mavros/setpoint_raw/attitude`。

结合源码审查，原实现存在以下四项结构性瓶颈：

1. **绑定 Vicon 绝对坐标与单墙假设**：
   原代码在 `factors.cpp` 第 95 行将吸力硬编码为世界系 $Y$ 坐标的函数：
   $$F_{y,\text{suction}} = \mathrm{clip}\big(k(y - D + D_1),\ 0,\ 1.5\big)$$
   参数 $(-k, -D, -D_1)$ 借用 `rotor_drag` 配置传入。该写法强依赖外部动捕给定固定墙面坐标 $D$，无法推广到未知环境、任意朝向斜墙、双侧窄走廊或弯道场景。
2. **硬截断分段线性模型失真且破坏优化平滑性**：
   - 分段线性模型在 $0$ 和 $1.5\text{ N}$ 处存在 $C^0$ 不可导折点，无法刻画真实近壁吸力随净空减小而急剧非线性爬升的特性；
   - 只建模了单一轴向稳态均值力，忽略了近壁附加滚转力矩 $M_x$、垂向耦合 $F_z$、旋翼转速/横流耦合 $\chi$ 以及非定常湍流脉动；
   - **源码缺陷 1（缺失位姿雅可比）**：`vel_err` 依赖位置变量 `p_w_mi`，但 `H1`（对 `pos_i` 的 $9\times 6$ 雅可比）完全漏掉了 $\partial \mathbf{F}_{\text{suction}} / \partial \mathbf{p}_i$，导致 GTSAM `LevenbergMarquardtOptimizer` 在近壁梯度剧变区的线性化方向失准；
   - **源码缺陷 2（质量量纲耦合错误）**：原代码第 109 行写为 `mass_ * r_w_mi.unrotate(vel_j - vel_i + gI_ * dt_ - F_w_suction3 * dt_)`，导致吸力被额外乘以 `mass_`（仅在 $m \approx 1\text{ kg}$ 时近似掩盖，偏离 $1\text{ kg}$ 时动力学比例失真）。
3. **依赖离线/特定工况 LM 参数辨识，泛化能力弱**：
   原方案依赖实验数据用 Levenberg-Marquardt（LM）离线拟合 $(k, D_1)$。一旦机身质量、桨叶转速、飞行速度、墙面材质/几何（单墙变双墙）或背景横流变化，固定辨识参数即发生模型失配，留下显著未建模残差。
4. **因子图控制代价全程静态**：
   原控制器没有根据近壁碰撞风险与未建模残差强度在线调节位置/速度跟踪协方差、控制平滑权重或安全避壁裕度的能力。

---

### 1.2 本方案的核心改进思路

保留 `SC-MPC` 的 **C++ GTSAM $SE(3)$ 非线性因子图控制底座**（维持高控制带宽与公平的学术消融对比基准），对感知、气动建模与自适应控制三层进行重构：

1. **实时机载雷达几何感知（摆脱世界系 $Y$ 轴与 Vicon 墙坐标假设）**：
   从 MID360 三维点云中在线提取周围近壁扇区的**墙面距离 $d_k$ 与指向墙面的单位法向矢量 $\mathbf{n}_k$**，在因子图预测时域内通过线性几何投影推演任意朝向单墙、斜墙或双侧走廊的未来墙距。
2. **无量纲 $C^1$ 平滑气动先验（替代分段线性模型，免精细 LM 辨识）**：
   将桨尖净空无量纲化为 $\xi_k = (d_k - l_a - R)/R$，采用双端导数连续的 $C^1$ 平滑激活包络构造粗略三维气动吸力先验 $\hat{\mathbf{F}}_{\text{prior}}(\mathbf{p}_i)$，修正质量量纲并补齐解析雅可比 `H1`。该先验只需给定数量级合理的粗略名义参数，**彻底放弃针对特定工况的 LM 气动力参数辨识**。
3. **AI 混合补偿与自适应（替代模型辨识，吸收未建模残差 + 调节因子图代价）**：
   - 用 IMU 比力、角速度、MID360 墙距、墙面法向和连续雷达帧的距离变化率刻画近壁运动。策略学习等效扰动补偿，观测端无需知道实际推力或真实气动力。
   - 采用 **10 维混合动作空间**：**前 3 维输出物理残差外力 $\Delta \hat{\mathbf{F}}_{\text{AI}}$** 直接注入 `DynamicsFactorTGyro` 抵消未建模气动力；**后 7 维在线调节 `SC-MPC` 因子图协方差权重、法向安全偏置与速度缩放**。

---

## 2. 系统总体架构

```mermaid
flowchart LR
    subgraph Sensor["机载测量"]
        IMU["IMU 比力、角速度、采样时间"]
        Lidar["MID360 点云、采样时间"]
    end

    IMU --> Sync["时间对齐和外参变换"]
    Lidar --> Sync
    Sync --> WallEst["机体系墙面拟合及跨帧关联"]
    Sync --> Obs["22 维状态和带有效掩码的距离图"]
    WallEst --> Obs
    Obs --> Policy["近壁补偿策略"]
    Policy --> Safety["限幅、滤波和失效处理"]
    IMU --> LIO["机载激光惯性里程计（待接入或核验）"]
    Lidar --> LIO
    LIO --> Transform["按测量时刻转换至世界系"]
    WallEst --> Transform
    Safety --> Transform
    LIO --> FG
    Ref["轨迹参考"] --> FG

    subgraph SCMPC["改进型 SC-MPC 因子图控制层 (C++ GTSAM, 100Hz)"]
        Transform --> Prior["无量纲 C1 平滑气动先验<br/>F_prior(p_i) + 解析雅可比 H1"]
        Transform -- "3D 物理残差力 ΔF_AI" --> DynFactor["改进 DynamicsFactorTGyro<br/>F_total = F_prior + ΔF_AI"]
        Prior --> DynFactor
        Safety -- "7D 协方差缩放 + 法向安全偏置" --> FG["buildJPCMFG 因子图构建<br/>自适应 PriorCov / JerkCov / des_seq"]
        DynFactor --> FG
        FG --> LM["GTSAM LM 非线性因子图求解<br/>U_0 = [T_0, wx_0, wy_0, wz_0]"]
    end

    LM --> PX4["PX4 Offboard<br/>/mavros/setpoint_raw/attitude"]
```

---

## 3. 核心数学模型设计

### 3.1 坐标系约定

- **世界坐标系 $\mathcal{W}$**：ENU（东-北-天，$+z$ 向上，重力补偿向量 $\mathbf{g} = [0, 0, 9.81]^T\text{ m/s}^2$），位姿 $\mathbf{p} \in \mathbb{R}^3$、旋转矩阵 $\mathbf{R}_{WB} \in SO(3)$、线速度 $\mathbf{v} \in \mathbb{R}^3$。
- **机体坐标系 $\mathcal{B}$**：FLU（前 $+x$、左 $+y$、上 $+z$），机体系角速度 $\boldsymbol{\omega}_B = [\omega_x, \omega_y, \omega_z]^T$，集体推力沿机体系 $+z$ 轴 $\mathbf{T}_B = [0, 0, T]^T$（单位 $\text{N}$）。
- **传感器到机体的外参**。固定机体原点于控制模型的质心，标定雷达和 IMU 相对机体的旋转与平移。点云用 $\mathbf q_B=\mathbf R_{BL}\mathbf q_L+\mathbf t_{BL}$ 变换，IMU 向量按其消息坐标系旋转至 $\mathcal B$。已在机体系的消息只做一次轴向核对。IMU 偏离质心时，训练侧按实际安装点模拟转动附加比力。
- **策略与控制器的接口**。策略以机体系表达观测和三维残差力，左、右按机头朝向定义。控制器用估计姿态将力和法向旋转到世界系。第 3.4 节中的 $\mathbf g$ 表示向上的重力补偿向量，实际重力加速度为 $-\mathbf g$。

---

### 3.2 基于实时雷达的任意朝向墙面几何提取

1. **测量几何**。将同一帧 MID360 点云变换至采样时刻的机体系，剔除机身回波、异常点和无效距离。按机体左右选取候选侧墙，在三维点集上鲁棒拟合平面 $\mathbf n_B^T\mathbf q_B=d$。归一化法向并使 $d>0$，得到由机体中心指向墙面的单位法向。按侧向分量、内点数、覆盖范围和拟合误差拒绝地面、顶面和不可靠拟合。每侧至多保留一个可信平面。前方障碍仍可在距离图中出现。
2. **控制器几何**。以雷达帧时间 $t_L$ 的估计位姿为锚点，取 $\mathbf p_0=\hat{\mathbf p}(t_L)$，将 $\mathbf R_{WB}(t_L)\mathbf n_B$ 投影到水平面并归一化得到 $\mathbf n_k$。只对近似竖直且水平投影可靠的墙使用下式。距离 $d_{k,0}$ 与锚点来自同一时刻。平面变化、过期或状态估计失效时停用相应预测。
3. **因子图预测时域内的墙距几何演化**：
   在因子图未来第 $i$ 步预测位置 $\mathbf{p}_i$（$0 \sim 0.15\text{ s}$ 短时域内墙面局部近似为平面），中心到墙面 $k$ 的预测距离为严格线性函数：
   $$d_k(\mathbf{p}_i) = d_{k,0} - \mathbf{n}_k^T (\mathbf{p}_i - \mathbf{p}_0)$$
   当 $\mathbf{p}_i$ 朝墙面 $\mathbf{n}_k$ 方向移动时，$d_k(\mathbf{p}_i)$ 减小。只在同一局部墙面仍有效时使用该预测。左右两侧分开更新。

---

### 3.3 无量纲 $C^1$ 平滑气动吸力先验模型（进 `DynamicsFactorTGyro`）

定义无人机等效旋翼外伸臂长 $l_a$、单桨半径 $R$：

1. **无量纲桨尖净空**：
   $$g_k(\mathbf{p}_i) = d_k(\mathbf{p}_i) - (l_a + R), \qquad \xi_k(\mathbf{p}_i) = \frac{g_k(\mathbf{p}_i)}{R}$$
2. **双端平滑 $C^1$ 激活函数**：
   将无量纲净空归一化到激活区间 $[\xi_{\min}, \xi_{\text{on}}]$：
   $$s_k(\mathbf{p}_i) = \mathrm{clip}\!\left(\frac{\xi_{\text{on}} - \xi_k(\mathbf{p}_i)}{\xi_{\text{on}} - \xi_{\min}},\ 0,\ 1\right)$$
   为消除原 `SC-MPC` 分段线性模型在上下界处的不可导折点，采用三次 Hermite 平滑阶跃（Smoothstep）：
   $$\phi_c(s_k) = 3 s_k^2 - 2 s_k^3, \qquad \phi_c'(s_k) = 6 s_k (1 - s_k)$$
   性质：在 $s_k = 0$（刚进入近壁区 $\xi = \xi_{\text{on}}$）和 $s_k = 1$（强近壁饱和区 $\xi = \xi_{\min}$）处，函数值平滑过渡且一阶导数均为 $0$，全定义域 $C^1$ 连续可微。
3. **三维名义气动先验外力**：
   $$\hat{\mathbf{F}}_{\text{prior}}(\mathbf{p}_i) = \sum_{k=1}^{K} A_{F,\text{nom}}\, \phi_c\big(s_k(\mathbf{p}_i)\big)\, \mathbf{n}_k + A_{z,\text{nom}} \Big(\sum_{k=1}^{K} \phi_c\big(s_k(\mathbf{p}_i)\big)\Big) \mathbf{e}_z$$
   - 由于 $\mathbf{n}_k$ 指向墙面且 $A_{F,\text{nom}} > 0$，水平气动力始终表现为**指向近侧墙面的吸力**；
   - 当处于沿世界 $X$ 轴延伸的对称双墙走廊时，$\mathbf{n}_L = [0, 1, 0]^T,\ \mathbf{n}_R = [0, -1, 0]^T$，上式水平分量自动退化为 $A_{F,\text{nom}}(\phi_L - \phi_R)\mathbf{e}_y$，与 `navigation_env.py` 修复后的近壁吸力方向严格一致；
   - 对位置 $\mathbf{p}_i$ 的解析空间梯度矩阵 $\mathbf{J}_{F,\mathbf{p}}(\mathbf{p}_i) = \frac{\partial \hat{\mathbf{F}}_{\text{prior}}(\mathbf{p}_i)}{\partial \mathbf{p}_i} \in \mathbb{R}^{3\times 3}$ 为：
     $$\mathbf{J}_{F,\mathbf{p}}(\mathbf{p}_i) = \sum_{k=1}^{K} \frac{6\, s_k (1 - s_k)}{R(\xi_{\text{on}} - \xi_{\min})} \big(A_{F,\text{nom}} \mathbf{n}_k + A_{z,\text{nom}} \mathbf{e}_z\big) \mathbf{n}_k^T$$
     （当 $s_k \notin (0, 1)$ 时对应项导数为 $\mathbf{0}$）。

---

### 3.4 改进后的 `DynamicsFactorTGyro` 残差方程与修正雅可比

将名义先验吸力 $\hat{\mathbf{F}}_{\text{prior}}(\mathbf{p}_i)$ 与 AI 输出的世界系残差外力 $\Delta \hat{\mathbf{F}}_{\text{AI},i} = \gamma^i \mathbf{R}_{WB}(t_{\text{AI}}) \Delta \hat{\mathbf{F}}_{\text{AI}}^{\mathcal{B}}$（衰减因子 $\gamma \in (0.9, 1.0]$ 防止长时域过度外推）合并为总外力：
$$\hat{\mathbf{F}}_{\text{total}}(\mathbf{p}_i) = \hat{\mathbf{F}}_{\text{prior}}(\mathbf{p}_i) + \Delta \hat{\mathbf{F}}_{\text{AI},i}$$

修正原 `factors.cpp` 中的质量量纲错误后，9 维动力学因子误差 $\mathbf{e} = [\mathbf{e}_p^T,\ \mathbf{e}_r^T,\ \mathbf{e}_v^T]^T$ 为：

$$\mathbf{e}_p = m \mathbf{R}_i^T \!\left(\mathbf{p}_j - \mathbf{p}_i - \mathbf{v}_i \Delta t + \frac{1}{2}\mathbf{g}\Delta t^2 - \frac{1}{2m}\hat{\mathbf{F}}_{\text{total}}(\mathbf{p}_i)\Delta t^2\right) - \frac{1}{2} \begin{bmatrix}0\\0\\T_i\end{bmatrix} \Delta t^2$$

$$\mathbf{e}_r = \operatorname{Log}\!\big(\mathbf{R}_i^T \mathbf{R}_j\big) - \boldsymbol{\omega}_i \Delta t$$

$$\mathbf{e}_v = m \mathbf{R}_i^T \!\left(\mathbf{v}_j - \mathbf{v}_i + \mathbf{g}\Delta t - \frac{1}{m}\hat{\mathbf{F}}_{\text{total}}(\mathbf{p}_i)\Delta t\right) - \begin{bmatrix}0\\0\\T_i\end{bmatrix} \Delta t$$

补齐对位姿 `pos_i` 的解析雅可比 `H1`（记 `jac_t_posei` $= \frac{\partial \mathbf{p}_i}{\partial \boldsymbol{\xi}_{\text{pose},i}}$）：
- 位置残差对 $\mathbf{p}_i$ 导数：$\frac{\partial \mathbf{e}_p}{\partial \mathbf{p}_i} = -\mathbf{R}_i^T \!\left(m \mathbf{I}_3 + \frac{1}{2}\mathbf{J}_{F,\mathbf{p}}(\mathbf{p}_i)\Delta t^2\right)$
- 速度残差对 $\mathbf{p}_i$ 导数（原代码完全缺失项）：$\frac{\partial \mathbf{e}_v}{\partial \mathbf{p}_i} = -\mathbf{R}_i^T \mathbf{J}_{F,\mathbf{p}}(\mathbf{p}_i)\Delta t$
- 代入链式法则：`Jac_verr_posei = Jac_verr_r * jac_r_posei - _un_rbi * J_F_p * dt_ * jac_t_posei`。

---

### 3.5 AI 隐式残差感知与 10 维混合动作设计

#### 3.5.1 仅用 IMU 与 MID360 构造实机观测

**输入边界**

| 数据 | 实机来源和处理 | 用途 |
| --- | --- | --- |
| 三轴比力和角速度 | 按现有配置优先核验 `/mavros/imu/data` 的 `linear_acceleration`、`angular_velocity` 和 `header.stamp`。若使用雷达内置 IMU，按实际驱动配置话题、单位、时基及外参，固定选用一路 IMU。 | 策略输入。静止水平时检查机体系比力约为 $(0,0,+9.81)$ m/s²、角速度接近零。若驱动输出已去重力的加速度，须换用符合约定的比力源。 |
| 三维点云 | 订阅 MID360 驱动的机载点云，按实际消息选择 `PointCloud2` 或 Livox 自定义格式，保留点时间。硬件话题名和频率以实机录包为准。 | 构造距离图、平面和墙距变化率。 |
| 位姿、速度、参考轨迹 | 位姿和速度可由 IMU 与 MID360 融合的激光惯性里程计（LIO）估计，轨迹由任务模块提供。 | 仅供 SC-MPC 跟踪、坐标变换和安全管理。 |
| 真值与控制量 | 仿真位置、速度、精确墙距、风速、真实外力、转速、真实推力、参考误差、上周期控制指令。 | 不进入新策略输入。仿真真值可用于生成传感器测量、奖励和离线评估。 |

**状态向量**。拟采用 `obs_mode: imu_mid360_22d`，张量 `state[B,22]` 为 float32，以下使用从 0 开始的半开区间。各向量按机体前、左、上排列。

| 索引 | 维数 | 字段及单位 | 计算方法 |
| --- | ---: | --- | --- |
| `[0:3]` | 3 | `fx, fy, fz`，m/s² | 去偏、旋转至机体系并因果滤波的比力，保留静止时的重力支撑分量 |
| `[3:6]` | 3 | `wx, wy, wz`，rad/s | 同一 IMU 的去偏角速度 |
| `[6:13]` | 7 | 左墙 `d, nx, ny, nz, d_dot, valid, rate_valid` | 距离 m，三维单位法向，距离变化率 m/s，平面与变化率各自的有效位 |
| `[13:20]` | 7 | 右墙，顺序同左墙 | 独立拟合、关联和判定有效性 |
| `[20:22]` | 2 | `imu_age, cloud_age`，s | 推理时刻减去各自最近有效测量的采样时间 |

**距离图**。拟采用 `lidar[B,2,4,36]`。以机头为方位角零点，向左为正，在 $[-\pi,\pi)$ 内等分 36 个方位格。将标定后的有效俯仰范围从低到高分成 4 层，训练与实机共用分箱边界。每格第一通道取最近有效回波的接近度 $1-\mathrm{clip}(r/r_{\max},0,1)$，第二通道为有效位。空格两通道均为零。有效掩码保留 MID360 扫描的稀疏性。二维 `/scan` 可用于独立测距检查，无法恢复立体法向和四层点云。

**时间与失效处理**

1. 标定两路时钟偏移。每次推理仅使用已经收到且采样时间不晚于当前时刻的数据。按点时间和陀螺积分校正帧内旋转，记录帧参考时间。若在下一帧点云到达前再次推理，用这段时间的陀螺积分将缓存的法向和点集旋转到当前机体系，再做左右划分与分箱。距离保留原时间戳，不用仿真速度推算平移。若无逐点时间，需在训练和回放中复现相同的帧内畸变。推理频率、雷达实际更新频率和控制频率独立记录。
2. 在两帧之间用陀螺积分对齐法向，检查同侧平面的夹角、距离连续性和拟合质量。仅在同一墙面的两个不同采样时刻计算 $\dot d=(d_j-d_{j-1})/(t_j-t_{j-1})$，接近墙时为负。首次观测、换墙、时间间隔异常时置 `d_dot=0, rate_valid=0`。重复使用同一帧时保留上一次估计并增长帧龄，不重复差分。
3. 单侧拟合失败则该侧 7 项置零，控制器忽略该侧墙项。整帧无有效回波、两侧均无可信墙、IMU 缺失、时间回跳或超时，停用近壁 AI，复位相关历史。雷达过期还须撤销旧墙面先验。时限依据实测周期和延迟设置，按采样时间判定，避免其他话题刷新掩盖掉线。
4. 比力同时包含推力、外力、振动和传感器误差。只用这两路测量无法唯一分离真实推力与气动力，尤其是垂向分量。策略的三维输出按有界等效扰动估计解释，验证时单独比较开启与关闭垂向补偿的效果。

**与现有系统的关系**。现有 `topics_mid360.yaml` 配置了 `/cloud_registered` 和 `/scan`。前者依赖上游配准，后者由点云投影得到。新策略优先使用传感器原始点云经固定外参处理的结果。若使用已配准的单帧点云，须按采样时刻变换回机体系并核验处理延迟，禁止把累计地图或未来帧作为当前测量。

SC-MPC 的 `JPCM_node.cpp` 订阅 `odom`，现有 `run_ctrl.launch` 将它映射到 `/vicon/odom`。仅配 IMU 和 MID360 时，需要接入并验证 LIO，核对位姿、速度坐标系、延迟和退化状态，并检查所选控制分支对 `GT` 的依赖。未确认里程计有效时，可进行观测回放，不能据此判定闭环轨迹跟踪可用。长直走廊中，侧墙距离变化无法提供完整的沿墙速度。

传感器消息格式参考 [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2)。

#### 3.5.2 10 维混合动作空间（Hybrid Action）与到 `SC-MPC` 的精确映射

Actor 网络输出 $\mathbf{a} \in [-1, 1]^{10}$，拆分为**物理残差补偿组（3 维）**与**因子图自适应组（7 维）**：

| 维度 | 符号 | 输出范围与映射公式 | 在 `SC-MPC` 因子图中的作用位置 |
| --- | --- | --- | --- |
| `a[0]` | `res_f_fwd` | $\Delta \hat{F}_{\text{fwd}}^{\mathcal{B}} = F_{x,\max} \cdot a_0$ | 旋转至世界系后注入 `DynamicsFactorTGyro` 的 $\Delta \hat{\mathbf{F}}_{\text{AI}}$，补偿前向风阻/阵风残差 |
| `a[1]` | `res_f_lat` | $\Delta \hat{F}_{\text{lat}}^{\mathcal{B}} = F_{y,\max} \cdot a_1$ | **核心项**：补偿近壁吸力先验失配、横流放大及非定常侧向气动残差 |
| `a[2]` | `res_f_z` | $\Delta \hat{F}_{z}^{\mathcal{B}} = F_{z,\max} \cdot a_2$ | 补偿近壁下洗回流导致的垂向升力损失与推力映射静态偏差 |
| `a[3]` | `delta_q_lat` | $\sigma_{p,\text{lat}} = \sigma_{p,\text{lat},0} \cdot \exp(-0.5 k_{q} a_3)$ | 调节 `buildJPCMFG` 中 `PriorFactor<Pose3>` 沿墙面法向的位置标准差（权重 $Q \propto 1/\sigma^2$） |
| `a[4]` | `delta_q_vel` | $\sigma_{v} = \sigma_{v,0} \cdot \exp(-0.5 k_{v} a_4)$ | 调节 `CONTROL_V_COV`，改变近壁速度阻尼刚度 |
| `a[5]` | `delta_r_u` | $\sigma_{\text{jerk}} = \sigma_{\text{jerk},0} \cdot \exp(-0.5 k_{u} a_5)$ | 调节 `BetForceMoments` 的 `INPUT_JERK_T / M`，抑制近壁高频湍流引发的角速度抖振 |
| `a[6]` | `w_wall_left` | $w_L = 0.5(a_6 + 1) \in [0, 1]$ | 左侧扇区墙面风险响应权重 |
| `a[7]` | `w_wall_right` | $w_R = 0.5(a_7 + 1) \in [0, 1]$ | 右侧扇区墙面风险响应权重 |
| `a[8]` | `w_emergency` | $w_E = 0.5(a_8 + 1) \in [0, 1]$ | 紧急避壁参考偏置门控：$\Delta \mathbf{p}_{\text{safe}} = -k_{\text{bias}} w_E g_{\text{emg}} (w_L r_L \mathbf{n}_L + w_R r_R \mathbf{n}_R)$，叠加到 `des_seq` |
| `a[9]` | `w_speed` | $w_S = 0.5(a_9 + 1) \in [0, 1]$ | 近壁高风险降速缩放因子，压缩 `des_seq` 前馈速度幅值 |

> **安全边界设计**：
> 1. $F_{y,\max}$ 严格限制在机体最大可控侧向力的 $35\% \sim 45\%$ 以内（例如 $1.0\text{ kg}$ 机型取 $F_{y,\max} = 1.2\text{ N}, F_{x,\max} = 0.6\text{ N}, F_{z,\max} = 0.6\text{ N}$）；
> 2. 所有 AI 输出经过限幅（Clamp）、变化率限制（Slew-rate limit）与一阶低通滤波；
> 3. AI 失效时将残差力和参考偏置回退至零，恢复标称协方差和速度倍率。仅在墙面观测有效时保留对应先验。里程计失效时由飞控定位失效逻辑接管。

---

## 4. 训练侧与部署侧对齐方案（解决 C++ GTSAM 无法进 GPU 并行训练的问题）

由于 C++ GTSAM 为 CPU 串行图优化求解器，无法直接在 Isaac Sim 的 1024 个 GPU 并行环境中逐帧调用，本方案通过**“物理接口解耦 + 控制律带宽对齐”**评估训练策略向 C++ `SC-MPC` 迁移的可行性：

1. **动作物理语义一致**：
   AI 输出的前 3 维直接定义为**以牛顿（N）为单位的等效外部扰动力** $\Delta \hat{\mathbf{F}}_{\text{AI}}$，后 7 维定义为**无量纲相对代价倍率与参考位置偏置（m）**。这两组量均属于物理层/代价层不变量，不绑定特定数值求解器内部参数。
2. **训练侧控制器升级（`isaac-training`）**：
   在 `BatchIPC_MPC` 基础上升级为支持混合补偿的 `HybridAeroMPC`：
   - 预测控制律显式引入与 `SC-MPC` 完全一致的 $C^1$ 平滑气动先验前馈与 AI 残差力抵消：
     $$\mathbf{a}_{\text{cmd}} = \mathbf{a}_{\text{MPC}}\big(Q(\mathbf{a}_{3:5}), R(\mathbf{a}_{3:5}), \mathbf{p}_{\text{ref}} + \Delta \mathbf{p}_{\text{safe}}\big) - \frac{\hat{\mathbf{F}}_{\text{prior}} + \Delta \hat{\mathbf{F}}_{\text{AI}}}{m}$$
   - 下层将 $(\mathbf{a}_{\text{cmd}}, \psi_{\text{ref}})$ 通过与 `SC-MPC` 微分平坦映射一致的集体推力 + 期望姿态/机体系角速度闭环驱动旋翼模型，使训练时的姿态倾转响应带宽与 `SC-MPC` 对齐。
3. **刻意制造“未辨识失配”的域随机化（Domain Randomization）训练**：
   - **真实环境物理层**（`navigation_env.py`）：每个 episode 在宽区间内随机采样真实气动参数 $A_F \in [0.10, 0.75]\text{ N}$、$A_M \in [0.005, 0.035]\text{ N}\cdot\text{m}$、$\xi_{\text{on}} \in [2.5, 5.5]$、横风均值与阵风幅值、AR(1) 湍流噪声以及**走廊偏航朝向角 / 单双墙构型**；
   - **控制器名义先验层**：全程固定一份粗略的常数名义先验（例如固定 $A_{F,\text{nom}} = 0.25\text{ N}, \xi_{\text{on,nom}} = 4.0$）；
   - **观测生成**。用仿真运动生成虚拟 IMU 比力 $\mathbf f_B=\mathbf R_{WB}^{T}(\mathbf a_W+\mathbf g)$ 和角速度，叠加零偏、振动、采样延迟与噪声。按实际视场、测距下限、机身遮挡、稀疏采样和丢帧生成点云。墙距、法向、变化率和距离图全部从模拟回波重建。禁止把走廊半宽减真实位置作为策略测距值。
   - **验证目标**。比较单墙、双墙、斜墙、转弯和无墙条件下的跟踪误差、最小净空和补偿输出。分别注入速度变化、姿态变化与风扰，检查机动产生的比力是否被误判为气动扰动。

---

## 5. 代码改造清单与模块映射

### 5.1 阶段一：训练侧改造（`isaac-training/training/` & 同步至 `uav-aero-stability-control/training/`）

| 文件路径 | 改造内容 |
| --- | --- |
| `scripts/simulation/wall_geometry.py`（新增） | 从模拟 MID360 点云实时提取左右扇区墙距 $d_k$ 与局部法向矢量 $\mathbf{n}_k$，并提供 $C^1$ smoothstep 名义气动先验 $\hat{\mathbf{F}}_{\text{prior}}$ 计算函数（训练与部署共用同一数学公式）。 |
| `scripts/simulation/navigation_env.py` | 增加虚拟 IMU、带时间戳的 MID360 回波与测量延迟队列。按第 3.5.1 节组装 `imu_mid360_22d`，重置时清空历史。保留 `legacy_14d` 兼容旧模型。支持 3、7、10 维动作消融和残差力平滑惩罚。 |
| `scripts/control/batch_mpc.py` | 1. 将 `safe_bias` 从单一 $Y$ 轴推广为沿任意墙面法向反方向 $-\mathbf{n}_k$ 的二维水平安全偏置 $\Delta \mathbf{p}_{\text{safe}}$；<br/>2. 在加速度求解与前馈通道中接入 $-\frac{1}{m}(\hat{\mathbf{F}}_{\text{prior}} + \Delta \hat{\mathbf{F}}_{\text{AI}})$ 动力学补偿；<br/>3. 支持按墙面法向分解调整侧向与切向位置代价矩阵 $\mathbf{Q}_{\text{pos}} = q_{\parallel}\mathbf{e}_{\parallel}\mathbf{e}_{\parallel}^T + q_{\perp}\mathbf{n}\mathbf{n}^T$。 |
| `scripts/learning/ppo.py` & `cfg/ppo.yaml` | 适配 22 维状态输入与 10 维混合动作头（可对前 3 维残差力头设置更小的初始输出层权重 `init_gain=0.01`，保证训练初期从安全的名义先验 MPC 平滑起步）。 |
| `cfg/train.yaml` | 新增 `aero_dr`（气动域随机化范围）、`prior_aero`（控制器固定粗先验参数）、`hybrid_action`（残差力幅值上限与消融开关）配置段。 |
| `scripts/export_actor_onnx.py` | 新模型导出 `state[B,22]`、`lidar[B,2,4,36]` 和 `action[B,10]`，保存观测版本、字段顺序、单位、滤波参数、分箱边界、量程、归一化和动作缩放。有效位保持 0 或 1，无效字段在归一化后重新置零。 |

---

### 5.2 阶段二：部署侧改造（`SC-MPC/` + ROS1 实时雷达与 AI 推理桥接节点）

按传感器实际到达频率更新缓存。ONNX 推理和 C++ 求解分别调度，30～50 Hz 和 100 Hz 为设计目标，需在机载计算机上实测。每次推理保留原始 IMU 与点云时间戳。

| 文件路径 | 改造内容 |
| --- | --- |
| `SC-MPC/include/AeroAdaptationData.h`（新增） | 定义传入控制器的实时近壁与 AI 混合数据包结构体：<br/>- 活跃墙面数 $K \le 2$、测量时刻参考位置 $\mathbf{p}_0$、各墙面距离 $d_{k,0}$ 与世界系法向 $\mathbf{n}_k$；<br/>- AI 残差外力世界系向量 $\Delta \hat{\mathbf{F}}_{\text{AI}}$；<br/>- 因子图协方差缩放系数 $(s_{q,\text{lat}}, s_{q,\text{vel}}, s_{r,u})$、三维安全参考偏置 $\Delta \mathbf{p}_{\text{safe}}$、速度缩放 `speed_scale`；<br/>- 时间戳与超时安全回退逻辑。 |
| `SC-MPC/GTSAMIntegration/factors.h` & `factors.cpp` | 1. 在 `DynamicsFactorTGyro` 中新增接受平滑气动先验配置 + 墙面几何 $(d_{k,0}, \mathbf{n}_k, \mathbf{p}_0)$ + AI 残差外力 $\Delta \hat{\mathbf{F}}_{\text{AI}}$ 的构造函数重载（保留旧构造函数兼容原版 baseline 对比）；<br/>2. 用无量纲 $C^1$ smoothstep 先验替代 `clip(k*(y - D + D1), 0, 1.5)`，去掉调试 `printf`（避免 100 Hz 串口/终端 I/O 卡顿！）；<br/>3. **修复 `mass_` 重复相乘 bug**，并在 `pos_err` 与 `vel_err` 中补齐 $\mathbf{J}_{F,\mathbf{p}}(\mathbf{p}_i)$ 对 `H1` 的解析雅可比。 |
| `SC-MPC/GTSAMIntegration/JPCM.h` & `JPCM.cpp` | 在 `buildJoinedFG` 与单点 `buildFactorGraph` 中：<br/>1. 应用 $\Delta \mathbf{p}_{\text{safe}}$ 与 `speed_scale` 修正参考轨迹序列 `des_seq`；<br/>2. 根据 AI 协方差缩放系数动态调整 `PriorFactor<Pose3>`（沿墙面法向加权）、`PriorFactor<Vector3>` 与 `BetForceMoments` 的噪声模型标准差；<br/>3. 将实时墙面几何与 $\Delta \hat{\mathbf{F}}_{\text{AI}}$ 传入每一步的 `DynamicsFactorTGyro`。 |
| `SC-MPC/include/PX4CtrlParam.h` & `src/PX4CtrlParam.cpp` & `config/*.yaml` | 新增 `smooth_aero_prior` 与 `ai_adaptation` 参数块（配置 $l_a, R, \xi_{\text{on}}, \xi_{\min}, A_{F,\text{nom}}$、最大残差力限幅、消息超时阈值及消融模式开关 `aero_mode: legacy_piecewise \| smooth_prior \| ai_hybrid`）。 |
| `SC-MPC/app/JPCM_node.cpp` & `src/PX4CtrlFSM.cpp` | 新增 ROS 订阅器接收雷达墙面几何与 AI 混合补偿消息；超时或切回保守挡位时自动清零 AI 项并打印告警日志。 |
| `navrl_real_ros1/src/ros_interface/state_bridge.py`、`configs/topics_mid360.yaml` | 当前 IMU 回调只保存角速度。增加三轴比力、两路独立时间戳、点云订阅和同步缓存，核验驱动消息、外参和单位。 |
| `src/observation/wall_distance_estimator.py`、`obs_builder.py` | 新增点云平面拟合、跨帧关联、有效掩码和第 3.5.1 节的张量构造。旧版左右最小量程估计保留给原有流程。 |
| `src/policy_runtime.py`、`sc_mpc_ai_bridge_node.py`（拟新增桥接节点） | 核对输入输出签名与元数据，按机体系解码 10 维动作，分别检查观测、推理、位姿有效性后向 C++ 发布。 |
| `SC-MPC/launch/` | 增加机载 LIO 里程计映射并核对该模式下的状态来源，单独验证无外部动捕时的控制分支。 |

**现有模型兼容性**。仓库内 `models/actor.onnx` 输入为 `state[B,14]` 和 `lidar[B,1,4,36]`，输出为 `action[B,7]`。现有 `deploy_real.yaml` 将雷达高度配置成 16，与该模型的 4 层不同。新观测必须重新训练和导出匹配的模型，启动时核验签名，禁止用补零、截断或复制扫描层绕过检查。

---

## 6. 实验与消融对比矩阵设计

改造完成后，可在同一套轨迹与风扰/窄走廊工况下开展五组严格的递进消融实验（直接支撑论文或技术报告）：

| 实验组代号 | 气动先验模型 | 参数来源 | AI 残差力 (3D) | AI 因子图调参 (7D) | 验证目的 |
| --- | --- | --- | :---: | :---: | --- |
| **G0: Vanilla FGO-MPC** | 无（$F_{\text{aero}}=0$） | — | 关闭 | 关闭 | 无气动补偿基线 |
| **G1: Orig SC-MPC** | 原版分段线性 `clip(k(y-D+D1))` | 特定工况 LM 辨识 | 关闭 | 关闭 | 复现原论文基线；在变工况/斜走廊/双墙下暴露失配与折点缺陷 |
| **G2: LiDAR Smooth SC-MPC** | 实时雷达法向 + 无量纲 $C^1$ 平滑先验 + 修正 `H1` | 粗略名义参数（免辨识） | 关闭 | 关闭 | 验证几何解耦、平滑建模与修正雅可比本身的独立收益 |
| **G3: Residual-AI SC-MPC** | 粗略平滑先验 | 免辨识（域随机化训练） | **开启** | 关闭 | 评估仅根据 IMU 和 MID360 特征学习等效扰动补偿的效果 |
| **G4: Hybrid-AI SC-MPC（完整版）** | 粗略平滑先验 | 免辨识（域随机化训练） | **开启** | **开启** | 验证“物理先验 + 残差力补偿 + 因子图协方差/安全偏置自适应”的综合稳定性与最小离墙安全裕度提升 |

---

## 7. 分步开发与验证计划

**实机信号核验**。先录制静止、横移靠近左右墙、原地转向和短时遮挡的 IMU、MID360 数据。检查坐标符号、量纲、时间差、有效点覆盖和最近可用墙距。单独用两路原始消息回放观测构造，断开里程计、参考轨迹与推力话题后，固定推理时刻，输出应逐项一致。靠墙时对应距离应减小，原地转向时同一墙面的距离应基本稳定。丢帧、换墙和时间回跳时检查掩码及回退。再将同一段测量输入训练侧与部署侧预处理，逐项比较状态、距离图和掩码。

1. **Step 1（训练侧基础模块）**：实现 `wall_geometry.py`（任意朝向法向墙距 + $C^1$ 平滑先验）与 `DynamicsFactor` 对齐的单元测试，校验单墙、对称走廊、斜走廊三种几何下的吸力方向与梯度连续性。
2. **Step 2（训练环境与混合 MPC 改造）**：升级 `navigation_env.py`（22 维 IMU 与 MID360 观测 + 10 维混合动作 + 气动参数与走廊朝向域随机化）与 `batch_mpc.py`（先验+残差前馈 + 法向安全偏置），跑通 `train.py` 与 `eval.py`。
3. **Step 3（`SC-MPC` C++ 核心因子改造）**：修改 `factors.h/cpp` 与 `JPCM.h/cpp`（修复 `mass_` bug、替换 $C^1$ 平滑先验、补齐 `H1` 解析雅可比、接入 `AeroAdaptationData`），编写 GTSAM 数值雅可比校验测试（对比解析 `H1` 与数值差分误差 $< 10^{-6}$）。
4. **Step 4（ROS1 雷达-ONNX 桥接与联调）**：扩展 `export_actor_onnx.py` 与 `navrl_real_ros1` 中的 `sc_mpc_ai_bridge_node.py`，在 ROS1 + SITL / 实机台架上按 `G2 (纯平滑先验) -> G3 (小增益残差) -> G4 (完整混合)` 顺序逐级验证。
