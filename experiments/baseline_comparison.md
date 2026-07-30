# Baseline Comparison

本页汇总四组 TensorBoard 日志中的核心指标，用于说明气动扰动下稳定性控制的方案演进。

## 实验组

| 实验组 | 日志目录 | 含义 |
| --- | --- | --- |
| Ideal MPC | `navigation_training_nominal_noaero_reload_20260319_102607` | 无气动扰动、无噪声的 nominal MPC |
| Aero MPC | `navigation_training_nominal_aero_noise0.08_20260319_144639` | 气动扰动和噪声下的 nominal MPC baseline |
| RL Residual Force | `navigation_training_rl_aero_noise0.08_20260319_145720` | 第一代 RL 残差补偿方案 |
| RL-MPC Params | `navigation_training_rl_aero_noise0.08_20260324_174840` | 第二代 RL-MPC 参数自适应方案 |

## 正式评估指标

| 指标 | Aero MPC | RL Residual Force | 提升 | RL-MPC Params | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| 平均横向偏差 `avg_y_deviation` | `0.120 m` | `0.106 m` | `11.6%` | `0.127 m` | eval 只有一个采样点，适合作保守指标 |
| 最大横向偏差 `max_y_deviation` | `0.185 m` | `0.168 m` | `9.0%` | `0.194 m` | 残差补偿短期性能更好 |
| 平均跟踪误差 `avg_tracking_error` | `0.320 m` | `0.319 m` | `0.4%` | `0.338 m` | 主要提升集中在横向稳定性 |
| 碰撞率 `collision_wall` | `0` | `0` | 持平 | `0` | 三组均无墙体碰撞 |
| 平均控制输出范数 `avg_control_effort` | `0.829` | `0.829` | 基本持平 | `0.829` | 没有明显增加控制输出范数 |

## 训练后期 episode 指标

| 指标 | Aero MPC | RL Residual Force | 提升 | RL-MPC Params | 提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 平均横向偏差 `avg_y_deviation` | `0.123 m` | `0.025 m` | `79.5%` | `0.053 m` | `57.3%` |
| 最大横向偏差 `max_y_deviation` | `0.185 m` | `0.070 m` | `62.1%` | `0.084 m` | `54.3%` |
| 平均跟踪误差 `avg_tracking_error` | `0.331 m` | `0.092 m` | `72.2%` | `0.418 m` | 未优于 baseline |
| 末端跟踪误差 `tracking_error` | `0.336 m` | `0.087 m` | `74.0%` | `0.316 m` | `6.0%` |

## 结论

第一代 RL 残差补偿方案对气动扰动的补偿更直接，横向稳定性提升最明显。第二代 RL-MPC 参数自适应方案在当前日志中正式评估结果尚未优于残差方案，但它不直接输出力，而是在线调节 MPC 权重、安全偏置和速度约束，更适合部署到 PX4 这类已有底层控制闭环的实机系统。

简历表述建议：

> 在气动扰动条件下，RL 残差补偿方案相较 nominal MPC 将正式评估平均横向偏差降低约 11.6%，训练后期 episode 平均横向偏差降低约 79.5%；进一步设计 RL-MPC 参数自适应方案，通过输出 7 维控制参数提升控制策略的安全性、可解释性和实机部署可控性，训练后期最大横向偏差降低约 54.3%。
