我在做一个 Isaac Sim 窄走廊无人机近壁飞行项目，请基于当前工作区代码继续协助我改造控制框架。

项目背景：
- 当前任务：四旋翼在窄走廊内沿参考轨迹飞行，环境中存在墙面近壁扰动、横风/竖风阵风和随机噪声。
- 当前控制链路：参考轨迹生成 -> 标称控制器（目前是有限时域线性 MPC / LQR 风格）-> Lee inner loop -> 电机命令 -> 仿真动力学。
- 当前 RL 方式：PPO 输出 3 维 residual acceleration，叠加到标称控制器输出上。
- 当前目标：不要再让 RL 直接输出残差动作，而是改成 safety-aware AC-MPC lite 风格，即 RL 输出低维 cost / safety 参数，用来调节标称控制器的代价和安全保守性。

希望改成的方向：
1. RL 动作从 3 维 residual acceleration 改成 7 维 cost 参数：
   [delta_q_y, delta_q_v, delta_r_u, w_left, w_right, w_center, w_speed]

2. env.py 需要修改：
   - action_spec 从 3 改成 7
   - observation state 增加安全相关量，例如：
     e_center, d_margin, current_speed, risk_score
   - _pre_sim_step() 不再把 action 当作 rl_action_3d，而是映射成 cost_params
   - reward 中弱化 residual action penalty，强化 near-wall penalty 和 safety-related penalty
   - 增加 cost 参数日志统计

3. ppo.py 需要修改：
   - 删除 vec_to_world 这类把 action 当成空间向量的逻辑
   - action 直接作为 cost parameters 输出

4. batch_mpc.py 需要修改：
   - forward 接口从 rl_action_3d 改成 cost_params
   - 第一版先不要做复杂可微 MPC
   - 先实现简化版 safety-aware adaptive control：
     a) 用 delta_q_y / delta_q_v / delta_r_u 调节 Q / R
     b) 用 w_left / w_right 生成 target y 的安全偏置 safe_bias_y
     c) 用 w_speed 动态降低 max_speed_xy / max_acc_xy
   - 如有必要，再加入 conservative mode / safety filter

5. 请优先做“最小可落地版本”，不要一开始大改整个工程。
6. 修改代码时请先阅读当前相关文件，再给出具体 patch 建议。
7. 我是编程初学者，请一步一步说明每个修改点的作用，不要只给结论。
8. 输出时优先：
   - 先告诉我需要改哪些文件
   - 再分别给出具体改法
   - 最后给出可直接替换/插入的代码片段

请先从阅读以下文件开始，并总结当前结构是否和上述理解一致：
- env.py
- batch_mpc.py
- ppo.py

然后按“最小可落地版本”给出第一轮修改方案。