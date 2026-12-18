import torch
import torch.nn as nn

from omni_drones.controllers.lee_position_controller import LeePositionController


def compute_wall_risk(
    dist_left: torch.Tensor,
    dist_right: torch.Tensor,
    speed_xy: torch.Tensor,
    wall_margin: float,
    activation_margin: float,
    max_speed_xy: float,
    speed_weight: float,
):
    min_wall_distance = torch.minimum(dist_left, dist_right)
    d_margin = min_wall_distance - float(wall_margin)
    activation_margin = max(float(activation_margin), 1e-6)
    wall_proximity = ((activation_margin - d_margin) / activation_margin).clamp(0.0, 1.0)
    speed_ratio = (speed_xy / max(float(max_speed_xy), 1e-6)).clamp(0.0, 1.0)
    risk_score = (wall_proximity * (1.0 + float(speed_weight) * speed_ratio)).clamp(0.0, 1.0)
    return risk_score, min_wall_distance, wall_proximity, speed_ratio, d_margin


class BatchIPC_MPC(nn.Module):
    """
    Batched finite-horizon linear MPC on a double-integrator model.

    In the minimal safety-aware version, RL no longer adds residual acceleration
    directly. Instead it modulates lateral/velocity/control costs and safety
    conservatism inside the nominal controller.
    """

    def __init__(
        self,
        dt: float,
        horizon: int,
        mass: float,
        uav_params,
        device: str,
        corridor_half_width: float = 0.6,
        wall_margin: float = 0.17,
        mpc_cfg=None,
    ):
        super().__init__()
        self.dt = float(dt)
        self.device = device
        self.mass = float(mass)
        self.N = int(self._cfg_value(mpc_cfg, "horizon", horizon))
        self.corridor_half_width = float(corridor_half_width)
        self.wall_margin = float(wall_margin)

        self.inner_controller = LeePositionController(g=9.81, uav_params=uav_params).to(self.device)

        # preview_time: 参考预瞄时长，增大后路径更平滑但反应更慢。
        self.preview_time = float(self._cfg_value(mpc_cfg, "preview_time", 0.25))
        # max_speed/max_acc: 标称 MPC 的速度与加速度上限，先决定无 RL 时的基础机动能力。
        self.base_max_speed_xy = float(self._cfg_value(mpc_cfg, "max_speed_xy", 1.2))
        self.base_max_speed_z = float(self._cfg_value(mpc_cfg, "max_speed_z", 0.6))
        self.base_max_acc_xy = float(self._cfg_value(mpc_cfg, "max_acc_xy", 2.0))
        self.base_max_acc_z = float(self._cfg_value(mpc_cfg, "max_acc_z", 1.2))
        self.max_speed_xy = self.base_max_speed_xy
        self.max_speed_z = self.base_max_speed_z
        self.max_acc_xy = self.base_max_acc_xy
        self.max_acc_z = self.base_max_acc_z

        # q_pos/q_vel/r_acc: 二次型代价的基础权重，分别约束位置误差、速度误差和控制输入。
        q_pos_xy = float(self._cfg_value(mpc_cfg, "q_pos_xy", 10.0))
        q_pos_z = float(self._cfg_value(mpc_cfg, "q_pos_z", 14.0))
        q_vel_xy = float(self._cfg_value(mpc_cfg, "q_vel_xy", 3.0))
        q_vel_z = float(self._cfg_value(mpc_cfg, "q_vel_z", 4.0))
        r_acc_xy = float(self._cfg_value(mpc_cfg, "r_acc_xy", 0.45))
        r_acc_z = float(self._cfg_value(mpc_cfg, "r_acc_z", 0.65))
        # terminal_weight: 终端状态权重，越大越强调预测末端贴近参考。
        self.terminal_weight = float(self._cfg_value(mpc_cfg, "terminal_weight", 8.0))

        # delta_q_y/delta_q_v/delta_r_u_*: PPO 输出的代价调节量映射增益。
        # 调大后 RL 更容易显著改变 MPC 权重，但也更容易出现抖动或过度保守。
        self.delta_q_y_gain = float(self._cfg_value(mpc_cfg, "delta_q_y_gain", 0.7))
        self.delta_q_v_gain = float(self._cfg_value(mpc_cfg, "delta_q_v_gain", 0.5))
        self.delta_r_u_gain = float(self._cfg_value(mpc_cfg, "delta_r_u_gain", 0.4))
        # safe_bias_*: 近壁紧急修正的强度、最大偏置量与触发距离。
        # 该偏置只在贴墙危险时短时生效，不再作为常态回中线动作。
        self.safe_bias_gain = float(self._cfg_value(mpc_cfg, "safe_bias_gain", 0.18))
        self.max_safe_bias_y = float(self._cfg_value(mpc_cfg, "max_safe_bias_y", 0.25))
        self.safe_bias_activation_margin = float(
            self._cfg_value(mpc_cfg, "safe_bias_activation_margin", self.wall_margin + 0.06)
        )
        self.safe_bias_min_risk_diff = float(
            self._cfg_value(mpc_cfg, "safe_bias_min_risk_diff", 0.12)
        )
        self.risk_activation_margin = float(
            self._cfg_value(mpc_cfg, "risk_activation_margin", 0.20)
        )
        self.risk_speed_weight = float(
            self._cfg_value(mpc_cfg, "risk_speed_weight", 0.35)
        )
        # speed_reduction_gain / min_*_scale: 靠墙时的主动降速与降加速度策略，下限用于避免完全失去机动性。
        self.speed_reduction_gain = float(self._cfg_value(mpc_cfg, "speed_reduction_gain", 0.55))
        self.min_speed_scale = float(self._cfg_value(mpc_cfg, "min_speed_scale", 0.45))
        self.min_acc_scale = float(self._cfg_value(mpc_cfg, "min_acc_scale", 0.50))
        # safety_band: 开始触发近壁保守控制的距离带宽，越大表示越早介入安全动作。
        self.safety_band = float(self._cfg_value(mpc_cfg, "safety_band", self.wall_margin + 0.18))

        A = torch.eye(6, dtype=torch.float32)
        A[:3, 3:] = self.dt * torch.eye(3, dtype=torch.float32)
        B = torch.zeros(6, 3, dtype=torch.float32)
        B[:3, :] = 0.5 * (self.dt ** 2) * torch.eye(3, dtype=torch.float32)
        B[3:, :] = self.dt * torch.eye(3, dtype=torch.float32)

        base_q_diag = torch.tensor(
            [q_pos_xy, q_pos_xy, q_pos_z, q_vel_xy, q_vel_xy, q_vel_z],
            dtype=torch.float32,
        )
        base_r_diag = torch.tensor(
            [r_acc_xy, r_acc_xy, r_acc_z],
            dtype=torch.float32,
        )
        Q = torch.diag(base_q_diag)
        R = torch.diag(base_r_diag)
        Qf = self.terminal_weight * Q

        self.register_buffer("A", A)
        self.register_buffer("B", B)
        self.register_buffer("base_q_diag", base_q_diag)
        self.register_buffer("base_r_diag", base_r_diag)
        self.register_buffer("Q", Q)
        self.register_buffer("R", R)
        self.register_buffer("Qf", Qf)
        self.register_buffer("K0", self._solve_first_stage_gain(A, B, Q, R, Qf, self.N))

        self.last_safe_bias_y = None
        self.last_speed_scale = None
        self.last_dynamic_max_acc_xy = None

    @staticmethod
    def _cfg_value(cfg, key: str, default):
        if cfg is None:
            return default
        if hasattr(cfg, key):
            return getattr(cfg, key)
        if isinstance(cfg, dict) and key in cfg:
            return cfg[key]
        return default

    @staticmethod
    def _to_tensor_limit(limit, reference: torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(limit):
            tensor = limit.to(device=reference.device, dtype=reference.dtype)
        else:
            tensor = torch.as_tensor(limit, device=reference.device, dtype=reference.dtype)
        while tensor.dim() < reference.dim() - 1:
            tensor = tensor.unsqueeze(-1)
        return tensor

    @staticmethod
    def _clamp_xy_norm(vec_xy: torch.Tensor, max_norm) -> torch.Tensor:
        limit = BatchIPC_MPC._to_tensor_limit(max_norm, vec_xy)
        norm = torch.norm(vec_xy, dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(limit / norm, max=1.0)
        return vec_xy * scale

    def _clamp_velocity(self, vel_cmd: torch.Tensor, max_speed_xy=None, max_speed_z=None) -> torch.Tensor:
        vel_cmd = vel_cmd.clone()
        max_speed_xy = self.base_max_speed_xy if max_speed_xy is None else max_speed_xy
        max_speed_z = self.base_max_speed_z if max_speed_z is None else max_speed_z
        vel_cmd[..., :2] = self._clamp_xy_norm(vel_cmd[..., :2], max_speed_xy)
        vel_cmd[..., 2] = torch.clamp(
            vel_cmd[..., 2],
            -self._to_tensor_limit(max_speed_z, vel_cmd[..., 2:3]).squeeze(-1),
            self._to_tensor_limit(max_speed_z, vel_cmd[..., 2:3]).squeeze(-1),
        )
        return vel_cmd

    def _clamp_acceleration(self, acc_cmd: torch.Tensor, max_acc_xy=None, max_acc_z=None) -> torch.Tensor:
        acc_cmd = acc_cmd.clone()
        max_acc_xy = self.base_max_acc_xy if max_acc_xy is None else max_acc_xy
        max_acc_z = self.base_max_acc_z if max_acc_z is None else max_acc_z
        acc_cmd[..., :2] = self._clamp_xy_norm(acc_cmd[..., :2], max_acc_xy)
        acc_cmd[..., 2] = torch.clamp(
            acc_cmd[..., 2],
            -self._to_tensor_limit(max_acc_z, acc_cmd[..., 2:3]).squeeze(-1),
            self._to_tensor_limit(max_acc_z, acc_cmd[..., 2:3]).squeeze(-1),
        )
        return acc_cmd

    @staticmethod
    def _solve_first_stage_gain(A, B, Q, R, Qf, horizon: int) -> torch.Tensor:
        P = Qf
        K0 = None
        for stage in reversed(range(horizon)):
            hess = R + B.transpose(0, 1) @ P @ B
            gain_rhs = B.transpose(0, 1) @ P @ A
            gain = torch.linalg.solve(hess, gain_rhs)
            closed_loop = A - B @ gain
            P = Q + A.transpose(0, 1) @ P @ closed_loop
            if stage == 0:
                K0 = gain
        return K0

    @staticmethod
    def _solve_batched_first_stage_gain(A, B, Q, R, Qf, horizon: int) -> torch.Tensor:
        batch_size = Q.shape[0]
        A_batch = A.unsqueeze(0).expand(batch_size, -1, -1)
        B_batch = B.unsqueeze(0).expand(batch_size, -1, -1)
        At_batch = A_batch.transpose(1, 2)
        Bt_batch = B_batch.transpose(1, 2)

        P = Qf
        K0 = None
        for stage in reversed(range(horizon)):
            hess = R + Bt_batch @ P @ B_batch
            gain_rhs = Bt_batch @ P @ A_batch
            gain = torch.linalg.solve(hess, gain_rhs)
            closed_loop = A_batch - B_batch @ gain
            P = Q + At_batch @ P @ closed_loop
            if stage == 0:
                K0 = gain
        return K0

    def _compute_mpc_acceleration(
        self,
        root_state: torch.Tensor,
        target_pos: torch.Tensor,
        target_vel: torch.Tensor,
        K0: torch.Tensor = None,
        max_acc_xy=None,
    ) -> torch.Tensor:
        pos = root_state[..., :3]
        vel = root_state[..., 7:10]
        state_error = torch.cat([pos - target_pos, vel - target_vel], dim=-1)
        if K0 is None:
            accel_cmd = -torch.matmul(state_error, self.K0.transpose(0, 1))
        else:
            accel_cmd = -torch.einsum("bij,bj->bi", K0, state_error)
        return self._clamp_acceleration(accel_cmd, max_acc_xy=max_acc_xy)

    def _build_preview_reference(
        self,
        root_state: torch.Tensor,
        accel_cmd: torch.Tensor,
        target_pos: torch.Tensor,
        max_speed_xy=None,
    ):
        pos = root_state[..., :3]
        vel = root_state[..., 7:10]

        preview_vel = self._clamp_velocity(vel + accel_cmd * self.preview_time, max_speed_xy=max_speed_xy)
        preview_pos = pos + vel * self.preview_time + 0.5 * accel_cmd * (self.preview_time ** 2)

        min_bound = torch.minimum(pos, target_pos)
        max_bound = torch.maximum(pos, target_pos)
        preview_pos = torch.maximum(torch.minimum(preview_pos, max_bound), min_bound)
        return preview_pos, preview_vel

    @staticmethod
    def _weight_from_action(action_component: torch.Tensor) -> torch.Tensor:
        return 0.5 * (action_component.unsqueeze(-1) + 1.0)

    def _build_adaptive_terms(self, root_state: torch.Tensor, target_pos: torch.Tensor, cost_params: torch.Tensor):
        cost_params = cost_params.clamp(-1.0, 1.0)
        # 7 维 cost_params 含义:
        # [delta_q_y, delta_q_v, delta_r_u, w_left, w_right, w_emergency, w_speed]
        # 前 3 项调节 Q/R；w_left/w_right 调左右墙风险响应；
        # w_emergency 表示紧急近壁修正激活权重；w_speed 调减速强度。
        delta_q_y, delta_q_v, delta_r_u, w_left, w_right, w_emergency, w_speed = torch.unbind(cost_params, dim=-1)

        current_y = root_state[..., 1:2]
        dist_left = (self.corridor_half_width - current_y).clamp_min(1e-3)
        dist_right = (current_y + self.corridor_half_width).clamp_min(1e-3)
        safety_band = max(self.safety_band, 1e-3)

        left_risk = ((safety_band - dist_left) / safety_band).clamp(0.0, 1.0)
        right_risk = ((safety_band - dist_right) / safety_band).clamp(0.0, 1.0)
        speed_xy = root_state[..., 7:9].norm(dim=-1, keepdim=True)
        risk_score, min_wall_distance, _, _, _ = compute_wall_risk(
            dist_left=dist_left,
            dist_right=dist_right,
            speed_xy=speed_xy,
            wall_margin=self.wall_margin,
            activation_margin=self.risk_activation_margin,
            max_speed_xy=self.base_max_speed_xy,
            speed_weight=self.risk_speed_weight,
        )

        q_y_scale = torch.exp(self.delta_q_y_gain * delta_q_y).unsqueeze(-1)
        q_v_scale = torch.exp(self.delta_q_v_gain * delta_q_v).unsqueeze(-1)
        r_u_scale = torch.exp(self.delta_r_u_gain * delta_r_u).unsqueeze(-1)

        left_weight = self._weight_from_action(w_left)
        right_weight = self._weight_from_action(w_right)
        emergency_weight = self._weight_from_action(w_emergency)
        speed_weight = self._weight_from_action(w_speed)

        emergency_margin = max(self.safe_bias_activation_margin, 1e-3)
        raw_emergency_gate = ((emergency_margin - min_wall_distance) / emergency_margin).clamp(0.0, 1.0)
        # Use a softer near-wall gate so moderate close-to-wall states can still produce a visible bias.
        emergency_gate = torch.sqrt(raw_emergency_gate)
        wall_asymmetry = right_weight * right_risk - left_weight * left_risk
        risk_diff = (right_risk - left_risk).abs()
        min_risk_diff = min(max(self.safe_bias_min_risk_diff, 0.0), 0.95)
        # wall_asymmetry already carries signed magnitude, so here we only keep a threshold gate.
        asymmetry_gate = (risk_diff >= min_risk_diff).to(cost_params.dtype)
        safe_bias_y = self.safe_bias_gain * emergency_weight * emergency_gate * asymmetry_gate * wall_asymmetry
        safe_bias_y = safe_bias_y.clamp(-self.max_safe_bias_y, self.max_safe_bias_y)

        adapted_target_pos = target_pos.clone()
        adapted_target_pos[..., 1:2] = adapted_target_pos[..., 1:2] + safe_bias_y
        max_safe_y = max(self.corridor_half_width - self.wall_margin, 0.0)
        adapted_target_pos[..., 1:2] = adapted_target_pos[..., 1:2].clamp(-max_safe_y, max_safe_y)

        speed_scale = 1.0 - self.speed_reduction_gain * speed_weight * risk_score
        speed_scale = speed_scale.clamp(self.min_speed_scale, 1.0)
        acc_scale = speed_scale.clamp(self.min_acc_scale, 1.0)
        dynamic_max_speed_xy = self.base_max_speed_xy * speed_scale
        dynamic_max_acc_xy = self.base_max_acc_xy * acc_scale

        batch_size = cost_params.shape[0]
        q_diag = self.base_q_diag.unsqueeze(0).expand(batch_size, -1).clone()
        r_diag = self.base_r_diag.unsqueeze(0).expand(batch_size, -1).clone()
        q_diag[:, 1] = q_diag[:, 1] * q_y_scale.squeeze(-1)
        q_diag[:, 3] = q_diag[:, 3] * q_v_scale.squeeze(-1)
        q_diag[:, 4] = q_diag[:, 4] * q_v_scale.squeeze(-1)
        r_diag[:, 0] = r_diag[:, 0] * r_u_scale.squeeze(-1)
        r_diag[:, 1] = r_diag[:, 1] * r_u_scale.squeeze(-1)

        Q = torch.diag_embed(q_diag)
        R = torch.diag_embed(r_diag)
        Qf = self.terminal_weight * Q
        K0 = self._solve_batched_first_stage_gain(self.A, self.B, Q, R, Qf, self.N)

        return adapted_target_pos, K0, dynamic_max_speed_xy, dynamic_max_acc_xy, safe_bias_y, speed_scale, risk_score

    def forward(self, root_state, target_pos, target_vel, target_yaw, cost_params=None):
        if target_vel is None:
            target_vel = torch.zeros_like(target_pos)

        adapted_target_pos = target_pos
        adapted_target_vel = target_vel
        K0 = None
        dynamic_max_speed_xy = self.base_max_speed_xy
        dynamic_max_acc_xy = self.base_max_acc_xy
        safe_bias_y = torch.zeros_like(target_pos[..., 1:2])
        speed_scale = torch.ones_like(target_pos[..., 1:2])
        risk_score = torch.zeros_like(target_pos[..., 1:2])

        if cost_params is not None:
            (
                adapted_target_pos,
                K0,
                dynamic_max_speed_xy,
                dynamic_max_acc_xy,
                safe_bias_y,
                speed_scale,
                risk_score,
            ) = self._build_adaptive_terms(root_state, target_pos, cost_params)
            adapted_target_vel = self._clamp_velocity(target_vel, max_speed_xy=dynamic_max_speed_xy)

        accel_cmd = self._compute_mpc_acceleration(
            root_state,
            adapted_target_pos,
            adapted_target_vel,
            K0=K0,
            max_acc_xy=dynamic_max_acc_xy,
        )
        preview_pos, preview_vel = self._build_preview_reference(
            root_state,
            accel_cmd,
            adapted_target_pos,
            max_speed_xy=dynamic_max_speed_xy,
        )
        motor_cmd = self.inner_controller(
            root_state,
            target_pos=preview_pos,
            target_vel=preview_vel,
            target_acc=accel_cmd,
            target_yaw=target_yaw,
        )

        self.last_safe_bias_y = safe_bias_y.detach()
        self.last_speed_scale = speed_scale.detach()
        if torch.is_tensor(dynamic_max_acc_xy):
            self.last_dynamic_max_acc_xy = dynamic_max_acc_xy.detach()
        else:
            self.last_dynamic_max_acc_xy = torch.full_like(safe_bias_y, float(dynamic_max_acc_xy))

        return torch.clamp(motor_cmd, -1.0, 1.0)
