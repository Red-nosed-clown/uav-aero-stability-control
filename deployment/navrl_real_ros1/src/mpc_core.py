"""Deployment-side MPC core without Isaac or motor-command dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


def compute_wall_risk(
    dist_left: float,
    dist_right: float,
    speed_xy: float,
    wall_margin: float,
    activation_margin: float,
    max_speed_xy: float,
    speed_weight: float,
) -> Tuple[float, float, float, float, float]:
    min_wall_distance = float(min(dist_left, dist_right))
    d_margin = min_wall_distance - float(wall_margin)
    activation_margin = max(float(activation_margin), 1e-6)
    wall_proximity = float(np.clip((activation_margin - d_margin) / activation_margin, 0.0, 1.0))
    speed_ratio = float(np.clip(speed_xy / max(float(max_speed_xy), 1e-6), 0.0, 1.0))
    risk_score = float(np.clip(wall_proximity * (1.0 + float(speed_weight) * speed_ratio), 0.0, 1.0))
    return risk_score, min_wall_distance, wall_proximity, speed_ratio, d_margin


@dataclass
class MPCConfig:
    dt: float = 0.05
    horizon: int = 15
    mass: float = 1.08
    corridor_half_width: float = 0.4
    wall_margin: float = 0.17
    preview_time: float = 0.25
    max_speed_xy: float = 1.5
    max_speed_z: float = 0.6
    max_acc_xy: float = 2.0
    max_acc_z: float = 1.2
    q_pos_xy: float = 10.0
    q_pos_z: float = 14.0
    q_vel_xy: float = 3.0
    q_vel_z: float = 4.0
    r_acc_xy: float = 0.45
    r_acc_z: float = 0.65
    terminal_weight: float = 8.0
    delta_q_y_gain: float = 1.5
    delta_q_v_gain: float = 0.5
    delta_r_u_gain: float = 0.4
    safe_bias_gain: float = 0.45
    max_safe_bias_y: float = 0.30
    safe_bias_activation_margin: float = 0.35
    safe_bias_min_risk_diff: float = 0.05
    risk_activation_margin: float = 0.28
    risk_speed_weight: float = 0.35
    speed_reduction_gain: float = 0.80
    min_speed_scale: float = 0.45
    min_acc_scale: float = 0.50
    safety_band: float = 0.35


class MPCController:
    """Finite-horizon MPC-style preview controller for deployment.

    This class keeps the wall-risk aware adaptation logic from the
    simulation controller but outputs only high-level preview setpoints and
    acceleration commands.
    """

    def __init__(self, cfg: MPCConfig) -> None:
        self.cfg = cfg
        self.A = np.eye(6, dtype=np.float32)
        self.A[:3, 3:] = self.cfg.dt * np.eye(3, dtype=np.float32)
        self.B = np.zeros((6, 3), dtype=np.float32)
        self.B[:3, :] = 0.5 * (self.cfg.dt ** 2) * np.eye(3, dtype=np.float32)
        self.B[3:, :] = self.cfg.dt * np.eye(3, dtype=np.float32)

        self.base_q_diag = np.asarray([
            self.cfg.q_pos_xy,
            self.cfg.q_pos_xy,
            self.cfg.q_pos_z,
            self.cfg.q_vel_xy,
            self.cfg.q_vel_xy,
            self.cfg.q_vel_z,
        ], dtype=np.float32)
        self.base_r_diag = np.asarray([
            self.cfg.r_acc_xy,
            self.cfg.r_acc_xy,
            self.cfg.r_acc_z,
        ], dtype=np.float32)
        self.K0 = self._solve_first_stage_gain(self.base_q_diag, self.base_r_diag)

    def forward(
        self,
        root_state: Dict[str, Any],
        target_pos: Any,
        target_vel: Optional[Any] = None,
        target_yaw: Optional[float] = None,
        cost_params: Optional[Any] = None,
    ) -> Dict[str, Any]:
        position = np.asarray(root_state["position"], dtype=np.float32)
        velocity = np.asarray(root_state["velocity"], dtype=np.float32)
        target_pos = np.asarray(target_pos, dtype=np.float32)
        target_vel = np.zeros(3, dtype=np.float32) if target_vel is None else np.asarray(target_vel, dtype=np.float32)

        adapted = self._compute_adaptive_targets(position, velocity, target_pos, target_vel, cost_params)
        accel_cmd = self._compute_mpc_acceleration(position, velocity, adapted["adapted_target_pos"], adapted["adapted_target_vel"], adapted["K0"], adapted["dynamic_max_acc_xy"])
        preview_pos, preview_vel = self._build_preview_reference(position, velocity, accel_cmd, adapted["adapted_target_pos"], adapted["dynamic_max_speed_xy"])

        return {
            "adapted_target_pos": adapted["adapted_target_pos"].tolist(),
            "adapted_target_vel": adapted["adapted_target_vel"].tolist(),
            "accel_cmd": accel_cmd.tolist(),
            "preview_pos": preview_pos.tolist(),
            "preview_vel": preview_vel.tolist(),
            "safe_bias_y": float(adapted["safe_bias_y"]),
            "speed_scale": float(adapted["speed_scale"]),
            "risk_score": float(adapted["risk_score"]),
            "dynamic_max_speed_xy": float(adapted["dynamic_max_speed_xy"]),
            "dynamic_max_acc_xy": float(adapted["dynamic_max_acc_xy"]),
            "target_yaw": float(target_yaw or 0.0),
        }

    def _compute_adaptive_targets(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        cost_params: Optional[Any],
    ) -> Dict[str, Any]:
        if cost_params is None:
            cost_params = np.zeros(7, dtype=np.float32)
        cost_params = np.asarray(cost_params, dtype=np.float32).reshape(-1)
        if cost_params.shape[0] != 7:
            raise ValueError("cost_params must have 7 elements.")
        cost_params = np.clip(cost_params, -1.0, 1.0)
        delta_q_y, delta_q_v, delta_r_u, w_left, w_right, w_emergency, w_speed = cost_params

        current_y = float(position[1])
        dist_left = max(self.cfg.corridor_half_width - current_y, 1e-3)
        dist_right = max(current_y + self.cfg.corridor_half_width, 1e-3)
        safety_band = max(self.cfg.safety_band, 1e-3)
        left_risk = np.clip((safety_band - dist_left) / safety_band, 0.0, 1.0)
        right_risk = np.clip((safety_band - dist_right) / safety_band, 0.0, 1.0)
        speed_xy = float(np.linalg.norm(velocity[:2]))
        risk_score, min_wall_distance, _, _, _ = compute_wall_risk(
            dist_left=dist_left,
            dist_right=dist_right,
            speed_xy=speed_xy,
            wall_margin=self.cfg.wall_margin,
            activation_margin=self.cfg.risk_activation_margin,
            max_speed_xy=self.cfg.max_speed_xy,
            speed_weight=self.cfg.risk_speed_weight,
        )

        q_y_scale = np.exp(self.cfg.delta_q_y_gain * float(delta_q_y))
        q_v_scale = np.exp(self.cfg.delta_q_v_gain * float(delta_q_v))
        r_u_scale = np.exp(self.cfg.delta_r_u_gain * float(delta_r_u))
        q_diag = self.base_q_diag.copy()
        r_diag = self.base_r_diag.copy()
        q_diag[1] *= q_y_scale
        q_diag[3] *= q_v_scale
        q_diag[4] *= q_v_scale
        r_diag[0] *= r_u_scale
        r_diag[1] *= r_u_scale
        K0 = self._solve_first_stage_gain(q_diag, r_diag)

        left_weight = self._weight_from_action(w_left)
        right_weight = self._weight_from_action(w_right)
        emergency_weight = self._weight_from_action(w_emergency)
        speed_weight = self._weight_from_action(w_speed)

        emergency_margin = max(self.cfg.safe_bias_activation_margin, 1e-3)
        raw_emergency_gate = np.clip((emergency_margin - min_wall_distance) / emergency_margin, 0.0, 1.0)
        emergency_gate = np.sqrt(raw_emergency_gate)
        wall_asymmetry = right_weight * right_risk - left_weight * left_risk
        risk_diff = abs(right_risk - left_risk)
        asymmetry_gate = 1.0 if risk_diff >= self.cfg.safe_bias_min_risk_diff else 0.0
        safe_bias_y = float(np.clip(
            self.cfg.safe_bias_gain * emergency_weight * emergency_gate * asymmetry_gate * wall_asymmetry,
            -self.cfg.max_safe_bias_y,
            self.cfg.max_safe_bias_y,
        ))

        adapted_target_pos = target_pos.copy()
        adapted_target_pos[1] = float(np.clip(
            adapted_target_pos[1] + safe_bias_y,
            -(self.cfg.corridor_half_width - self.cfg.wall_margin),
            +(self.cfg.corridor_half_width - self.cfg.wall_margin),
        ))
        speed_scale = float(np.clip(1.0 - self.cfg.speed_reduction_gain * speed_weight * risk_score, self.cfg.min_speed_scale, 1.0))
        acc_scale = float(np.clip(speed_scale, self.cfg.min_acc_scale, 1.0))
        dynamic_max_speed_xy = self.cfg.max_speed_xy * speed_scale
        dynamic_max_acc_xy = self.cfg.max_acc_xy * acc_scale
        adapted_target_vel = self._clamp_velocity(target_vel, dynamic_max_speed_xy)

        return {
            "adapted_target_pos": adapted_target_pos,
            "adapted_target_vel": adapted_target_vel,
            "K0": K0,
            "safe_bias_y": safe_bias_y,
            "speed_scale": speed_scale,
            "risk_score": risk_score,
            "dynamic_max_speed_xy": dynamic_max_speed_xy,
            "dynamic_max_acc_xy": dynamic_max_acc_xy,
        }

    def _compute_mpc_acceleration(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        K0: np.ndarray,
        max_acc_xy: float,
    ) -> np.ndarray:
        state_error = np.concatenate([position - target_pos, velocity - target_vel], axis=0)
        accel_cmd = -K0 @ state_error
        return self._clamp_acceleration(accel_cmd.astype(np.float32), max_acc_xy)

    def _build_preview_reference(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        accel_cmd: np.ndarray,
        target_pos: np.ndarray,
        max_speed_xy: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        dt = float(self.cfg.preview_time)
        preview_vel = velocity + accel_cmd * dt
        preview_vel = self._clamp_velocity(preview_vel, max_speed_xy)
        preview_pos = position + preview_vel * dt + 0.5 * accel_cmd * (dt ** 2)
        preview_pos = np.clip(preview_pos, np.minimum(position, target_pos), np.maximum(position, target_pos))
        return preview_pos.astype(np.float32), preview_vel.astype(np.float32)

    def _solve_first_stage_gain(self, q_diag: np.ndarray, r_diag: np.ndarray) -> np.ndarray:
        Q = np.diag(q_diag.astype(np.float32))
        R = np.diag(r_diag.astype(np.float32))
        Qf = self.cfg.terminal_weight * Q
        P = Qf
        K0 = None
        for stage in reversed(range(self.cfg.horizon)):
            hess = R + self.B.T @ P @ self.B
            gain_rhs = self.B.T @ P @ self.A
            gain = np.linalg.solve(hess, gain_rhs)
            closed_loop = self.A - self.B @ gain
            P = Q + self.A.T @ P @ closed_loop
            if stage == 0:
                K0 = gain
        return K0.astype(np.float32)

    @staticmethod
    def _weight_from_action(action_component: float) -> float:
        return 0.5 * (float(action_component) + 1.0)

    def _clamp_velocity(self, vel_cmd: np.ndarray, max_speed_xy: float) -> np.ndarray:
        vel_cmd = vel_cmd.astype(np.float32).copy()
        norm_xy = float(np.linalg.norm(vel_cmd[:2]))
        if norm_xy > max(max_speed_xy, 1e-6):
            vel_cmd[:2] *= max_speed_xy / norm_xy
        vel_cmd[2] = float(np.clip(vel_cmd[2], -self.cfg.max_speed_z, self.cfg.max_speed_z))
        return vel_cmd

    def _clamp_acceleration(self, acc_cmd: np.ndarray, max_acc_xy: float) -> np.ndarray:
        acc_cmd = acc_cmd.astype(np.float32).copy()
        norm_xy = float(np.linalg.norm(acc_cmd[:2]))
        if norm_xy > max(max_acc_xy, 1e-6):
            acc_cmd[:2] *= max_acc_xy / norm_xy
        acc_cmd[2] = float(np.clip(acc_cmd[2], -self.cfg.max_acc_z, self.cfg.max_acc_z))
        return acc_cmd
