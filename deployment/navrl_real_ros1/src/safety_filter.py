"""Final setpoint protection and fallback logic."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class SafetyConfig:
    max_position_step_m: float = 0.30
    max_velocity_xy_mps: float = 1.50
    max_velocity_z_mps: float = 0.60
    max_acc_xy_mps2: float = 2.00
    max_acc_z_mps2: float = 1.20
    max_hover_xy_error_m: float = 1.50
    max_tilt_rad: float = 0.52
    observation_stale_timeout_sec: float = 0.25
    wall_guard_margin_m: float = 0.20
    force_pure_mpc_on_rl_failure: bool = True
    force_hover_on_state_loss: bool = True


class SafetyFilter:
    """Clamp and rate-limit high-level controller output before MAVROS send."""

    def __init__(self, cfg: SafetyConfig) -> None:
        self.cfg = cfg
        self._logger = logging.getLogger(self.__class__.__name__)
        self._last_preview_pos: Optional[np.ndarray] = None
        self._last_preview_vel: Optional[np.ndarray] = None

    def filter(
        self,
        control_output: Dict[str, Any],
        snapshot: Dict[str, Any],
        mode: str,
        obs_valid: bool,
        rl_valid: bool,
    ) -> Tuple[Dict[str, Any], str, str]:
        fallback_mode = mode
        fallback_reason = ""
        if not obs_valid and self.cfg.force_hover_on_state_loss:
            fallback_mode = "offboard_hover"
            fallback_reason = "stale_or_invalid_observation"
            self._logger.warning("Observation invalid; forcing offboard_hover fallback.")
        elif mode == "mpc_rl" and (not rl_valid) and self.cfg.force_pure_mpc_on_rl_failure:
            fallback_mode = "pure_mpc"
            fallback_reason = "rl_invalid"
            self._logger.warning("RL invalid; forcing pure_mpc fallback.")

        preview_pos = np.asarray(control_output["preview_pos"], dtype=np.float32)
        preview_vel = np.asarray(control_output["preview_vel"], dtype=np.float32)
        accel_cmd = np.asarray(control_output["accel_cmd"], dtype=np.float32)

        preview_pos = self._rate_limit_position(preview_pos)
        preview_vel = self._clamp_velocity(preview_vel)
        accel_cmd = self._clamp_acceleration(accel_cmd)

        filtered = dict(control_output)
        filtered["preview_pos"] = preview_pos.tolist()
        filtered["preview_vel"] = preview_vel.tolist()
        filtered["accel_cmd"] = accel_cmd.tolist()
        filtered["filtered_at"] = time.time()
        filtered["fallback_reason"] = fallback_reason
        return filtered, fallback_mode, fallback_reason

    def _rate_limit_position(self, preview_pos: np.ndarray) -> np.ndarray:
        if self._last_preview_pos is None:
            self._last_preview_pos = preview_pos.copy()
            return preview_pos
        delta = preview_pos - self._last_preview_pos
        norm = float(np.linalg.norm(delta))
        if norm > self.cfg.max_position_step_m:
            delta *= self.cfg.max_position_step_m / max(norm, 1e-6)
        self._last_preview_pos = self._last_preview_pos + delta
        return self._last_preview_pos.copy()

    def _clamp_velocity(self, preview_vel: np.ndarray) -> np.ndarray:
        vel = preview_vel.copy()
        xy_norm = float(np.linalg.norm(vel[:2]))
        if xy_norm > self.cfg.max_velocity_xy_mps:
            vel[:2] *= self.cfg.max_velocity_xy_mps / max(xy_norm, 1e-6)
        vel[2] = float(np.clip(vel[2], -self.cfg.max_velocity_z_mps, self.cfg.max_velocity_z_mps))
        self._last_preview_vel = vel.copy()
        return vel

    def _clamp_acceleration(self, accel_cmd: np.ndarray) -> np.ndarray:
        acc = accel_cmd.copy()
        xy_norm = float(np.linalg.norm(acc[:2]))
        if xy_norm > self.cfg.max_acc_xy_mps2:
            acc[:2] *= self.cfg.max_acc_xy_mps2 / max(xy_norm, 1e-6)
        acc[2] = float(np.clip(acc[2], -self.cfg.max_acc_z_mps2, self.cfg.max_acc_z_mps2))
        return acc
