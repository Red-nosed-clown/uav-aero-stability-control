"""Build MAVROS attitude/thrust setpoints from world-frame accel and yaw commands."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class AttitudeSetpointConfig:
    gravity_mps2: float = 9.81
    hover_thrust: float = 0.5
    min_thrust: float = 0.1
    max_thrust: float = 0.9
    max_tilt_rad: float = 0.35


class AttitudeSetpointBuilder:
    """Convert world-frame accel + yaw into a base_link/ENU attitude target."""

    def __init__(self, cfg: AttitudeSetpointConfig) -> None:
        self.cfg = cfg

    def build(self, control_output: Dict[str, Any]) -> Dict[str, Any]:
        accel_cmd = np.asarray(control_output.get("accel_cmd", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)
        target_yaw = float(control_output.get("target_yaw", 0.0))
        desired_quat, thrust_cmd, command_tilt_rad = self._accel_to_attitude_thrust(accel_cmd, target_yaw)

        built = dict(control_output)
        built["desired_quat"] = desired_quat.tolist()
        built["thrust_cmd"] = float(thrust_cmd)
        built["command_tilt_rad"] = float(command_tilt_rad)
        return built

    def _accel_to_attitude_thrust(self, accel_cmd: np.ndarray, target_yaw: float) -> Tuple[np.ndarray, float, float]:
        accel_cmd = np.asarray(accel_cmd, dtype=np.float32).reshape(3)
        total_acc = accel_cmd + np.array([0.0, 0.0, self.cfg.gravity_mps2], dtype=np.float32)

        # We keep thrust positive-only for PX4 attitude control. If commanded
        # downward acceleration exceeds gravity, clamp to a tiny upward thrust.
        total_acc[2] = max(float(total_acc[2]), 1e-3)

        lateral_norm = float(np.linalg.norm(total_acc[:2]))
        max_lateral = float(total_acc[2]) * np.tan(max(float(self.cfg.max_tilt_rad), 1e-3))
        if lateral_norm > max(max_lateral, 1e-6):
            total_acc[:2] *= max_lateral / lateral_norm
            lateral_norm = max_lateral

        thrust_dir = total_acc / max(float(np.linalg.norm(total_acc)), 1e-6)
        command_tilt_rad = float(np.arctan2(lateral_norm, max(float(total_acc[2]), 1e-6)))

        yaw_axis = np.array([np.cos(target_yaw), np.sin(target_yaw), 0.0], dtype=np.float32)
        body_y = np.cross(thrust_dir, yaw_axis)
        body_y_norm = float(np.linalg.norm(body_y))
        if body_y_norm < 1e-6:
            yaw_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            body_y = np.cross(thrust_dir, yaw_axis)
            body_y_norm = float(np.linalg.norm(body_y))
        body_y /= max(body_y_norm, 1e-6)
        body_x = np.cross(body_y, thrust_dir)
        body_x /= max(float(np.linalg.norm(body_x)), 1e-6)

        rotation = np.column_stack((body_x, body_y, thrust_dir))
        quat_xyzw = self._rotation_matrix_to_quaternion(rotation)
        thrust_cmd = float(
            np.clip(
                self.cfg.hover_thrust * (float(np.linalg.norm(total_acc)) / max(self.cfg.gravity_mps2, 1e-6)),
                self.cfg.min_thrust,
                self.cfg.max_thrust,
            )
        )
        return quat_xyzw, thrust_cmd, command_tilt_rad

    @staticmethod
    def _rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
        m = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        trace = float(np.trace(m))
        if trace > 0.0:
            s = 2.0 * np.sqrt(trace + 1.0)
            qw = 0.25 * s
            qx = (m[2, 1] - m[1, 2]) / s
            qy = (m[0, 2] - m[2, 0]) / s
            qz = (m[1, 0] - m[0, 1]) / s
        elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
        quat = np.asarray([qx, qy, qz, qw], dtype=np.float32)
        quat /= max(float(np.linalg.norm(quat)), 1e-6)
        return quat
