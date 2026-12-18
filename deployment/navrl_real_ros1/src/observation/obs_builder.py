"""Build deployment observations that match the 14D simulation state order."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from control.mpc_core import compute_wall_risk


STATE_NAMES = [
    "rpos_unit_g_x",
    "rpos_unit_g_y",
    "rpos_unit_g_z",
    "distance_2d",
    "distance_z",
    "vel_g_x",
    "vel_g_y",
    "vel_g_z",
    "dist_left",
    "dist_right",
    "e_center",
    "d_margin",
    "current_speed",
    "risk_score",
]


@dataclass
class ObservationConfig:
    lidar_vbeams: int = 16
    lidar_hbeams: int = 36
    lidar_fill_value: float = 10.0
    wall_margin: float = 0.17
    risk_activation_margin: float = 0.28
    max_speed_xy: float = 1.5
    risk_speed_weight: float = 0.35


class ObservationBuilder:
    """Construct the deployment observation in the exact training order."""

    def __init__(self, cfg: ObservationConfig) -> None:
        self.cfg = cfg

    def build_observation(
        self,
        state: Dict[str, Any],
        reference: Dict[str, Any],
        wall_metrics: Dict[str, float],
        lidar_scan: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        position = np.asarray(state["position"], dtype=np.float32)
        velocity = np.asarray(state["velocity"], dtype=np.float32)
        ref_pos = np.asarray(reference["ref_pos"], dtype=np.float32)
        goal_pos = np.asarray(reference["goal_pos"], dtype=np.float32)
        ref_vel = np.asarray(reference.get("ref_vel", np.zeros(3, dtype=np.float32)), dtype=np.float32)

        rpos = ref_pos - position
        goal_rpos = goal_pos - position
        distance = max(float(np.linalg.norm(rpos)), 1e-6)
        distance_2d = float(np.linalg.norm(rpos[:2]))
        distance_z = float(rpos[2])

        target_dir = ref_vel.copy()
        target_dir[2] = 0.0
        if np.linalg.norm(target_dir) < 1e-6:
            target_dir = goal_rpos.copy()
            target_dir[2] = 0.0
        if np.linalg.norm(target_dir) < 1e-6:
            target_dir = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        rpos_unit = rpos / distance
        rpos_unit_g = self._vec_to_new_frame(rpos_unit, target_dir)
        vel_g = self._vec_to_new_frame(velocity, target_dir)

        dist_left = float(wall_metrics["dist_left"])
        dist_right = float(wall_metrics["dist_right"])
        e_center = float(wall_metrics.get("e_center", 0.0))
        current_speed = float(np.linalg.norm(velocity[:2]))
        risk_score, min_wall_distance, wall_proximity, speed_ratio, d_margin = compute_wall_risk(
            dist_left=dist_left,
            dist_right=dist_right,
            speed_xy=current_speed,
            wall_margin=self.cfg.wall_margin,
            activation_margin=self.cfg.risk_activation_margin,
            max_speed_xy=self.cfg.max_speed_xy,
            speed_weight=self.cfg.risk_speed_weight,
        )

        state_vector = np.asarray([
            rpos_unit_g[0],
            rpos_unit_g[1],
            rpos_unit_g[2],
            distance_2d,
            distance_z,
            vel_g[0],
            vel_g[1],
            vel_g[2],
            dist_left,
            dist_right,
            e_center,
            d_margin,
            current_speed,
            risk_score,
        ], dtype=np.float32)

        lidar_tensor = self._build_lidar_tensor(lidar_scan)
        debug = {
            "state_named": self.state_to_dict(state_vector),
            "distance": distance,
            "goal_distance": float(np.linalg.norm(goal_rpos)),
            "min_wall_distance": min_wall_distance,
            "wall_proximity": wall_proximity,
            "speed_ratio": speed_ratio,
        }
        return {
            "state": state_vector,
            "lidar": lidar_tensor,
            "debug": debug,
        }

    def state_to_dict(self, state_vector: np.ndarray) -> Dict[str, float]:
        state_vector = np.asarray(state_vector, dtype=np.float32).reshape(-1)
        return {name: float(state_vector[idx]) for idx, name in enumerate(STATE_NAMES)}

    def _build_lidar_tensor(self, lidar_scan: Optional[np.ndarray]) -> np.ndarray:
        shape = (1, self.cfg.lidar_vbeams, self.cfg.lidar_hbeams)
        if lidar_scan is None:
            return np.full(shape, self.cfg.lidar_fill_value, dtype=np.float32)
        arr = np.asarray(lidar_scan, dtype=np.float32)
        if arr.shape == shape:
            return arr
        if arr.ndim == 1 and arr.size == self.cfg.lidar_hbeams:
            tiled = np.tile(arr[None, None, :], (1, self.cfg.lidar_vbeams, 1))
            return tiled.astype(np.float32)
        flat = np.full(np.prod(shape), self.cfg.lidar_fill_value, dtype=np.float32)
        copy_count = min(flat.size, arr.size)
        flat[:copy_count] = arr.reshape(-1)[:copy_count]
        return flat.reshape(shape)

    @staticmethod
    def _vec_to_new_frame(vec: np.ndarray, forward: np.ndarray) -> np.ndarray:
        vec = np.asarray(vec, dtype=np.float32)
        forward = np.asarray(forward, dtype=np.float32)
        forward_norm = max(float(np.linalg.norm(forward)), 1e-6)
        x_axis = forward / forward_norm
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        y_axis = np.cross(world_up, x_axis)
        y_norm = float(np.linalg.norm(y_axis))
        if y_norm < 1e-6:
            y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            y_axis /= y_norm
        z_axis = np.cross(x_axis, y_axis)
        return np.array([
            float(np.dot(vec, x_axis)),
            float(np.dot(vec, y_axis)),
            float(np.dot(vec, z_axis)),
        ], dtype=np.float32)
