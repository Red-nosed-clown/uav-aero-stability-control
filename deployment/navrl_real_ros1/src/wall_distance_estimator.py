"""Estimate left/right wall distance from real LiDAR or point-based wall metrics."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class WallEstimatorConfig:
    min_distance: float = 0.05
    max_distance: float = 10.0
    smoothing_alpha: float = 0.4


class WallDistanceEstimator:
    """Simple and robust first-pass wall metric estimator.

    This implementation assumes a planar scan centered on the vehicle.
    Angles with positive sign are treated as left-side measurements, and
    negative angles as right-side measurements.
    """

    def __init__(self, cfg: WallEstimatorConfig) -> None:
        self.cfg = cfg
        self._logger = logging.getLogger(self.__class__.__name__)
        self._last: Optional[Dict[str, float]] = None

    def estimate(self, ranges: Optional[np.ndarray], angles: Optional[np.ndarray]) -> Dict[str, float]:
        if ranges is None or angles is None or len(ranges) == 0:
            return self._fallback_metrics()

        ranges = np.asarray(ranges, dtype=np.float32)
        angles = np.asarray(angles, dtype=np.float32)
        valid = np.isfinite(ranges)
        if not np.any(valid):
            return self._fallback_metrics()

        clipped = np.clip(ranges[valid], self.cfg.min_distance, self.cfg.max_distance)
        valid_angles = angles[valid]

        left_mask = valid_angles > 0.0
        right_mask = valid_angles < 0.0

        dist_left = float(np.min(clipped[left_mask])) if np.any(left_mask) else self.cfg.max_distance
        dist_right = float(np.min(clipped[right_mask])) if np.any(right_mask) else self.cfg.max_distance
        min_wall_distance = min(dist_left, dist_right)
        denom = max(dist_left + dist_right, 1e-6)
        e_center = float((dist_right - dist_left) / denom)

        metrics = {
            "dist_left": dist_left,
            "dist_right": dist_right,
            "min_wall_distance": min_wall_distance,
            "e_center": e_center,
        }
        return self._smooth(metrics)

    def _smooth(self, metrics: Dict[str, float]) -> Dict[str, float]:
        if self._last is None:
            self._last = dict(metrics)
            return metrics
        alpha = float(self.cfg.smoothing_alpha)
        smoothed = {
            key: alpha * metrics[key] + (1.0 - alpha) * self._last[key]
            for key in metrics
        }
        self._last = smoothed
        return smoothed

    def _fallback_metrics(self) -> Dict[str, float]:
        self._logger.warning("Wall metrics missing; using conservative fallback distances.")
        metrics = {
            "dist_left": self.cfg.max_distance,
            "dist_right": self.cfg.max_distance,
            "min_wall_distance": self.cfg.max_distance,
            "e_center": 0.0,
        }
        return self._smooth(metrics)
