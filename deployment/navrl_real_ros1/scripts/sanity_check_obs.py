#!/usr/bin/env python3
"""Sanity-check the deployment observation builder against the 14D training order."""
import os
import sys
import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PACKAGE_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from observation.obs_builder import ObservationBuilder, ObservationConfig


def main() -> None:
    cfg = ObservationConfig(lidar_vbeams=16, lidar_hbeams=36)
    builder = ObservationBuilder(cfg)
    state = {
        "position": np.array([0.0, 0.1, 1.5], dtype=np.float32),
        "velocity": np.array([1.0, 0.05, 0.0], dtype=np.float32),
    }
    reference = {
        "ref_pos": np.array([1.0, 0.0, 1.5], dtype=np.float32),
        "goal_pos": np.array([5.0, 0.0, 1.5], dtype=np.float32),
        "ref_vel": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    }
    wall_metrics = {
        "dist_left": 0.30,
        "dist_right": 0.50,
        "e_center": 0.25,
        "min_wall_distance": 0.30,
    }
    obs = builder.build_observation(state, reference, wall_metrics, lidar_scan=None)
    print("state shape:", obs["state"].shape)
    print("lidar shape:", obs["lidar"].shape)
    print("state:", obs["state"])


if __name__ == "__main__":
    main()
