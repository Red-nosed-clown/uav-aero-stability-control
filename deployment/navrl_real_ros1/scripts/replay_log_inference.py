#!/usr/bin/env python3
"""Replay recorded JSON snapshots through the deployment policy and MPC runtime."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PACKAGE_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from control.mpc_core import MPCConfig, MPCController
from policy_runtime import PolicyRuntime, PolicyRuntimeConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="Path to a JSONL snapshot log.")
    parser.add_argument("--model", default="models/actor.onnx")
    args = parser.parse_args()

    runtime = PolicyRuntime(PolicyRuntimeConfig(model_path=args.model, normalization_path="models/normalization.json"))
    controller = MPCController(MPCConfig())

    for line in Path(args.log).read_text().splitlines():
        item = json.loads(line)
        obs = {
            "state": np.asarray(item["state"], dtype=np.float32),
            "lidar": np.asarray(item.get("lidar", np.zeros((1, 16, 36), dtype=np.float32)), dtype=np.float32),
        }
        action, policy_info = runtime.infer(obs)
        result = controller.forward(item["root_state"], item["target_pos"], item.get("target_vel"), cost_params=action)
        print(json.dumps({"action": action.tolist(), "policy": policy_info, "safe_bias_y": result["safe_bias_y"], "speed_scale": result["speed_scale"]}))


if __name__ == "__main__":
    main()
