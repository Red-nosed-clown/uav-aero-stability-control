#!/usr/bin/env python3
"""Export the trained NavRL actor checkpoint to ONNX for ROS deployment."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import yaml

try:
    import onnx  # noqa: F401
except Exception:
    onnx = None


ACTION_NAMES = [
    "cost_delta_q_y",
    "cost_delta_q_v",
    "cost_delta_r_u",
    "cost_w_left",
    "cost_w_right",
    "cost_w_emergency",
    "cost_w_speed",
]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location="cpu")
    if isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
        return checkpoint
    return {"policy_state_dict": checkpoint}


def extract_policy_state(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    state = checkpoint.get("policy_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a valid policy_state_dict.")
    return state


def build_lidar_encoder(lidar_vbeams: int, lidar_hbeams: int) -> nn.Sequential:
    encoder = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=(5, 3), padding=(2, 1)),
        nn.ELU(),
        nn.Conv2d(4, 16, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
        nn.ELU(),
        nn.Conv2d(16, 16, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1)),
        nn.ELU(),
        nn.Flatten(),
    )
    with torch.no_grad():
        flat_dim = int(encoder(torch.zeros(1, 1, lidar_vbeams, lidar_hbeams)).shape[-1])
    return nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=(5, 3), padding=(2, 1)),
        nn.ELU(),
        nn.Conv2d(4, 16, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
        nn.ELU(),
        nn.Conv2d(16, 16, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1)),
        nn.ELU(),
        nn.Flatten(),
        nn.Linear(flat_dim, 128),
        nn.LayerNorm(128),
    )


def make_feature_mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.LeakyReLU(),
        nn.LayerNorm(256),
        nn.Linear(256, 256),
        nn.LeakyReLU(),
        nn.LayerNorm(256),
    )


class ExportActor(nn.Module):
    def __init__(
        self,
        lidar_vbeams: int,
        lidar_hbeams: int,
        state_dim: int = 14,
        action_dim: int = 7,
        action_limit: float = 1.0,
    ) -> None:
        super().__init__()
        self.lidar_encoder = build_lidar_encoder(lidar_vbeams, lidar_hbeams)
        self.feature_mlp = make_feature_mlp(128 + state_dim)
        self.actor_mean = nn.Linear(256, action_dim)
        self.actor_std = nn.Parameter(torch.zeros(action_dim))
        self.action_limit = float(action_limit)

    def forward(self, lidar: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        lidar_feature = self.lidar_encoder(lidar)
        feature = torch.cat([lidar_feature, state], dim=-1)
        feature = self.feature_mlp(feature)
        loc = self.actor_mean(feature)
        return torch.tanh(loc) * self.action_limit


def remap_substate(policy_state: Dict[str, torch.Tensor], prefix: str, replacement: str = "") -> Dict[str, torch.Tensor]:
    remapped = {}
    for key, value in policy_state.items():
        if key.startswith(prefix):
            new_key = replacement + key[len(prefix) :]
            remapped[new_key] = value
    return remapped


def load_export_weights(model: ExportActor, policy_state: Dict[str, torch.Tensor]) -> None:
    lidar_state = remap_substate(policy_state, "feature_extractor.module.0.module.", "lidar_encoder.")
    feature_state = remap_substate(policy_state, "feature_extractor.module.2.module.", "feature_mlp.")
    actor_state = remap_substate(policy_state, "actor.module.0.module.")
    merged_state = {}
    merged_state.update(lidar_state)
    merged_state.update(feature_state)
    merged_state.update(actor_state)
    result = model.load_state_dict(merged_state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "Failed to load actor weights cleanly. "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )


def build_normalization_metadata(
    checkpoint_path: str,
    checkpoint: Dict[str, Any],
    state_dim: int,
    lidar_vbeams: int,
    lidar_hbeams: int,
    action_limit: float,
) -> Dict[str, Any]:
    return {
        "state_mean": [0.0] * state_dim,
        "state_std": [1.0] * state_dim,
        "state_normalization_source": "identity",
        "state_normalization_note": "Training currently feeds raw 14D state into the policy; no saved state normalization artifact was found.",
        "action_names": ACTION_NAMES,
        "action_limit": float(action_limit),
        "lidar_shape": [1, int(lidar_vbeams), int(lidar_hbeams)],
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "checkpoint_env_frames": int(checkpoint.get("env_frames", 0)),
        "checkpoint_saved_at": checkpoint.get("saved_at", ""),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a trained NavRL checkpoint.")
    parser.add_argument("--output", type=str, default="models/actor.onnx", help="Output ONNX path.")
    parser.add_argument(
        "--normalization-output",
        type=str,
        default="models/normalization.json",
        help="Where to write deployment normalization metadata.",
    )
    parser.add_argument(
        "--ppo-config",
        type=str,
        default="training/cfg/ppo.yaml",
        help="Path to the PPO config that contains actor.action_limit.",
    )
    parser.add_argument(
        "--drone-config",
        type=str,
        default="training/cfg/drone.yaml",
        help="Path to the drone config that contains lidar beam settings.",
    )
    parser.add_argument("--state-dim", type=int, default=14, help="Low-dimensional state size.")
    parser.add_argument("--action-dim", type=int, default=7, help="Action size.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if onnx is None:
        raise RuntimeError(
            "The Python package 'onnx' is required for export. "
            "Install it in the training environment, then rerun this script."
        )

    ppo_cfg = load_yaml(args.ppo_config)
    drone_cfg = load_yaml(args.drone_config)
    action_limit = float(ppo_cfg["algo"]["actor"]["action_limit"])
    lidar_vbeams = int(drone_cfg["sensor"]["lidar_vbeams"])
    lidar_hres = float(drone_cfg["sensor"]["lidar_hres"])
    lidar_hbeams = int(360 / lidar_hres)

    checkpoint = load_checkpoint(args.checkpoint)
    policy_state = extract_policy_state(checkpoint)

    model = ExportActor(
        lidar_vbeams=lidar_vbeams,
        lidar_hbeams=lidar_hbeams,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        action_limit=action_limit,
    )
    load_export_weights(model, policy_state)
    model.eval()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    norm_path = Path(args.normalization_output)
    norm_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_lidar = torch.zeros(1, 1, lidar_vbeams, lidar_hbeams, dtype=torch.float32)
    dummy_state = torch.zeros(1, args.state_dim, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_lidar, dummy_state),
        output_path,
        input_names=["lidar", "state"],
        output_names=["action"],
        dynamic_axes={
            "lidar": {0: "batch"},
            "state": {0: "batch"},
            "action": {0: "batch"},
        },
        opset_version=int(args.opset),
        do_constant_folding=True,
        dynamo=False,
    )

    metadata = build_normalization_metadata(
        checkpoint_path=args.checkpoint,
        checkpoint=checkpoint,
        state_dim=args.state_dim,
        lidar_vbeams=lidar_vbeams,
        lidar_hbeams=lidar_hbeams,
        action_limit=action_limit,
    )
    norm_path.write_text(json.dumps(metadata, indent=2))

    print(f"[export_actor_onnx] checkpoint: {Path(args.checkpoint).resolve()}")
    print(f"[export_actor_onnx] onnx saved to: {output_path.resolve()}")
    print(f"[export_actor_onnx] normalization metadata saved to: {norm_path.resolve()}")
    print(
        "[export_actor_onnx] exported deterministic actor: "
        "observation(lidar,state) -> 7D cost_params"
    )


if __name__ == "__main__":
    main()
