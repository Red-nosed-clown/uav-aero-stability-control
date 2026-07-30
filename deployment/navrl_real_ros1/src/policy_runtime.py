"""Minimal deployment runtime for the NavRL actor policy."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - optional dependency in the current workspace
    ort = None


ACTION_NAMES = [
    "cost_delta_q_y",
    "cost_delta_q_v",
    "cost_delta_r_u",
    "cost_w_left",
    "cost_w_right",
    "cost_w_emergency",
    "cost_w_speed",
]


@dataclass
class PolicyRuntimeConfig:
    model_path: str = "models/actor.onnx"
    normalization_path: str = "models/normalization.json"
    action_limit: float = 1.0
    low_pass_alpha: float = 0.35
    max_action_delta: float = 0.10
    inference_timeout_sec: float = 0.03


class PolicyRuntime:
    """Load the actor model and produce safe deployment actions."""

    def __init__(self, cfg: PolicyRuntimeConfig) -> None:
        self.cfg = cfg
        self._logger = logging.getLogger(self.__class__.__name__)
        self._session = None
        self._disabled_reason = ""
        self._last_action = np.zeros(7, dtype=np.float32)
        self._normalization = self._load_normalization(cfg.normalization_path)
        self._load_session()

    def infer(self, obs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, Any]]:
        start = time.time()
        safe_default = self.safe_zero_action()
        if self._session is None:
            return safe_default, {"ok": False, "reason": self._disabled_reason or "policy_session_unavailable", "latency_ms": 0.0}

        try:
            state = self._normalize_state(np.asarray(obs["state"], dtype=np.float32))
            lidar = np.asarray(obs["lidar"], dtype=np.float32)
            action = self._run_model(state, lidar)
            action = self._postprocess(action)
        except Exception as exc:
            self._logger.warning("Policy inference failed: %s", exc)
            return safe_default, {"ok": False, "reason": str(exc), "latency_ms": (time.time() - start) * 1000.0}

        latency = time.time() - start
        ok = latency <= self.cfg.inference_timeout_sec
        if not ok:
            self._logger.warning("Policy inference timeout: %.4fs", latency)
            action = safe_default
        return action, {"ok": ok, "reason": "" if ok else "timeout", "latency_ms": latency * 1000.0}

    def safe_zero_action(self) -> np.ndarray:
        return np.zeros(7, dtype=np.float32)

    def _load_session(self) -> None:
        if ort is None:
            self._disabled_reason = "onnxruntime_not_installed"
            self._logger.warning("onnxruntime is not installed; RL deployment will stay in safe-zero mode.")
            return
        model_path = Path(self.cfg.model_path)
        if not model_path.exists() or model_path.stat().st_size == 0:
            self._disabled_reason = f"model_missing_or_empty:{model_path}"
            self._logger.warning("Model file missing or empty: %s", model_path)
            return
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._disabled_reason = ""

    def _run_model(self, state: np.ndarray, lidar: np.ndarray) -> np.ndarray:
        inputs = {}
        session_inputs = self._session.get_inputs()
        if len(session_inputs) == 1:
            inputs[session_inputs[0].name] = state.reshape(1, -1)
        else:
            inputs[session_inputs[0].name] = lidar.reshape(1, *lidar.shape)
            inputs[session_inputs[1].name] = state.reshape(1, -1)
        outputs = self._session.run(None, inputs)
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

    def _postprocess(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != 7:
            raise ValueError(f"Expected 7 actions, got {action.shape[0]}")
        action = np.clip(action, -self.cfg.action_limit, self.cfg.action_limit)
        delta = np.clip(action - self._last_action, -self.cfg.max_action_delta, self.cfg.max_action_delta)
        action = self._last_action + delta
        alpha = float(self.cfg.low_pass_alpha)
        action = alpha * action + (1.0 - alpha) * self._last_action
        self._last_action = action.astype(np.float32)
        return self._last_action.copy()

    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        mean = np.asarray(self._normalization.get("state_mean", [0.0] * len(state)), dtype=np.float32)
        std = np.asarray(self._normalization.get("state_std", [1.0] * len(state)), dtype=np.float32)
        std = np.clip(std, 1e-6, None)
        return (state - mean) / std

    @staticmethod
    def _load_normalization(path: str) -> Dict[str, Any]:
        p = Path(path)
        if not p.exists():
            return {}
        return json.loads(p.read_text())
