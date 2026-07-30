"""Mode switching logic for offboard_hover, pure_mpc, and mpc_rl."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass


VALID_MODES = {"offboard_hover", "pure_mpc", "mpc_rl"}


@dataclass
class ModeStatus:
    mode: str = "offboard_hover"
    rl_enabled: bool = False
    reason: str = "startup"


class ModeManager:
    """Central authority for safe mode transitions."""

    def __init__(self, default_mode: str = "offboard_hover") -> None:
        if default_mode not in VALID_MODES:
            raise ValueError(f"Unsupported default mode: {default_mode}")
        self._lock = threading.Lock()
        self._logger = logging.getLogger(self.__class__.__name__)
        self._status = ModeStatus(mode=default_mode, rl_enabled=(default_mode == "mpc_rl"))

    def get_status(self) -> ModeStatus:
        with self._lock:
            return ModeStatus(**self._status.__dict__)

    def set_mode(self, mode: str, reason: str = "external_request") -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        with self._lock:
            self._status.mode = mode
            self._status.rl_enabled = mode == "mpc_rl"
            self._status.reason = reason
        self._logger.warning("Mode changed to %s (%s)", mode, reason)

    def force_pure_mpc(self, reason: str) -> None:
        self.set_mode("pure_mpc", reason=reason)

    def disable_rl(self, reason: str) -> None:
        with self._lock:
            if self._status.mode == "mpc_rl":
                self._status.mode = "pure_mpc"
            self._status.rl_enabled = False
            self._status.reason = reason
        self._logger.warning("RL disabled (%s)", reason)

    def restore_rl(self, reason: str = "manual_restore") -> None:
        self.set_mode("mpc_rl", reason=reason)
