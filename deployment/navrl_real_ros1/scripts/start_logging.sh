#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(rospack find navrl_real_ros1 2>/dev/null || true)"
if [[ -n "${PACKAGE_ROOT}" ]]; then
  DEFAULT_CONFIG="${PACKAGE_ROOT}/configs/logger_real.yaml"
else
  DEFAULT_CONFIG="${SCRIPT_DIR}/../configs/logger_real.yaml"
fi

LOGGER_BIN="${SCRIPT_DIR}/state_logger_node.py"
if [[ ! -x "${LOGGER_BIN}" && -n "${PACKAGE_ROOT}" ]]; then
  LOGGER_BIN="${PACKAGE_ROOT}/scripts/state_logger_node.py"
fi

CONFIG_PATH="${1:-${DEFAULT_CONFIG}}"
if [[ $# -gt 0 ]]; then
  shift
fi

python3 "${LOGGER_BIN}" --config "${CONFIG_PATH}" "$@"
