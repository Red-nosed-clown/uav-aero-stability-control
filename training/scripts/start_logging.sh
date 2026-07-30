#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_CONFIG="${SCRIPT_DIR}/../config/logger_topics.yaml"

CONFIG_PATH="${1:-${DEFAULT_CONFIG}}"
if [[ $# -gt 0 ]]; then
  shift
fi

python3 "${SCRIPT_DIR}/state_logger_node.py" --config "${CONFIG_PATH}" "$@"
