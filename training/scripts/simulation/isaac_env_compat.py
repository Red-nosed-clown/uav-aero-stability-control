import importlib.util
import sys
from pathlib import Path

from omni_drones.utils.torchrl import AgentSpec


_MODULE_NAME = "_navrl_isaac_env_runtime"
_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "OmniDrones"
    / "omni_drones"
    / "envs"
    / "isaac_env.py"
)


def _load_isaac_env_module():
    module = sys.modules.get(_MODULE_NAME)
    if module is not None:
        return module

    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load IsaacEnv module from {_MODULE_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def get_isaac_env_class():
    return _load_isaac_env_module().IsaacEnv


IsaacEnv = get_isaac_env_class()
