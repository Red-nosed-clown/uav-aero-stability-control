import datetime
import importlib
import os
import signal
import traceback

import hydra
import torch
from omni.isaac.kit import SimulationApp
from torch.utils.tensorboard import SummaryWriter
from torchrl.envs.transforms import Compose, TransformedEnv
from torchrl.envs.utils import ExplorationType


# Keep the same JIT guards as train.py.
torch._C._jit_set_nvfuser_enabled(False)
torch._C._jit_set_texpr_fuser_enabled(False)
torch._C._jit_override_can_fuse_on_cpu(False)
torch._C._jit_override_can_fuse_on_gpu(False)
os.environ["PYTORCH_NVFUSER_DISABLE"] = "1"


FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cfg")


class ReloadRequested(Exception):
    pass


class ReloadInterruptHandler:
    def __init__(self):
        self.stop_requested = False
        self._collector_interruptor = None
        self._previous_handler = None

    def install(self):
        self._previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_sigint)

    def restore(self):
        if self._previous_handler is not None:
            signal.signal(signal.SIGINT, self._previous_handler)
            self._previous_handler = None

    def bind_interruptor(self, interruptor):
        self._collector_interruptor = interruptor
        self.stop_requested = False

    def clear(self):
        self._collector_interruptor = None
        self.stop_requested = False

    def _handle_sigint(self, signum, frame):
        if self.stop_requested:
            raise KeyboardInterrupt
        self.stop_requested = True
        if self._collector_interruptor is not None:
            try:
                self._collector_interruptor.stop_collection()
            except Exception:
                pass
        print(
            "\n[NavRL reload] Stop requested. Finishing the current batch and returning to the reload prompt."
        )


def build_experiment_tag(cfg):
    parts = []
    parts.append("rl" if cfg.env.use_rl else "nominal")
    parts.append("aero" if cfg.env.use_aero else "noaero")
    if cfg.env.use_noise:
        parts.append(f"noise{cfg.env.noise_std:g}")
    parts.append("reload")
    return "_".join(parts)


def prompt_reload_or_quit(message: str) -> str:
    try:
        return input(
            f"\n[NavRL reload] {message} "
            "Press Enter to reload, or type 'q' to quit Isaac Sim: "
        ).strip().lower()
    except EOFError:
        return "q"


def load_runtime_modules():
    from omni_drones.robots.robot import RobotBase
    from simulation.isaac_env_compat import get_isaac_env_class

    IsaacEnv = get_isaac_env_class()

    from control import batch_mpc
    from evaluation import flight_metrics
    from learning import ppo, ppo_components
    from simulation import frames, navigation_env

    # IsaacEnv rejects redefining the same subclass name on reload.
    IsaacEnv.REGISTRY.pop("NavigationEnv", None)
    IsaacEnv.REGISTRY.pop("navigationenv", None)
    RobotBase._robots.clear()

    importlib.invalidate_caches()
    importlib.reload(batch_mpc)
    importlib.reload(flight_metrics)
    importlib.reload(ppo_components)
    importlib.reload(ppo)
    importlib.reload(frames)
    importlib.reload(navigation_env)
    return navigation_env, ppo, flight_metrics


def close_runtime_objects(collector=None, writer=None, env=None):
    if collector is not None:
        try:
            collector.shutdown()
        except Exception:
            pass
    if writer is not None:
        try:
            writer.close()
        except Exception:
            pass
    if env is not None:
        try:
            env.close()
        except Exception:
            pass
    # IsaacEnv.close() is currently a no-op in this repo; force runtime cleanup
    # so the next reload can spawn robots again.
    try:
        import omni.isaac.core.utils.stage as stage_utils
        from omni.isaac.core.simulation_context import SimulationContext
        from omni_drones.robots import RobotBase

        sim = SimulationContext.instance()
        if sim is not None:
            try:
                sim.stop()
            except Exception:
                pass
            try:
                sim.clear()
            except Exception:
                pass
            try:
                sim.clear_all_callbacks()
            except Exception:
                pass

        try:
            stage_utils.clear_stage()
        except Exception:
            pass

        try:
            SimulationContext.clear_instance()
        except Exception:
            pass

        RobotBase._robots.clear()
    except Exception:
        pass


def run_training_session(cfg, env_module, ppo_module, metrics_module, interrupt_handler):
    from omni_drones.robots import RobotBase
    from omni_drones.utils.torchrl import EpisodeStats, SyncDataCollector
    from torchrl.collectors.collectors import _Interruptor

    experiment_tag = build_experiment_tag(cfg)
    log_name = f"{cfg.tensorboard.name}_{experiment_tag}"
    log_dir = os.path.join(
        cfg.tensorboard.log_dir,
        log_name + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[NavRL reload] Session logs: {log_dir}")

    env = None
    collector = None
    try:
        RobotBase._robots.clear()
        env = env_module.NavigationEnv(cfg)
        transformed_env = TransformedEnv(env, Compose()).train()
        transformed_env.set_seed(cfg.seed)

        if cfg.env.use_rl:
            policy = ppo_module.PPO(
                cfg.algo,
                transformed_env.observation_spec,
                transformed_env.action_spec,
                cfg.device,
            )
        else:
            policy = ppo_module.ZeroPolicy(transformed_env.action_spec, cfg.device)

        episode_stats_keys = metrics_module.select_episode_stat_keys([
            k
            for k in transformed_env.observation_spec.keys(True, True)
            if isinstance(k, tuple) and k[0] == "stats"
        ])
        episode_stats = EpisodeStats(episode_stats_keys)

        collector = SyncDataCollector(
            transformed_env,
            policy=policy,
            frames_per_batch=cfg.env.num_envs * cfg.algo.training_frame_num,
            total_frames=cfg.max_frame_num,
            device=cfg.device,
            return_same_td=True,
            exploration_type=(
                ExplorationType.RANDOM if cfg.env.use_rl else ExplorationType.MEAN
            ),
            interruptor=_Interruptor(),
        )
        interrupt_handler.bind_interruptor(collector.interruptor)

        print(
            f"[NavRL reload] Running | "
            f"{'PPO residual RL' if cfg.env.use_rl else 'Nominal only'} | "
            f"use_rl={cfg.env.use_rl} | use_aero={cfg.env.use_aero} | use_noise={cfg.env.use_noise}"
        )
        print("[NavRL reload] Press Ctrl+C once to stop the current run and return to the reload prompt.")

        for i, data in enumerate(collector):
            if interrupt_handler.stop_requested:
                raise ReloadRequested
            info = {
                "env_frames": collector._frames,
                "rollout_fps": collector._fps,
                "config/use_rl": float(cfg.env.use_rl),
                "config/use_aero": float(cfg.env.use_aero),
                "config/use_noise": float(cfg.env.use_noise),
            }
            if cfg.env.use_rl:
                info.update(
                    {
                        "config/actor_action_limit": float(cfg.algo.actor.action_limit),
                        "config/mpc_delta_q_y_gain": float(cfg.env.mpc.delta_q_y_gain),
                        "config/mpc_safe_bias_gain": float(cfg.env.mpc.safe_bias_gain),
                        "config/mpc_speed_reduction_gain": float(cfg.env.mpc.speed_reduction_gain),
                        "config/actor_lr": float(cfg.algo.actor.learning_rate),
                        "config/critic_lr": float(cfg.algo.critic.learning_rate),
                        "config/feature_lr": float(cfg.algo.feature_extractor.learning_rate),
                        "config/entropy_coef": float(cfg.algo.entropy_loss_coefficient),
                        "config/reward_scale": float(cfg.algo.reward_scale),
                        "config/actor_max_grad_norm": float(cfg.algo.actor.max_grad_norm),
                        "config/critic_max_grad_norm": float(cfg.algo.critic.max_grad_norm),
                    }
                )
            info.update(metrics_module.collect_live_metrics(data, cfg, prefix="train/live"))

            if cfg.env.use_rl:
                train_loss_stats = policy.update(data)
                info.update({f"train/rl/{k}": v for k, v in train_loss_stats.items()})

            episode_stats.add(data)
            if len(episode_stats) >= transformed_env.num_envs:
                stats = {
                    "train/" + (".".join(k) if isinstance(k, tuple) else k): torch.mean(v.float()).item()
                    for k, v in episode_stats.pop().items(True, True)
                }
                info.update(stats)

            if interrupt_handler.stop_requested:
                raise ReloadRequested

            if i % cfg.eval_interval == 0:
                print(f"[NavRL reload] Evaluating at step {i}")
                env.enable_render(True)
                env.eval()
                policy.eval()
                eval_info = metrics_module.evaluate(
                    env=transformed_env,
                    policy=policy,
                    seed=cfg.seed,
                    cfg=cfg,
                    exploration_type=ExplorationType.MEAN,
                )
                env.enable_render(not cfg.headless)
                env.train()
                policy.train()
                env.reset()
                info.update(eval_info)

            info = metrics_module.filter_tensorboard_info(info)

            for key, value in info.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar(key, value, i)
                elif hasattr(value, "item"):
                    writer.add_scalar(key, value.item(), i)

            if cfg.env.use_rl and i % cfg.save_interval == 0 and i > 0:
                ckpt_path = os.path.join(log_dir, f"checkpoint_{i}.pt")
                torch.save(policy.state_dict(), ckpt_path)
                print(f"[NavRL reload] Saved checkpoint: {ckpt_path}")
    finally:
        interrupt_handler.clear()
        close_runtime_objects(collector=collector, writer=writer, env=env)


@hydra.main(config_path=FILE_PATH, config_name="train", version_base=None)
def main(cfg):
    sim_app = SimulationApp({"headless": cfg.headless, "anti_aliasing": 1})
    interrupt_handler = ReloadInterruptHandler()
    interrupt_handler.install()
    try:
        while True:
            try:
                env_module, ppo_module, metrics_module = load_runtime_modules()
                print("\n" + "=" * 72)
                print(
                    f"[NavRL reload] Modules refreshed at "
                    f"{datetime.datetime.now().strftime('%H:%M:%S')}"
                )
                print("=" * 72)
                run_training_session(cfg, env_module, ppo_module, metrics_module, interrupt_handler)
            except ReloadRequested:
                choice = prompt_reload_or_quit("Current run interrupted.")
                if choice == "q":
                    break
                continue
            except KeyboardInterrupt:
                choice = prompt_reload_or_quit("Current run interrupted.")
                if choice == "q":
                    break
                continue
            except Exception:
                traceback.print_exc()
                choice = prompt_reload_or_quit("Fix the code, then")
                if choice == "q":
                    break
    finally:
        interrupt_handler.restore()
        print("[NavRL reload] Closing SimulationApp.")
        sim_app.close()


if __name__ == "__main__":
    main()
