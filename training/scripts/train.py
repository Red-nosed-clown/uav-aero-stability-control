# ==============================================================================
import os
import datetime

import torch

# PyTorch 2.x 关闭融合算子的终极命令
torch._C._jit_set_nvfuser_enabled(False)
torch._C._jit_set_texpr_fuser_enabled(False)
torch._C._jit_override_can_fuse_on_cpu(False)
torch._C._jit_override_can_fuse_on_gpu(False)

# 备用环境变量
os.environ["PYTORCH_NVFUSER_DISABLE"] = "1"
# ==============================================================================

import hydra
from hydra.utils import to_absolute_path
from omni.isaac.kit import SimulationApp
from torch.utils.tensorboard import SummaryWriter
from torchrl.envs.transforms import Compose, TransformedEnv
from torchrl.envs.utils import ExplorationType

from omni_drones.utils.torchrl import EpisodeStats, SyncDataCollector
from learning.ppo import PPO, ZeroPolicy
from evaluation.flight_metrics import evaluate, collect_live_metrics, select_episode_stat_keys, filter_tensorboard_info

FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cfg")


def build_experiment_tag(cfg):
    parts = []
    parts.append("rl" if cfg.env.use_rl else "nominal")
    parts.append("aero" if cfg.env.use_aero else "noaero")
    if cfg.env.use_noise:
        parts.append(f"noise{cfg.env.noise_std:g}")
    return "_".join(parts)


def _resolve_optional_path(raw_path: str) -> str:
    raw_path = str(raw_path or "").strip()
    if not raw_path:
        return ""
    if os.path.isabs(raw_path):
        return raw_path
    return to_absolute_path(raw_path)


def resolve_resume_path(cfg):
    return _resolve_optional_path(getattr(cfg, "resume_ckpt", ""))


def resolve_resume_log_dir(cfg, checkpoint):
    explicit_log_dir = _resolve_optional_path(getattr(cfg, "resume_log_dir", ""))
    if explicit_log_dir:
        return explicit_log_dir
    if isinstance(checkpoint, dict):
        return _resolve_optional_path(checkpoint.get("log_dir", ""))
    return ""


def load_checkpoint_payload(ckpt_path, device):
    return torch.load(ckpt_path, map_location=device)


def load_policy_checkpoint(policy, checkpoint):
    step_offset = 0
    env_frame_offset = 0

    if isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
        policy.load_state_dict(checkpoint["policy_state_dict"])

        optim_pairs = [
            ("feature_extractor_optim", "feature_extractor_optim_state_dict"),
            ("actor_optim", "actor_optim_state_dict"),
            ("critic_optim", "critic_optim_state_dict"),
        ]
        for optim_attr, state_key in optim_pairs:
            optim = getattr(policy, optim_attr, None)
            state_dict = checkpoint.get(state_key)
            if optim is not None and state_dict is not None:
                optim.load_state_dict(state_dict)

        step_offset = int(checkpoint.get("step", 0))
        env_frame_offset = int(checkpoint.get("env_frames", 0))
    else:
        policy.load_state_dict(checkpoint)

    return step_offset, env_frame_offset


def build_training_checkpoint(policy, cfg, step, env_frames, source_ckpt, log_dir):
    checkpoint = {
        "policy_state_dict": policy.state_dict(),
        "step": int(step),
        "env_frames": int(env_frames),
        "log_dir": log_dir,
        "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_ckpt": source_ckpt,
    }
    if cfg.env.use_rl:
        checkpoint.update(
            {
                "feature_extractor_optim_state_dict": policy.feature_extractor_optim.state_dict(),
                "actor_optim_state_dict": policy.actor_optim.state_dict(),
                "critic_optim_state_dict": policy.critic_optim.state_dict(),
            }
        )
    return checkpoint


@hydra.main(config_path=FILE_PATH, config_name="train", version_base=None)
def main(cfg):
    resume_ckpt = resolve_resume_path(cfg)
    resume_payload = None
    if cfg.env.use_rl and resume_ckpt:
        if not os.path.exists(resume_ckpt):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")
        resume_payload = load_checkpoint_payload(resume_ckpt, cfg.device)

    sim_app = SimulationApp({"headless": cfg.headless, "anti_aliasing": 1})

    experiment_tag = build_experiment_tag(cfg)
    default_log_dir = os.path.join(
        cfg.tensorboard.log_dir,
        f"{cfg.tensorboard.name}_{experiment_tag}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    log_dir = resolve_resume_log_dir(cfg, resume_payload) or default_log_dir
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[NavRL] Start Training, logs will be saved to: {log_dir}")
    print(
        f"[NavRL] Mode | {'PPO cost-parameter RL' if cfg.env.use_rl else 'Nominal only'} | "
        f"use_rl={cfg.env.use_rl} | use_aero={cfg.env.use_aero} | use_noise={cfg.env.use_noise}"
    )

    from simulation.navigation_env import NavigationEnv

    env = NavigationEnv(cfg)
    transformed_env = TransformedEnv(env, Compose()).train()
    transformed_env.set_seed(cfg.seed)

    if cfg.env.use_rl:
        policy = PPO(cfg.algo, transformed_env.observation_spec, transformed_env.action_spec, cfg.device)
    else:
        policy = ZeroPolicy(transformed_env.action_spec, cfg.device)

    step_offset = 0
    env_frame_offset = 0
    if cfg.env.use_rl and resume_payload is not None:
        step_offset, env_frame_offset = load_policy_checkpoint(policy, resume_payload)
        print(
            f"[NavRL] Resumed from checkpoint: {resume_ckpt}\n"
            f"[NavRL] Resumed step: {step_offset}\n"
            f"[NavRL] Resumed env_frames: {env_frame_offset}\n"
            f"[NavRL] Resumed log_dir: {log_dir}"
        )

    episode_stats_keys = select_episode_stat_keys([
        k for k in transformed_env.observation_spec.keys(True, True)
        if isinstance(k, tuple) and k[0] == "stats"
    ])
    episode_stats = EpisodeStats(episode_stats_keys)

    frames_per_batch = int(cfg.env.num_envs) * int(cfg.algo.training_frame_num)
    total_frame_budget = int(float(cfg.max_frame_num))
    remaining_frames = max(total_frame_budget - env_frame_offset, 0)
    if remaining_frames <= 0:
        print(
            f"[NavRL] No remaining frames to train. "
            f"max_frame_num={total_frame_budget}, resumed_env_frames={env_frame_offset}"
        )
        writer.close()
        sim_app.close()
        return

    collector = SyncDataCollector(
        transformed_env,
        policy=policy,
        frames_per_batch=frames_per_batch,
        total_frames=remaining_frames,
        device=cfg.device,
        return_same_td=True,
        exploration_type=ExplorationType.RANDOM if cfg.env.use_rl else ExplorationType.MEAN,
    )

    last_global_step = step_offset
    last_env_frames = env_frame_offset

    for batch_idx, data in enumerate(collector, start=1):
        global_step = step_offset + batch_idx
        env_frames = env_frame_offset + collector._frames
        last_global_step = global_step
        last_env_frames = env_frames

        info = {
            "env_frames": env_frames,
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
                    "config/resume_loaded": float(bool(resume_ckpt)),
                }
            )
        info.update(collect_live_metrics(data, cfg, prefix="train/live"))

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

        if global_step % int(cfg.eval_interval) == 0:
            print("[NavRL]: start evaluating policy at training step:", global_step)
            env.enable_render(True)
            env.eval()
            policy.eval()
            eval_info = evaluate(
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
            print("\n[NavRL]: evaluation done.")

        info = filter_tensorboard_info(info)
        for key, value in info.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(key, value, global_step)
            elif hasattr(value, "item"):
                writer.add_scalar(key, value.item(), global_step)

        if cfg.env.use_rl and global_step % int(cfg.save_interval) == 0:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            ckpt_path = os.path.join(log_dir, f"checkpoint_{global_step}_{timestamp}.pt")
            torch.save(
                build_training_checkpoint(policy, cfg, global_step, env_frames, resume_ckpt, log_dir),
                ckpt_path,
            )
            print(f"[NavRL]: model saved at training step: {global_step}")

    if cfg.env.use_rl:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        ckpt_path = os.path.join(log_dir, f"checkpoint_final_{last_global_step}_{timestamp}.pt")
        torch.save(
            build_training_checkpoint(policy, cfg, last_global_step, last_env_frames, resume_ckpt, log_dir),
            ckpt_path,
        )

    writer.close()
    sim_app.close()


if __name__ == "__main__":
    main()
