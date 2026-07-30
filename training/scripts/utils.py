import torch
import torch.nn as nn
import wandb
from typing import Iterable, Union
from tensordict.tensordict import TensorDict
from omni_drones.utils.torchrl import RenderCallback
from torchrl.envs.utils import ExplorationType, set_exploration_type
from omni_drones.utils.torch import quaternion_to_euler


TENSORBOARD_LIVE_METRICS = {
    "tracking_error",
    "tracking_error_y",
    "y_deviation",
    "roll",
    "pitch",
    "tilt_angle",
    "dist_left",
    "dist_right",
    "disturbance_y_acc",
    "measured_lat_acc",
    "aerodynamic_torque_x",
    "aerodynamic_torque_norm",
    "aero_xi_left",
    "aero_xi_right",
    "aero_phi_left",
    "aero_phi_right",
    "aero_phi_active_rate",
    "aero_crosswind_velocity",
    "aero_chi",
    "aero_force_mean_y",
    "aero_force_noise_y",
    "aero_moment_mean_x",
    "aero_moment_noise_x",
    "aero_sigma_force_y",
    "aero_sigma_moment_x",
    "reward_total",
    "reward_progress",
    "reward_goal_progress",
    "reward_vel",
    "penalty_tracking",
    "penalty_attitude",
    "penalty_cost_smooth",
    "penalty_near_wall",
    "penalty_risk",
    "penalty_collision",
    "effort_nominal",
    "effort_rl",
    "effort_final",
    "control_effort",
    "collision_wall",
    "success",
    "is_success_reach",
    "is_success_track_ok",
    "is_success_safe_ok",
    "is_success_no_collision",
    "e_center",
    "d_margin",
    "risk_score",
    "safe_bias_y",
    "adaptive_speed_scale",
    "cost_delta_q_y",
    "cost_delta_q_v",
    "cost_delta_r_u",
    "cost_w_left",
    "cost_w_right",
    "cost_w_emergency",
    "cost_w_speed",
}

TENSORBOARD_EPISODE_METRICS = {
    "episode_len",
    "success",
    "is_success_reach",
    "is_success_track_ok",
    "is_success_safe_ok",
    "is_success_no_collision",
    "collision_wall",
    "goal_error",
    "tracking_error",
    "tracking_error_y",
    "avg_tracking_error",
    "reward_goal_progress",
    "return",
    "avg_reward",
    "avg_y_deviation",
    "max_y_deviation",
    "episode_min_wall_distance",
    "goal_time",
    "disturbance_y_acc",
    "measured_lat_acc",
    "avg_control_effort",
}

TENSORBOARD_RL_TRAIN_METRICS = {
    "actor_loss",
    "critic_loss",
    "entropy",
    "entropy_loss",
    "actor_grad_norm",
    "critic_grad_norm",
    "explained_var",
    "reward_mean",
    "reward_std",
    "adv_mean",
    "adv_std",
}

RL_ONLY_LIVE_METRICS = {
    "penalty_cost_smooth",
    "effort_rl",
    "safe_bias_y",
    "adaptive_speed_scale",
    "cost_delta_q_y",
    "cost_delta_q_v",
    "cost_delta_r_u",
    "cost_w_left",
    "cost_w_right",
    "cost_w_emergency",
    "cost_w_speed",
}

class ValueNorm(nn.Module):
    def __init__(
        self,
        input_shape: Union[int, Iterable],
        beta=0.995,
        epsilon=1e-5,
    ) -> None:
        super().__init__()

        self.input_shape = (
            torch.Size(input_shape)
            if isinstance(input_shape, Iterable)
            else torch.Size((input_shape,))
        )
        self.epsilon = epsilon
        self.beta = beta

        self.running_mean: torch.Tensor
        self.running_mean_sq: torch.Tensor
        self.debiasing_term: torch.Tensor
        self.register_buffer("running_mean", torch.zeros(input_shape))
        self.register_buffer("running_mean_sq", torch.zeros(input_shape))
        self.register_buffer("debiasing_term", torch.tensor(0.0))

        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(
            min=self.epsilon
        )
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, input_vector: torch.Tensor):
        assert input_vector.shape[-len(self.input_shape) :] == self.input_shape
        dim = tuple(range(input_vector.dim() - len(self.input_shape)))
        batch_mean = input_vector.mean(dim=dim)
        batch_sq_mean = (input_vector**2).mean(dim=dim)

        weight = self.beta

        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector: torch.Tensor):
        assert input_vector.shape[-len(self.input_shape) :] == self.input_shape
        mean, var = self.running_mean_var()
        out = (input_vector - mean) / torch.sqrt(var)
        return out

    def denormalize(self, input_vector: torch.Tensor):
        assert input_vector.shape[-len(self.input_shape) :] == self.input_shape
        mean, var = self.running_mean_var()
        out = input_vector * torch.sqrt(var) + mean
        return out

def make_mlp(num_units):
    layers = []
    for n in num_units:
        layers.append(nn.LazyLinear(n))
        layers.append(nn.LeakyReLU())
        layers.append(nn.LayerNorm(n))
    return nn.Sequential(*layers)

class IndependentNormal(torch.distributions.Independent):
    arg_constraints = {"loc": torch.distributions.constraints.real, "scale": torch.distributions.constraints.positive} 
    def __init__(self, loc, scale, validate_args=None):
        scale = torch.clamp_min(scale, 1e-6)
        base_dist = torch.distributions.Normal(loc, scale)
        super().__init__(base_dist, 1, validate_args=validate_args)

class IndependentBeta(torch.distributions.Independent):
    arg_constraints = {"alpha": torch.distributions.constraints.positive, "beta": torch.distributions.constraints.positive}

    def __init__(self, alpha, beta, validate_args=None):
        beta_dist = torch.distributions.Beta(alpha, beta)
        super().__init__(beta_dist, 1, validate_args=validate_args)

class Actor(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.actor_mean = nn.LazyLinear(action_dim)
        self.actor_std = nn.Parameter(torch.zeros(action_dim)) 
    
    def forward(self, features: torch.Tensor):
        loc = self.actor_mean(features)
        scale = torch.exp(self.actor_std).expand_as(loc)
        return loc, scale

class BetaActor(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.alpha_layer = nn.LazyLinear(action_dim)
        self.beta_layer = nn.LazyLinear(action_dim)
        self.alpha_softplus = nn.Softplus()
        self.beta_softplus = nn.Softplus()
    
    def forward(self, features: torch.Tensor):
        alpha = 1. + self.alpha_softplus(self.alpha_layer(features)) + 1e-6
        beta = 1. + self.beta_softplus(self.beta_layer(features)) + 1e-6
        # print("alpha: ", alpha)
        # print("beta: ", beta)
        return alpha, beta

class GAE(nn.Module):
    def __init__(self, gamma, lmbda):
        super().__init__()
        self.register_buffer("gamma", torch.tensor(gamma))
        self.register_buffer("lmbda", torch.tensor(lmbda))
        self.gamma: torch.Tensor
        self.lmbda: torch.Tensor
    
    def forward(
        self, 
        reward: torch.Tensor, 
        terminated: torch.Tensor, 
        value: torch.Tensor, 
        next_value: torch.Tensor,
        done: torch.Tensor=None,
    ):
        if done is None:
            done = terminated
        num_steps = done.shape[1]
        advantages = torch.zeros_like(reward)
        bootstrap_mask = 1 - terminated.float()
        continue_mask = 1 - done.float()
        gae = 0
        for step in reversed(range(num_steps)):
            delta = (
                reward[:, step] 
                + self.gamma * next_value[:, step] * bootstrap_mask[:, step] 
                - value[:, step]
            )
            advantages[:, step] = gae = delta + (self.gamma * self.lmbda * continue_mask[:, step] * gae) 
        returns = advantages + value
        return advantages, returns

def make_batch(tensordict: TensorDict, num_minibatches: int):
    tensordict = tensordict.reshape(-1) 
    perm = torch.randperm(
        (tensordict.shape[0] // num_minibatches) * num_minibatches,
        device=tensordict.device,
    ).reshape(num_minibatches, -1)
    for indices in perm:
        yield tensordict[indices]


def _select_metrics_td(td):
    if "next" in td.keys():
        td = td["next"]
    return td


def select_episode_stat_keys(keys):
    selected = []
    for key in keys:
        if not (isinstance(key, tuple) and len(key) >= 2 and key[0] == "stats"):
            continue
        if key[1] in TENSORBOARD_EPISODE_METRICS:
            selected.append(key)
    return selected


def filter_tensorboard_info(info: dict):
    filtered = {}
    for key, value in info.items():
        if key.startswith("live/"):
            continue
        if key.startswith(("train/live/", "eval/live/")):
            tag = key.split("/", 2)[-1]
            if not tag.startswith("mean_"):
                continue
            metric_name = tag[len("mean_"):]
            if metric_name in TENSORBOARD_LIVE_METRICS:
                filtered[key] = value
            continue
        if key.startswith(("train/stats.", "eval/stats.")):
            metric_name = key.split("stats.", 1)[-1]
            if metric_name in TENSORBOARD_EPISODE_METRICS:
                filtered[key] = value
            continue
        if key.startswith("train/rl/"):
            metric_name = key.split("train/rl/", 1)[-1]
            if metric_name in TENSORBOARD_RL_TRAIN_METRICS:
                filtered[key] = value
            continue
        filtered[key] = value
    return filtered


@torch.no_grad()
def collect_live_metrics(tensordict: TensorDict, cfg, prefix: str = "live"):
    td = _select_metrics_td(tensordict)
    metrics = {}

    try:
        drone_state = td["info", "drone_state"]
    except KeyError:
        return metrics

    if drone_state.ndim >= 2 and drone_state.shape[-2] == 1:
        drone_state = drone_state.squeeze(-2)
    drone_state = drone_state.reshape(-1, drone_state.shape[-1])

    pos = drone_state[..., 0:3]
    quat = drone_state[..., 3:7]
    vel = drone_state[..., 7:10]
    ang_vel = drone_state[..., 10:13]
    rpy = quaternion_to_euler(quat)

    scalar_sources = {
        "pos_x": pos[:, 0],
        "pos_y": pos[:, 1],
        "pos_z": pos[:, 2],
        "vel_x": vel[:, 0],
        "vel_y": vel[:, 1],
        "vel_z": vel[:, 2],
        "speed": vel.norm(dim=-1),
        "roll": rpy[:, 0],
        "pitch": rpy[:, 1],
        "yaw": rpy[:, 2],
        "ang_vel_x": ang_vel[:, 0],
        "ang_vel_y": ang_vel[:, 1],
        "ang_vel_z": ang_vel[:, 2],
    }

    try:
        stats_td = td["stats"]
        stats_keys = [
            "tracking_error",
            "tracking_error_x",
            "tracking_error_y",
            "tracking_error_z",
            "y_deviation",
            "tilt_angle",
            "dist_left",
            "dist_right",
            "min_lidar_distance",
            "aerodynamic_force_x",
            "aerodynamic_force_y",
            "aerodynamic_force_z",
            "aerodynamic_force_norm",
            "disturbance_y_acc",
            "disturbance_norm_acc",
            "aerodynamic_torque_x",
            "aerodynamic_torque_norm",
            "aero_xi_left",
            "aero_xi_right",
            "aero_phi_left",
            "aero_phi_right",
            "aero_phi_active_rate",
            "aero_crosswind_velocity",
            "aero_chi",
            "aero_force_mean_y",
            "aero_force_noise_y",
            "aero_moment_mean_x",
            "aero_moment_noise_x",
            "aero_sigma_force_y",
            "aero_sigma_moment_x",
            "controller_max_lat_acc",
            "controller_max_lat_force",
            "disturbance_to_control_ratio",
            "control_margin_lat_acc",
            "reward_total",
            "reward_progress",
            "reward_goal_progress",
            "reward_vel",
            "penalty_tracking",
            "penalty_attitude",
            "penalty_cost_smooth",
            "penalty_near_wall",
            "penalty_risk",
            "penalty_collision",
            "effort_nominal",
            "effort_rl",
            "effort_final",
            "control_effort",
            "collision",
            "collision_wall",
            "collision_lidar",
            "success",
            "is_success_reach",
            "is_success_track_ok",
            "is_success_safe_ok",
            "is_success_no_collision",
            "e_center",
            "d_margin",
            "risk_score",
            "safe_bias_y",
            "adaptive_speed_scale",
            "cost_delta_q_y",
            "cost_delta_q_v",
            "cost_delta_r_u",
            "cost_w_left",
            "cost_w_right",
            "cost_w_emergency",
            "cost_w_speed",
        ]
        for key in stats_keys:
            if key in stats_td.keys():
                value = stats_td[key]
                if value.ndim >= 1 and value.shape[-1] == 1:
                    value = value.squeeze(-1)
                scalar_sources[key] = value.float().reshape(-1)
    except KeyError:
        pass

    for key, value in scalar_sources.items():
        if key not in TENSORBOARD_LIVE_METRICS:
            continue
        if (not bool(getattr(cfg.env, "use_rl", False))) and key in RL_ONLY_LIVE_METRICS:
            continue
        value = value.float()
        metrics[f"{prefix}/mean_{key}"] = value.mean().item()

    return metrics

@torch.no_grad()
def evaluate(
    env,
    policy,
    cfg,
    seed: int=0, 
    exploration_type: ExplorationType=ExplorationType.MEAN
):

    env.enable_render(True)
    env.eval()
    env.set_seed(seed)

    enable_recording = bool(getattr(cfg.viewer, "enable_recording", False))
    can_record = bool(getattr(env, "enable_viewport", False))
    render_callback = RenderCallback(interval=2) if (enable_recording and can_record) else None

    td = env.reset()
    done_once = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    first_episode_stats = {}
    last_transition = td

    with set_exploration_type(exploration_type):
        for _ in range(env.max_episode_length):
            policy(td)
            transition = env.step(td)
            last_transition = transition
            next_td = transition["next"]

            if render_callback is not None:
                render_callback(env)

            done = next_td["done"].squeeze(-1)
            newly_done = done & (~done_once)
            if newly_done.any():
                stats_td = next_td["stats"]
                for key in TENSORBOARD_EPISODE_METRICS:
                    if key not in stats_td.keys():
                        continue
                    value = stats_td[key]
                    if value.ndim > 1:
                        value = value.squeeze(-1)
                    if key not in first_episode_stats:
                        first_episode_stats[key] = torch.full(
                            (env.num_envs,),
                            float("nan"),
                            device=value.device,
                            dtype=torch.float32,
                        )
                    first_episode_stats[key][newly_done] = value.float()[newly_done]
                done_once |= newly_done

            if done_once.all():
                break

            td = next_td

    env.enable_render(not cfg.headless)
    env.reset()

    info = {
        "eval/stats." + k: torch.nanmean(v.float()).item()
        for k, v in first_episode_stats.items()
    }
    if "return" in first_episode_stats:
        info["eval/episode_return_mean"] = torch.nanmean(first_episode_stats["return"].float()).item()
    if "success" in first_episode_stats:
        success = first_episode_stats["success"].float()
        info["eval/success_rate"] = torch.nanmean(success).item()
        info["eval/leg_success_rate"] = info["eval/success_rate"]
    if "goal_error" in first_episode_stats:
        info["eval/final_pos_error"] = torch.nanmean(first_episode_stats["goal_error"].float()).item()
        info["eval/leg_final_pos_error"] = info["eval/final_pos_error"]
    elif "tracking_error" in first_episode_stats:
        info["eval/final_pos_error"] = torch.nanmean(first_episode_stats["tracking_error"].float()).item()
        info["eval/leg_final_pos_error"] = info["eval/final_pos_error"]
    if "avg_y_deviation" in first_episode_stats:
        info["eval/mean_abs_y_error"] = torch.nanmean(first_episode_stats["avg_y_deviation"].float()).item()
        info["eval/leg_mean_abs_y_error"] = info["eval/mean_abs_y_error"]
    if "max_y_deviation" in first_episode_stats:
        info["eval/max_abs_y_error"] = torch.nanmean(first_episode_stats["max_y_deviation"].float()).item()
        info["eval/leg_max_abs_y_error"] = info["eval/max_abs_y_error"]
    if "collision_wall" in first_episode_stats:
        info["eval/collision_rate"] = torch.nanmean(first_episode_stats["collision_wall"].float()).item()
        info["eval/leg_collision_rate"] = info["eval/collision_rate"]
    if "goal_time" in first_episode_stats and "success" in first_episode_stats:
        success_mask = first_episode_stats["success"].float() > 0.5
        if success_mask.any():
            info["eval/time_to_goal_mean"] = torch.nanmean(first_episode_stats["goal_time"][success_mask].float()).item()
        else:
            info["eval/time_to_goal_mean"] = float("nan")
        info["eval/leg_time_to_goal_mean"] = info["eval/time_to_goal_mean"]
    info.update(collect_live_metrics(last_transition, cfg, prefix="eval/live"))
    info = filter_tensorboard_info(info)

    # log video
    if render_callback is not None and len(render_callback.frames) > 0:
        info["recording"] = wandb.Video(
            render_callback.get_video_array(axes="t c h w"), 
            fps=0.5 / (cfg.sim.dt * cfg.sim.substeps), 
            format="mp4"
        )
    env.train()
    # env.reset()

    return info


def vec_to_new_frame(vec, goal_direction):
    if (len(vec.size()) == 1):
        vec = vec.unsqueeze(0)
    # print("vec: ", vec.shape)

    # goal direction x
    goal_direction_x = goal_direction / goal_direction.norm(dim=-1, keepdim=True)
    z_direction = torch.tensor([0, 0, 1.], device=vec.device)
    
    # goal direction y
    goal_direction_y = torch.cross(z_direction.expand_as(goal_direction_x), goal_direction_x, dim=-1)
    goal_direction_y /= goal_direction_y.norm(dim=-1, keepdim=True)
    
    # goal direction z
    goal_direction_z = torch.cross(goal_direction_x, goal_direction_y, dim=-1)
    goal_direction_z /= goal_direction_z.norm(dim=-1, keepdim=True)

    n = vec.size(0)
    if len(vec.size()) == 3:
        vec_x_new = torch.bmm(vec.view(n, vec.shape[1], 3), goal_direction_x.view(n, 3, 1)) 
        vec_y_new = torch.bmm(vec.view(n, vec.shape[1], 3), goal_direction_y.view(n, 3, 1))
        vec_z_new = torch.bmm(vec.view(n, vec.shape[1], 3), goal_direction_z.view(n, 3, 1))
    else:
        vec_x_new = torch.bmm(vec.view(n, 1, 3), goal_direction_x.view(n, 3, 1))
        vec_y_new = torch.bmm(vec.view(n, 1, 3), goal_direction_y.view(n, 3, 1))
        vec_z_new = torch.bmm(vec.view(n, 1, 3), goal_direction_z.view(n, 3, 1))

    vec_new = torch.cat((vec_x_new, vec_y_new, vec_z_new), dim=-1)

    return vec_new
