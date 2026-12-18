import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictSequential, TensorDictModule
from einops.layers.torch import Rearrange
from torchrl.modules import ProbabilisticActor, TanhNormal
from torchrl.envs.transforms import CatTensors
from .ppo_components import ValueNorm, make_mlp, GAE, make_batch, Actor

def resolve_action_dim(action_spec):
    try:
        return action_spec["agents"]["action"].shape[-1]
    except Exception:
        pass
    try:
        return action_spec.get(("agents", "action")).shape[-1]
    except Exception:
        pass
    return action_spec.shape[-1]

class ZeroPolicy(TensorDictModuleBase):
    in_keys = [("agents", "observation", "state")]
    out_keys = [("agents", "action")]

    def __init__(self, action_spec, device):
        super().__init__()
        self.device = device
        self.action_dim = resolve_action_dim(action_spec)

    def forward(self, tensordict):
        reference = tensordict["agents", "observation", "state"]
        action = torch.zeros(
            *reference.shape[:-1],
            self.action_dim,
            device=reference.device,
            dtype=reference.dtype,
        )
        tensordict["agents", "action"] = action
        return tensordict

class PPO(TensorDictModuleBase):
    def __init__(self, cfg, observation_spec, action_spec, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        # reward_scale: 对环境奖励做缩放，过大容易造成优势波动，过小则学习信号偏弱。
        self.reward_scale = float(getattr(cfg, "reward_scale", 1.0))
        # actor_max_grad_norm / critic_max_grad_norm: PPO 梯度裁剪上限，用来抑制训练发散。
        self.actor_max_grad_norm = float(getattr(cfg.actor, "max_grad_norm", 5.0))
        self.critic_max_grad_norm = float(getattr(cfg.critic, "max_grad_norm", 5.0))

        # LiDAR 特征提取器：把管道深度观测编码成紧凑特征，供 actor/critic 共用。
        feature_extractor_network = nn.Sequential(
            nn.LazyConv2d(out_channels=4, kernel_size=[5, 3], padding=[2, 1]), nn.ELU(), 
            nn.LazyConv2d(out_channels=16, kernel_size=[5, 3], stride=[2, 1], padding=[2, 1]), nn.ELU(),
            nn.LazyConv2d(out_channels=16, kernel_size=[5, 3], stride=[2, 2], padding=[2, 1]), nn.ELU(),
            Rearrange("n c w h -> n (c w h)"),
            nn.LazyLinear(128), nn.LayerNorm(128),
        ).to(self.device)
        
        # 联合特征提取器：当前只拼接 LiDAR 编码和低维状态，不再保留未使用的动态障碍物分支。
        self.feature_extractor = TensorDictSequential(
            TensorDictModule(feature_extractor_network, [("agents", "observation", "lidar")], ["_cnn_feature"]),
            CatTensors(["_cnn_feature", ("agents", "observation", "state")], "_feature", del_keys=False),
            TensorDictModule(make_mlp([256, 256]), ["_feature"], ["_feature"]),
        ).to(self.device)

        # Actor network
        self.action_dim = resolve_action_dim(action_spec)
        # action_limit: PPO 输出 cost_params 的幅值上限；过小学不会调参，过大容易一开始就打满。
        self.actor = ProbabilisticActor(
            module=TensorDictModule(Actor(self.action_dim), in_keys=["_feature"], out_keys=["loc", "scale"]),
            in_keys=["loc", "scale"],
            out_keys=[("agents", "action_local")],
            distribution_class=TanhNormal,
            distribution_kwargs={
                "min": -self.cfg.actor.action_limit,
                "max": self.cfg.actor.action_limit,
            },
            return_log_prob=True,
        ).to(self.device)

        # Critic network
        self.critic = TensorDictModule(
            nn.Sequential(
                make_mlp([256, 256]),
                nn.LazyLinear(1),
            ),
            ["_feature"],
            ["state_value"],
        ).to(self.device)
        self.value_norm = ValueNorm(1).to(self.device)

        # clip_ratio: PPO 更新时允许的策略步长，越小越稳，越大更新越激进。
        # entropy_loss_coefficient: 熵正则强度，控制探索程度。
        # training_epoch_num / num_minibatches 在 update() 里控制每批数据重复训练次数与小批量粒度。
        self.gae = GAE(0.99, 0.95)
        self.critic_loss_fn = nn.HuberLoss(delta=10)

        # Dummy Input for nn lazymodule
        dummy_input = observation_spec.zero()

        # Run through modules first to initialize lazy layers
        self(dummy_input)

        # Initialize network after lazy layers are initialized
        def init_actor_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.)
        def init_critic_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.)
        self.actor.apply(init_actor_)
        self.critic.apply(init_critic_)

        # Optimizer
        self.feature_extractor_optim = torch.optim.Adam(self.feature_extractor.parameters(), lr=cfg.feature_extractor.learning_rate)
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor.learning_rate)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic.learning_rate)

    def forward(self, tensordict):
        self.feature_extractor(tensordict)
        self.actor(tensordict)
        self.critic(tensordict)

        tensordict["agents", "action"] = tensordict["agents", "action_local"]
        return tensordict

    def update(self, tensordict):
        next_tensordict = tensordict["next"]
        with torch.no_grad():
            next_tensordict = torch.vmap(self.feature_extractor)(next_tensordict) 
            next_values = self.critic(next_tensordict)["state_value"]
        rewards = tensordict["next", "agents", "reward"]
        terminated = tensordict["next", "terminated"]
        truncated = tensordict["next", "truncated"]
        dones = terminated | truncated

        values = tensordict["state_value"] 
        values = self.value_norm.denormalize(values) 
        next_values = self.value_norm.denormalize(next_values)

        scaled_rewards = rewards * self.reward_scale
        adv, ret = self.gae(scaled_rewards, terminated, values, next_values, done=dones)
        raw_adv = adv.clone()
        raw_ret = ret.clone()
        adv_mean = adv.mean()
        adv_std = adv.std(unbiased=False)
        adv = (adv - adv_mean) / adv_std.clip(1e-7)
        self.value_norm.update(ret) 
        ret = self.value_norm.normalize(ret)  
        tensordict.set("adv", adv)
        tensordict.set("ret", ret)

        infos = []
        for epoch in range(self.cfg.training_epoch_num):
            batch = make_batch(tensordict, self.cfg.num_minibatches)
            for minibatch in batch:
                infos.append(self._update(minibatch))
        infos = torch.stack(infos).to_tensordict()
        infos = infos.apply(torch.mean, batch_size=[])
        infos.set("reward_mean", rewards.mean())
        infos.set("reward_std", rewards.std(unbiased=False))
        infos.set("adv_mean", raw_adv.mean())
        infos.set("adv_std", raw_adv.std(unbiased=False))
        return {k: v.item() for k, v in infos.items()}   

    def _update(self, tensordict): 
        self.feature_extractor(tensordict)

        action_dist = self.actor.get_dist(tensordict)
        log_probs = action_dist.log_prob(tensordict[("agents", "action_local")])

        try:
            action_entropy = action_dist.entropy()
        except NotImplementedError:
            # TanhNormal in this TorchRL version may not implement entropy().
            # Use the negative log-prob of sampled actions as a Monte Carlo estimate.
            action_entropy = -log_probs
        mean_entropy = torch.mean(action_entropy)
        entropy_loss = -self.cfg.entropy_loss_coefficient * mean_entropy

        advantage = tensordict["adv"]
        ratio = torch.exp(log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        surr1 = advantage * ratio
        surr2 = advantage * ratio.clamp(1.-self.cfg.actor.clip_ratio, 1.+self.cfg.actor.clip_ratio)
        actor_loss = -torch.mean(torch.min(surr1, surr2))

        b_value = tensordict["state_value"]
        ret = tensordict["ret"] 
        value = self.critic(tensordict)["state_value"] 
        value_clipped = b_value + (value - b_value).clamp(-self.cfg.critic.clip_ratio, self.cfg.critic.clip_ratio) 
        critic_loss_clipped = self.critic_loss_fn(ret, value_clipped)
        critic_loss_original = self.critic_loss_fn(ret, value)
        critic_loss = torch.max(critic_loss_clipped, critic_loss_original)

        loss = entropy_loss + actor_loss + critic_loss

        self.feature_extractor_optim.zero_grad()
        self.actor_optim.zero_grad()
        self.critic_optim.zero_grad()
        loss.backward()

        nn.utils.clip_grad.clip_grad_norm_(self.feature_extractor.parameters(), max_norm=self.actor_max_grad_norm)
        actor_grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.actor.parameters(),
            max_norm=self.actor_max_grad_norm,
        ) 
        critic_grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.critic.parameters(),
            max_norm=self.critic_max_grad_norm,
        )
        self.feature_extractor_optim.step()
        self.actor_optim.step()
        self.critic_optim.step()
        value_denorm = self.value_norm.denormalize(value.detach())
        ret_denorm = self.value_norm.denormalize(ret.detach())
        ret_var = ret_denorm.var(unbiased=False).clamp_min(1e-6)
        explained_var = 1 - F.mse_loss(value_denorm, ret_denorm) / ret_var
        return TensorDict({
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "entropy": mean_entropy,
            "entropy_loss": entropy_loss,
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "explained_var": explained_var
        }, [])
