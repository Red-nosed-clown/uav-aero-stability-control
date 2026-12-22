"""从历史比力提取墙面法向残差信号，训练单步预测奖励的 PPO 策略。"""
from collections import deque
from pathlib import Path

import numpy as np

HISTORY = 8
MAX_FORCE = .75
MODEL = Path(__file__).resolve().parents[3] / "logs/native_scmpc/actor.npz"


class History:
    """在单墙实验中仅用机体系横向比力、墙法向和质心墙距，禁止读取环境力。"""
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as weights:
            self.weights = [weights[f"arr_{i}"] for i in range(4)]
        self.samples = deque(maxlen=HISTORY)

    def observe(self, specific_force, normal_body, distance, mass, k, onset):
        # 推力沿机体 Z 轴，舍去 Z 轴后在机体 XY 平面投影，避免将推力当成气动扰动。
        n = normal_body[:2]
        if n @ n < .25 or not np.isfinite([*specific_force, *normal_body, distance]).all():
            self.samples.clear()
            return
        estimate = mass * (n @ specific_force[:2]) / (n @ n)
        nominal = mass * np.clip(k * (onset - distance), 0., 1.5)
        self.samples.append(np.clip((estimate-nominal) / MAX_FORCE, -2., 2.))

    def predict(self):
        if len(self.samples) < HISTORY:
            return 0.
        w1, b1, w2, b2 = self.weights
        h = np.tanh(w1 @ np.asarray(self.samples) + b1)
        return MAX_FORCE * float(np.tanh(w2 @ h + b2).item())


def sample(batch, rng):
    # 低阶法向响应模型生成短历史，随机化增益、范围、横风、滞后与测量噪声。
    uniform = lambda lo, hi: rng.uniform(lo, hi, (batch, 1))
    t = .01 * np.arange(-HISTORY, 1)
    gap = np.clip(uniform(.01, .145) + uniform(-.25, .25)*t, 0., .2)
    nominal = 10. * np.maximum(.1-gap, 0.)
    steady = uniform(5., 16.) * np.maximum(uniform(.075, .125) - gap, 0.)
    lag = np.exp(-.01/uniform(.005, .12))
    force = steady[:, :1] * uniform(.65, 1.35)
    wind = uniform(-.16, .16) + uniform(-.4, .4)*t
    for i in range(HISTORY+1):
        force = lag*force + (1-lag)*steady[:, i:i+1]
        steady[:, i:i+1] = force
    delta = steady + wind - nominal
    x = (delta[:, :-1] + rng.normal(0., .03, (batch, HISTORY))) / MAX_FORCE
    return np.clip(x, -2., 2.).astype("f"), delta[:, -1:].astype("f")


def train():
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    actor = nn.Sequential(nn.Linear(HISTORY, 24), nn.Tanh(), nn.Linear(24, 1))
    critic = nn.Sequential(nn.Linear(HISTORY, 24), nn.Tanh(), nn.Linear(24, 1))
    opt = torch.optim.Adam(actor.parameters(), lr=.002)
    value_opt = torch.optim.Adam(critic.parameters(), lr=.003)
    # 每个样本是一轮单步决策。奖励用下一拍法向速度增量预测误差的归一化平方。
    for epoch in range(240):
        x, target = map(torch.from_numpy, sample(2048, rng))
        std = .25 * (.05 / .25)**(epoch / 239)
        with torch.no_grad():
            old = torch.distributions.Normal(actor(x), std)
            action = old.sample()
            logp = old.log_prob(action)
            reward = -((MAX_FORCE*action.tanh()-target)/.2).square()
            advantage = reward-critic(x)
            advantage = (advantage-advantage.mean())/(advantage.std()+1e-6)
        for _ in range(4):
            ratio = (torch.distributions.Normal(actor(x), std).log_prob(action)-logp).exp()
            loss = -torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), .5)
            opt.step()
            value_loss = (critic(x)-reward).square().mean()
            value_opt.zero_grad()
            value_loss.backward()
            value_opt.step()
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MODEL, *(p.detach().numpy() for p in actor.parameters()))
    x, target = sample(8192, np.random.default_rng(882))
    with torch.no_grad():
        estimate = MAX_FORCE * actor(torch.from_numpy(x)).tanh().numpy()
    policy = History()
    for obs, expected in zip(x[:32], estimate):
        policy.samples.extend(obs)
        assert np.isclose(policy.predict(), expected.item(), atol=1e-6)
    for name, pred in [("零残差", 0.), ("历史均值", np.clip(x.mean(1, keepdims=True), -1, 1)*MAX_FORCE),
                       ("PPO", estimate)]:
        print(name, "独立模拟样本 RMSE (N)", float(np.mean((pred-target)**2)**.5))
    print(MODEL)


if __name__ == "__main__":
    train()
