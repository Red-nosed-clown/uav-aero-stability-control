"""单墙 SC-MPC 的 CPU 平面闭环实验。仅用于仿真，不连接飞控。

保留原动力学因子的 y、z、滚转自由度与权重。用稀疏最小二乘
代替 GTSAM，直接使用仿真状态和理想角速度执行器。依赖 NumPy、SciPy、PyYAML。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve


def default_config():
    # 兼容完整工作区与独立仓库的目录层级。
    for root in Path(__file__).resolve().parents:
        cfg = root / "SC-MPC/config/ctrl_param_fpv_MPC_vicon.yaml"
        if cfg.is_file():
            return cfg
    raise FileNotFoundError("未找到 SC-MPC 配置，请用 --config 指定路径")


class PlanarMPC:
    """每个节点按 y、z、滚转角、vy、vz、总推力、滚转角速度排列。"""

    def __init__(self, cfg, horizon=None):
        f = cfg["Factor_graph"]
        self.n = int(f["OPT_LENS_TRAJ"] if horizon is None else horizon)
        self.dt = 1.0 / cfg["ctrl_freq_max"]
        self.mass, self.g = cfg["mass"], cfg["gra"]
        self.k, self.wall, self.on = (-cfg["rotor_drag"][key] for key in "xyz")
        if self.n < 1:
            raise ValueError("预测步数必须为正")
        if self.k <= 0 or self.on <= 0:
            raise ValueError("需要启用正向吸力的单墙配置")
        self.sigma_ref = np.tile([f["CONTROL_P_COV_Y"], f["CONTROL_P_COV_Z"],
                                  f["CONTROL_R1_COV"], f["CONTROL_V_COV"], f["CONTROL_V_COV"]],
                                 (self.n, 1))
        self.sigma_ref[-1, :2] = [f["CONTROL_PF_COV_Y"], f["CONTROL_PF_COV_Z"]]
        self.sigma_init = [f["PRI_VICON_POS_COV"]] * 2 + [f["ROT_MEAS_COV"]] + [f["PRI_VICON_VEL_COV"]] * 2
        self.sigma_dyn = [f["DYNAMIC_P_COV"]] * 2 + [f["DYNAMIC_R_COV"]] + [f["DYNAMIC_V_COV"]] * 2
        self.sigma_du = [f["INPUT_JERK_T"], f["INPUT_JERK_M"]]
        self.low = np.array([f["CLF_LOW"] + f["CLF_THR"], f["G_CLF_LOW"] + f["G_CLF_THR"]])
        self.high = np.array([f["CLF_HIGH"] - f["CLF_THR"], f["G_CLF_HIGH"] - f["G_CLF_THR"]])
        self.alpha = f["CLF_ALPHA"]
        self.sigma = np.concatenate([self.sigma_init, self.sigma_ref.ravel(),
                                     np.tile(self.sigma_dyn, self.n), np.tile(self.sigma_du, self.n - 1),
                                     np.ones(2)])
        self.size = 7 * self.n + 5

    def suction(self, y):
        # 对应 factors.cpp 的速度更新项，数值按加速度使用。
        return np.clip(self.k * (y - self.wall + self.on), 0.0, 1.5)

    def linearize(self, q, initial, ref, compensate):
        n, h, m = self.n, self.dt, self.mass
        nodes = q[:-5].reshape(n, 7)
        x = np.vstack((nodes[:, :5], q[-5:]))
        u = nodes[:, 5:]
        s, c = np.sin(x[:-1, 2]), np.cos(x[:-1, 2])
        thrust = u[:, 0]
        wall_acc = self.suction(x[:-1, 0]) if compensate else np.zeros(n)
        # 与原因子相同，位置残差中只计推力和重力，速度残差中计入吸力。
        force = np.column_stack((-thrust * s, thrust * c - m * self.g))
        dyn = m * np.diff(x, axis=0)
        dyn[:, :2] -= m * h * x[:-1, 3:5] + 0.5 * h**2 * force
        dyn[:, 2] = np.diff(x[:, 2]) - h * u[:, 1]
        dyn[:, 3:5] -= h * force
        dyn[:, 3] -= m * h * wall_acc
        # 原单点 MPC 仅给第一个控制量添加软限幅因子。
        limit = u[0] - np.clip(u[0], self.low, self.high)
        err = np.concatenate([x[0] - initial, (x[1:] - ref).ravel(), dyn.ravel(),
                              np.diff(u, axis=0).ravel(), self.alpha * limit]) / self.sigma

        # 稀疏雅可比按初始状态、跟踪、动力学、控制增量、软限幅依次组装。
        state_cols = (7 * np.arange(n + 1)[:, None] + np.arange(5)).ravel()
        dr = len(state_cols) + np.arange(5 * n)
        dc = state_cols[:-5]
        scale = np.tile([m, m, 1.0, m, m], n)
        jr = dr[-1] + 1 + np.arange(2 * (n - 1))
        jc = (7 * np.arange(n - 1)[:, None] + [5, 6]).ravel()
        rows = [np.arange(len(state_cols)), dr, dr, jr, jr, np.arange(len(err)-2, len(err))]
        cols = [state_cols, dc, dc + 7, jc, jc + 7, np.array([5, 6])]
        vals = [np.ones(len(state_cols)), -scale, scale, -np.ones(len(jr)), np.ones(len(jr)),
                self.alpha * (limit != 0)]
        # 在线性区对预测位置求导，饱和区取零。
        slope = self.k * ((wall_acc > 0) & (wall_acc < 1.5))
        for row, col, value in (
            (0, 3, -m*h), (1, 4, -m*h), (2, 6, -h), (3, 0, -m*h*slope),
            (0, 2, 0.5*h*h*thrust*c), (0, 5, 0.5*h*h*s),
            (1, 2, 0.5*h*h*thrust*s), (1, 5, -0.5*h*h*c),
            (3, 2, h*thrust*c), (3, 5, h*s), (4, 2, h*thrust*s), (4, 5, -h*c),
        ):
            rows.append(dr[row::5])
            cols.append(dc[::5] + col)
            vals.append(np.broadcast_to(value, (n,)))
        r = np.concatenate(rows)
        jac = coo_matrix((np.concatenate(vals) / self.sigma[r], (r, np.concatenate(cols))),
                         shape=(len(err), self.size)).tocsr()
        return err, jac

    def solve(self, initial, ref, compensate):
        # 参考轨迹初始化，最多进行十次阻尼高斯牛顿迭代。
        nodes = np.column_stack((np.vstack((initial, ref[:-1])), np.full(self.n, 10.), np.zeros(self.n)))
        q = np.concatenate((nodes.ravel(), ref[-1]))
        err, jac = self.linearize(q, initial, ref, compensate)
        damping = 1e-5
        accepted = False
        for _ in range(10):
            step = spsolve(jac.T @ jac + damping * eye(self.size), -jac.T @ err)
            if not np.isfinite(step).all():
                raise ArithmeticError("求解器返回非有限值")
            trial = q + step
            new_err, new_jac = self.linearize(trial, initial, ref, compensate)
            old_cost, cost = err @ err, new_err @ new_err
            if cost > old_cost:
                damping *= 10
                continue
            q, err, jac = trial, new_err, new_jac
            accepted = True
            damping = max(1e-9, damping / 10)
            if old_cost - cost <= 1e-6 * max(old_cost, 1.0):
                break
        if not accepted:
            raise ArithmeticError("本周期未找到可接受的优化步")
        return q[5:7]

    def plant_step(self, state, u, environment_gain):
        # 独立推进仿真机体，位置和速度均由实际合加速度积分。
        y, z, roll, vy, vz = state
        thrust, rate = u
        h = self.dt
        ay = environment_gain * self.suction(y) - thrust * np.sin(roll) / self.mass
        az = thrust * np.cos(roll) / self.mass - self.g
        return np.array([y + h*vy + 0.5*h*h*ay, z + h*vz + 0.5*h*h*az,
                         roll + h*rate, vy + h*ay, vz + h*az])


def reference(t, wall, near):
    # 0.5 秒静止，2 秒靠墙，1 秒保持，2 秒离墙，0.5 秒静止。
    def ramp(start):
        a = np.clip((t - start) / 2, 0., 1.)
        return a**3 * (10 - 15*a + 6*a*a), 15*a*a*(1-a)**2

    inward, vi = ramp(0.5)
    outward, vo = ramp(3.5)
    y = wall - 0.50 + (0.50 - near) * (inward - outward)
    return np.column_stack((y, np.ones_like(t), np.zeros_like(t),
                            (0.50 - near) * (vi - vo), np.zeros_like(t)))


def run(mpc, name, gain, compensate, near, writer, margin):
    steps = round(6 / mpc.dt)
    refs = reference(np.arange(steps + mpc.n + 1) * mpc.dt, mpc.wall, near)
    state = refs[0].copy()
    errors, distances = [], []
    for i in range(steps):
        u = mpc.solve(state, refs[i+1:i+1+mpc.n], compensate)
        actual = gain * mpc.suction(state[0])
        predicted = mpc.suction(state[0]) if compensate else 0.0
        state = mpc.plant_step(state, u, gain)
        errors.append(state[0] - refs[i+1, 0])
        distances.append(mpc.wall - state[0])
        # 每行记录步末状态和刚刚施加的步初命令，方便从 CSV 重算误差。
        if writer is not None:
            writer.writerow([name, (i+1)*mpc.dt, refs[i+1, 0], *state, distances[-1], actual, predicted, *u])
        if distances[-1] <= margin:
            print(f"{name}: 质心墙距触及 {margin:.3f} m 阈值，提前终止于 {(i+1)*mpc.dt:.2f} s，无法比较全程误差")
            return
    rmse = np.sqrt(np.mean(np.square(errors)))
    print(f"{name}: y 轴 RMSE {rmse*1000:.2f} mm，最大误差 {np.max(np.abs(errors))*1000:.2f} mm，"
          f"最小质心墙距 {min(distances):.4f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="SC-MPC 的 MPC 模式 YAML")
    parser.add_argument("--near", type=float, default=0.24, help="最近参考质心墙距，单位 m")
    parser.add_argument("--gain", type=float, default=1., help="仅改变环境吸力倍率，预测模型保持固定")
    parser.add_argument("--horizon", type=int, help="覆盖预测步数，默认读取原配置")
    parser.add_argument("--margin", type=float, default=0.17, help="质心墙距终止阈值，单位 m，仅用于仿真评估")
    parser.add_argument("--csv", type=Path, help="可选的逐步数据输出路径")
    args = parser.parse_args()
    if not 0 <= args.margin < args.near <= 0.50 or not np.isfinite(args.gain) or args.gain < 0:
        parser.error("要求 0 <= margin < near <= 0.50 且 gain 为非负有限值")
    mpc = PlanarMPC(yaml.safe_load((args.config or default_config()).read_text(encoding="utf-8")), args.horizon)
    print(f"dt={mpc.dt} s，N={mpc.n}，墙面 y={mpc.wall} m，吸力起始距离={mpc.on} m，环境倍率={args.gain}")
    out = args.csv.open("w", newline="", encoding="utf-8") if args.csv else None
    try:
        writer = csv.writer(out) if out else None
        if writer is not None:
            writer.writerow(["case", "time_s", "ref_y_m", "y_m", "z_m", "roll_rad", "vy_m_s", "vz_m_s",
                             "distance_m", "start_plant_ay_wall", "start_model_ay_wall", "thrust_N", "roll_rate_rad_s"])
        run(mpc, "无吸力 MPC", 0., False, args.near, writer, args.margin)
        run(mpc, "有吸力 MPC", args.gain, False, args.near, writer, args.margin)
        run(mpc, "有吸力 SC-MPC", args.gain, True, args.near, writer, args.margin)
    finally:
        if out is not None:
            out.close()


if __name__ == "__main__":
    main()
