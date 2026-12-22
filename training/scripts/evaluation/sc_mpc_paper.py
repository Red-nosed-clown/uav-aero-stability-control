"""按 wall-inspect 的图 6 和图 10(c) 重建参考轨迹，执行三维 CPU 闭环对照。

图 6 的周期和初相未给出。图 10(c) 是实测曲线，只用读图关键点构造巡检示例。
控制器采用参考轨迹附近的线性时变 MPC，仿真机体用三维推力和角速度推进。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

DT = 0.01
MASS = 1.0
GRAVITY = np.array([0., 0., -9.81])
# 第一列为秒，第二列为米，按图 10(c) 蓝线估读。保留原图的停留和不等长往返。
HEIGHTS = np.array([
    [0, .88], [6, .88], [14, 1.96], [16, 1.95], [29, .38], [31, .38],
    [41, 1.86], [58, 1.86], [63, 1.84], [70, .36], [76, .36],
    [81, 1.08], [84, 1.08], [88, 1.96], [89, 1.95], [95, .38],
    [96, .39], [102, 1.83], [106, 1.82], [108, 1.05], [150, 1.05],
])


def trajectory(kind, t, period=8., radius=.50):
    """返回世界系位置、速度、加速度。圆心取图 6 局部坐标原点。"""
    p = np.zeros((len(t), 3))
    v, a = np.zeros_like(p), np.zeros_like(p)
    if kind == "circle":
        w = 2 * np.pi / period
        p[:, 0], p[:, 2] = radius * np.cos(w*t), radius * np.sin(w*t)
        v[:, 0], v[:, 2] = -w*p[:, 2], w*p[:, 0]
        a = -w**2 * p
    elif kind == "vertical":
        z = PchipInterpolator(*HEIGHTS.T)
        p[:, :2] = [.44, 1.]
        p[:, 2], v[:, 2], a[:, 2] = (z(t, nu=i) for i in range(3))
    else:
        raise ValueError(kind)
    return p, v, a


def wall_force(y, wall, threshold, k):
    # 单个等效作用点沿 +Y 受力，单位 N。间隙为局部等效墙距。
    return k * np.maximum(threshold - (wall - y), 0.)


def skew(vec):
    result = np.zeros((len(vec), 3, 3))
    result[:, 0, 1], result[:, 0, 2], result[:, 1, 2] = -vec[:, 2], vec[:, 1], -vec[:, 0]
    return result - result.transpose(0, 2, 1)


def reference_inputs(p, a, wall, threshold, k_model):
    # 以预测模型反解参考推力和机体姿态，给定零航向，机体上轴沿所需推力方向。
    force = MASS * (a - GRAVITY)
    force[:, 1] -= wall_force(p[:, 1], wall, threshold, k_model)
    thrust = np.linalg.norm(force, axis=1)
    ez = force / thrust[:, None]
    ey = np.cross(ez, [1., 0., 0.])
    ey /= np.linalg.norm(ey, axis=1, keepdims=True)
    rot = np.stack((np.cross(ey, ez), ey, ez), axis=2)
    omega = Rotation.from_matrix(rot[:-1].transpose(0, 2, 1) @ rot[1:]).as_rotvec() / DT
    return rot, np.column_stack((thrust[:-1], omega))


def feedback(p, rot, u, wall, threshold, k_model, horizon):
    """对每个起点求有限时域二次跟踪问题的首步增益，批量处理相邻窗口。"""
    # 误差状态为世界系位置、速度、左乘姿态误差。控制为总推力和机体角速度。
    # 权重是本示例的选择，各实验组共用。不能由论文图中的误差反推原权重。
    q = np.diag([400., 400., 400., 16., 16., 16., 2., 2., 2.])
    r = np.diag([.05, .025, .025, .025])
    n = len(u)
    A = np.tile(np.eye(9), (n, 1, 1))
    B = np.zeros((n, 9, 4))
    A[:, :3, 3:6] = DT * np.eye(3)
    axis = rot[:-1, :, 2]
    # 线性化时保留吸力对预测位置的导数，只有进入作用范围才生效。
    grad = (wall - p[:-1, 1] < threshold) * k_model / MASS
    tilt = -skew(axis * u[:, :1] / MASS)
    for offset, scale in [(0, .5 * DT**2), (3, DT)]:
        A[:, offset+1, 1] += scale * grad
        A[:, offset:offset+3, 6:] = scale * tilt
        B[:, offset:offset+3, 0] = scale * axis / MASS
    B[:, 6:, 1:] = DT * rot[:-1]
    count = n - horizon + 1
    gains = np.empty((count, 4, 9))
    for start in range(0, count, 1024):
        stop = min(count, start + 1024)
        P = 10 * q
        for j in reversed(range(horizon)):
            aj, bj = A[start+j:stop+j], B[start+j:stop+j]
            bt_p = bj.transpose(0, 2, 1) @ P
            K = np.linalg.solve(r + bt_p @ bj, bt_p @ aj)
            P = q + aj.transpose(0, 2, 1) @ P @ (aj - bj @ K)
        gains[start:stop] = K
    return gains


def simulate(ref, wall, threshold, k, compensate, horizon, noise):
    p, v, a = ref
    model = k if compensate else 0.
    rot, u = reference_inputs(p, a, wall, threshold, model)
    gains = feedback(p, rot, u, wall, threshold, model, horizon)
    # 所有对照组初始位置、速度和水平姿态完全一致。
    x, vel, R = p[0].copy(), v[0].copy(), np.eye(3)
    data = []
    for i, perturbation in enumerate(noise):
        angle = Rotation.from_matrix(R @ rot[i].T).as_rotvec()
        error = np.concatenate((x - p[i], vel - v[i], angle))
        cmd = np.clip(u[i] - gains[i] @ error, [5, -3, -3, -3], [27, 3, 3, 3])
        applied = cmd + perturbation
        real_force = wall_force(x[1], wall, threshold, k)
        model_force = wall_force(x[1], wall, threshold, model)
        acc = GRAVITY + R[:, 2] * (applied[0] / MASS)
        acc[1] += real_force / MASS
        x = x + DT*vel + .5*DT**2 * acc
        vel = vel + DT*acc
        R = R @ Rotation.from_rotvec(DT * applied[1:]).as_matrix()
        data.append([(i+1)*DT, *p[i+1], *x, wall-x[1], real_force, model_force, *cmd, *applied])
        if x[1] >= wall:
            break
    return np.asarray(data)


def plot_results(path, ref, results, wall, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    circle = kind == "circle"
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1, 1.5]},
                             layout="constrained")
    left, right = axes
    time = np.arange(len(ref)) * DT
    left.set(xlabel="X (m)" if circle else "Time (s)", ylabel="Z (m)",
             title="XZ projection" if circle else "Inspection height")
    if circle:
        left.set_aspect("equal", adjustable="box")
    right.set(xlabel="Time (s)", ylabel="Y tracking error (cm)", title="Wall-normal tracking error")
    colors = ["#00979a", "#e19116", "#9741aa", "#165abc"]
    for (name, data), color in zip(results.items(), colors):
        left.plot(data[:, 4] if circle else data[:, 0], data[:, 6], color=color, lw=1.6)
        line, = right.plot(data[:, 0], (data[:, 5]-data[:, 2])*100, color=color, lw=1.6, label=name)
        if data[-1, 7] <= 0:
            right.plot(*line.get_xydata()[-1], marker="x", color=color, ms=9)
    left.plot(ref[:, 0] if circle else time, ref[:, 2], "--", lw=1.2, color="#202b3b", label="Reference")
    if circle:
        right.axhline((wall-ref[0, 1])*100, color="#414758", ls="--", lw=1.2, label="Wall")
    right.axhline(0, color="#414758", lw=.8, alpha=.6)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e5e8ed", linewidth=.7)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Circular flight along a wall  /  Fig. 6 reconstruction" if circle else "Vertical inspection  /  Fig. 10(c) approximation",
                 fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=165)
    plt.close(fig)
    if circle:
        # 按论文视角单独绘制三维图，放大法向比例以分辨厘米量级的偏差。
        fig = plt.figure(figsize=(8.4, 7.2))
        ax = fig.add_subplot(projection="3d")
        radius = np.max(np.abs(ref[:, 0]))
        edge = radius * np.array([-1., 1., 1., -1., -1.])
        ax.plot(edge, np.full(5, wall), edge[[0, 0, 1, 1, 0]],
                color="#536375", ls="--", lw=1.6, label="Wall")
        ax.plot(*ref.T, color="#222934", ls="--", lw=1.6, label="Reference", zorder=8)
        for (name, data), color in zip(results.items(), colors):
            xyz = np.vstack((ref[0], data[:, 4:7]))
            ax.plot(*xyz.T, color=color, lw=1.8, label=name)
        ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_ylim(min(-.01, ax.get_ylim()[0]), max(.06, ax.get_ylim()[1]))
        ax.set_box_aspect((1, .85, 1))
        ax.view_init(elev=23, azim=-42)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.03), ncol=3, frameon=False)
        fig.suptitle("Single-wall circle  /  Fig. 6 reconstruction", fontsize=15, fontweight="bold")
        fig.text(.5, .916, "Wall-normal axis enlarged   |   Distances in metres", ha="center", color="#536375")
        fig.subplots_adjust(left=.04, right=.96, bottom=.13, top=.90)
        fig.savefig(path.with_name("trajectory_3d.png"), dpi=165)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", choices=["circle", "vertical"], default="circle")
    parser.add_argument("--period", type=float, default=8., help="圆轨迹周期，论文未给出，单位秒")
    parser.add_argument("--radius", type=float, default=.5, help="圆半径，单位米")
    parser.add_argument("--gap", type=float, help="参考轨迹到墙的有效间隙，单位米")
    parser.add_argument("--horizon", type=int, default=20, help="预测步数，默认沿用仓库 MPC 配置的 20 步")
    parser.add_argument("--noise", type=float, help="推力和各角速度噪声标准差的数值，分别以 N 和 rad/s 计")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="保存参考、跟踪数据和曲线图的目录")
    args = parser.parse_args()
    circle = args.trajectory == "circle"
    gap = args.gap if args.gap is not None else (.05 if circle else .10)
    sigma = args.noise if args.noise is not None else (.2 if circle else 0.)
    if not all(np.isfinite(x) and x > 0 for x in (args.period, args.radius, gap)) or args.horizon < 1:
        parser.error("周期、半径、间隙与预测步数必须为正")
    if not np.isfinite(sigma) or sigma < 0 or args.seed < 0:
        parser.error("噪声与随机种子须非负")
    duration = args.period if circle else HEIGHTS[-1, 0]
    steps = round(duration / DT)
    if steps < 4 or not np.isclose(steps*DT, duration, rtol=0, atol=1e-9):
        parser.error("周期须至少为四个采样间隔且为 0.01 s 的整数倍")
    t = np.arange(steps + args.horizon + 1) * DT
    ref = trajectory(args.trajectory, t, args.period, args.radius)
    wall = ref[0][0, 1] + gap
    threshold = .10 if circle else .132
    cases = [(1., False), (4., False), (10., False), (10., True)] if circle else [(4.1, False), (4.1, True)]
    noise = np.random.default_rng(args.seed).normal(0., sigma, (steps, 4))
    out = args.out or Path("logs") / ("paper_" + args.trajectory)
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out/"reference.csv", np.column_stack((t, *ref))[:steps+1], delimiter=",", comments="",
               header="time_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,ax_m_s2,ay_m_s2,az_m_s2")
    print(f"{args.trajectory} | {duration:g} s | N={args.horizon} | wall={wall:g} m | "
          f"d_thr={threshold:g} m | noise={sigma:g} | seed={args.seed}")
    results = {}
    with (out/"tracking.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "time_s", "ref_x", "ref_y", "ref_z", "x", "y", "z", "gap_m",
                         "start_wall_N", "start_predicted_N", "cmd_T", "cmd_wx", "cmd_wy", "cmd_wz",
                         "applied_T", "applied_wx", "applied_wy", "applied_wz"])
        for k, enabled in cases:
            name = f"{'SC-MPC' if enabled else 'MPC'} k={k:g}"
            data = simulate(ref, wall, threshold, k, enabled, args.horizon, noise)
            results[name] = data
            writer.writerows([name, *row] for row in data)
            if data[-1, 7] <= 0:
                print(f"{name}: {data[-1, 0]:.2f} s 触及等效墙面，未计全程误差")
            else:
                err = 100 * (data[:, 4:7] - data[:, 1:4])
                rmse = np.sqrt(np.mean(err**2, axis=0))
                print(f"{name}: Y MAE {np.abs(err[:, 1]).mean():.3f} cm，XYZ RMSE {rmse.round(3)} cm，"
                      f"最小间隙 {100*data[:, 7].min():.3f} cm")
    plot_results(out/"tracking.png", ref[0][:steps+1], results, wall, args.trajectory)
    print(out.resolve())


if __name__ == "__main__":
    main()
