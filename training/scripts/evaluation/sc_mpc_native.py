"""Isaac Sim + 原版单点因子图。对照普通 MPC、标称补偿、均值残差和单维 PPO。"""
import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from native_scmpc.controller import CFG, PREFIX, Solver, reference_window, state_vector
from native_scmpc.residual import History, HISTORY, MAX_FORCE
from sc_mpc_isaac import (ARM, RADIUS, DT, FIELDS, COLORS, build_scene, curve, export_replay, motor_wrench,
                          plot, read_state, support_y, trajectory)

GROUPS = ("MPC", "SC-MPC", "SC + mean", "SC + PPO")
EXTRA = ["delta_N", "predicted_vy", "solve_ms", "iterations", "vy_error_m_s", "prediction_error_N"]


def scenario(profile, gap):
    # 将世界原点平移到参考圆心。送入原控制器的 Y 坐标仍按配置中的绝对墙坐标表示。
    if profile == "vicon":
        params = CFG["rotor_drag"]
        mass, k, D, onset = CFG["mass"], -params["x"], -params["y"], -params["z"]
    else:
        mass, k, D, onset = 1., 10., ARM+RADIUS+gap, ARM+RADIUS+.10
    return mass, k, D, onset


def run(world, body, app, solver, refs, p, v, params, group, n, scale, disturbances, args):
    mass, k, D, onset = params
    wall = args.gap + ARM + RADIUS
    shift = D - wall
    model = 0. if group == "MPC" else k
    history = History(args.actor)
    body.set_world_poses(p[:1].astype("f"), np.array([[1., 0., 0., 0.]], dtype="f"))
    body.set_velocities(np.r_[v[0], 0., 0., 0.].astype("f")[None])
    x, R, vel, rates, _ = read_state(body)
    if not np.allclose(x, p[0], atol=1e-6) or not np.allclose(vel, v[0], atol=1e-6):
        raise RuntimeError("初始状态不一致")
    rows = []
    start = world.current_time_step_index
    for i, noise in enumerate(disturbances):
        if not app.is_running() or not world.is_playing():
            raise InterruptedError("仿真提前中断")
        delta = None
        if group == "SC + PPO":
            delta = history.predict()
        elif group == "SC + mean":
            delta = (MAX_FORCE*np.clip(np.mean(history.samples), -1., 1.)
                     if len(history.samples) == HISTORY else 0.)
        state = state_vector(x, vel, R, shift)
        solution = solver.solve(state, refs[i+1:i+n+1], mass, model, D, onset, delta, DT)
        # 原版建图已包含首步软限幅。只在执行器层沿用相同的旋翼推力限制。
        cmd = solution[:4]
        motors, wrench = motor_wrench(cmd + noise[:4], rates)
        nominal = mass*np.clip(model*(x[1] - wall + onset), 0., 1.5)
        predicted = nominal + (delta or 0.)
        # 仅环境使用实际强度倍率和姿态相关的涵道净空，不向策略传入这些量。
        gap = wall - x[1] - support_y(R)
        actual = mass*np.clip(scale*k*(onset - ARM - RADIUS - gap), 0., 1.5)
        force = R[:, 2]*wrench[0]
        force[1] += actual
        body.apply_forces_and_torques_at_pos(forces=force[None].astype("f"),
                                             torques=(R @ wrench[1:])[None].astype("f"), is_global=True)
        world.step(render=args.gui and i % 2 == 0)
        if world.current_time_step_index != start + i + 1:
            raise RuntimeError("物理时间步未对齐")
        old_x, old_R, old_vel = x, R, vel
        x, R, vel, rates, quat = read_state(body)
        # 第 i 拍的飞行响应只能在第 i+1 拍使用。模拟比力含重力换算和测量噪声。
        specific = old_R.T @ ((vel-old_vel)/DT + [0., 0., 9.81]) + noise[4:]
        history.observe(specific, old_R[1], wall - old_x[1], mass, k, onset)
        contact = np.linalg.norm(body.get_net_contact_forces(dt=DT)[0])
        clearance = wall-x[1]-support_y(R)
        row = [(i+1)*DT, *p[i+1], *x, *vel, wall-x[1], clearance, actual, predicted, contact,
               *cmd, *motors, *quat, delta or 0., solution[5], solution[7], solution[8],
               solution[5]-vel[1], predicted-actual]
        if not np.isfinite(row).all():
            raise ArithmeticError("非有限控制或状态")
        rows.append(row)
        if clearance <= 0 or contact > 1e-4:
            break
    return np.asarray(rows)


def summarize(rows, steps):
    complete = bool(len(rows) == steps and rows[-1, 11] > 0 and rows[-1, 14] <= 1e-4)
    out = dict(completed=complete, steps=len(rows), min_gap_cm=100*rows[:, 11].min(),
               max_contact_N=rows[:, 14].max(), solve_median_ms=np.median(rows[:, -4]),
               solve_p95_ms=np.percentile(rows[:, -4], 95))
    if complete:
        out["y_rmse_cm"] = 100*np.sqrt(np.mean((rows[:, 5]-rows[:, 2])**2))
        out["xyz_rmse_cm"] = (100*np.mean((rows[:, 4:7]-rows[:, 1:4])**2, axis=0)**.5).tolist()
    return out


def experiment(args, app):
    from omni.isaac.core import World
    from omni.isaac.core.utils.stage import get_current_stage
    from matplotlib.colors import to_rgb
    params = scenario(args.profile, args.gap)
    mass, k, D, onset = params
    wall = args.gap + ARM + RADIUS
    steps = round(args.period / DT)
    t = np.arange(steps+max(args.horizons)+1)*DT
    p, v, _ = trajectory("circle", t, args.period, .5)
    p[:, 2] += 1.2
    refs = reference_window(p, v, D-wall)
    world = World(physics_dt=DT, rendering_dt=DT, stage_units_in_meters=1., backend="numpy", device="cpu")
    stage, body = build_scene(world, wall, p[:steps+1], args.gui, mass)
    with Solver(args.prefix) as solver:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            disturbances = np.column_stack((rng.normal(0., args.noise, (steps, 4)),
                                             rng.normal(0., .03, (steps, 3))))
            for n in args.horizons:
                for scale in args.scales:
                    folder = args.out/f"{args.profile}_N{n}_gain{scale:g}_seed{seed}"
                    folder.mkdir(parents=True, exist_ok=True)
                    results, stats = {}, {}
                    print("NATIVE_CASE", folder, flush=True)
                    with (folder/"tracking.csv").open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["case", *FIELDS, *EXTRA])
                        for name in GROUPS:
                            data = run(world, body, app, solver, refs, p, v, params, name, n, scale,
                                       disturbances, args)
                            writer.writerows([name, *row] for row in data)
                            stream.flush()
                            results[name] = data
                            stats[name] = summarize(data, steps)
                            print("NATIVE_RESULT", name, stats[name], flush=True)
                    # 不用短轨迹与完整轨迹直接比较 RMSE。另报三种补偿方案的共同时间段。
                    common = min(len(results[name]) for name in GROUPS[1:])
                    for name in GROUPS[1:]:
                        d = results[name][:common]
                        stats[name]["common_y_rmse_cm"] = 100*np.mean((d[:, 5]-d[:, 2])**2)**.5
                        stats[name]["common_force_rmse_N"] = np.mean(d[:, -1]**2)**.5
                        stats[name]["common_next_vy_rmse_m_s"] = np.mean(d[:, -2]**2)**.5
                    summary = dict(profile=args.profile, horizon=n, dt=DT, gap_m=args.gap, mass=mass,
                                   gain=k, onset=onset, wall_D=D, environment_multiplier=scale, seed=seed,
                                   noise=args.noise, period=args.period, common_steps=common, cases=stats)
                    plot(folder, p[:steps+1], results, wall)
                    if seed == args.seeds[0]:
                        for j, data in enumerate(results.values()):
                            curve(stage, f"/World/Flight_{j}", np.vstack((p[0], data[:, 4:7])), to_rgb(COLORS[j]), .003)
                        stage.GetRootLayer().Export(str((folder/"scene.usda").resolve()))
                        summary["replay_frames"] = export_replay({key: val[:, :len(FIELDS)]
                            for key, val in results.items()}, p[0], folder)
                    (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    world.stop()
    world.clear()
    World.clear_instance()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["paper", "vicon"], default="paper")
    parser.add_argument("--horizons", nargs="+", type=int, default=[CFG["Factor_graph"]["OPT_LENS_TRAJ"]])
    parser.add_argument("--scales", nargs="+", type=float, default=[1., 1.3])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--noise", type=float, default=.2)
    parser.add_argument("--period", type=float, default=8.)
    parser.add_argument("--gap", type=float, default=.05)
    parser.add_argument("--out", type=Path, default=Path("logs/isaac_native"))
    parser.add_argument("--actor", type=Path, default=PREFIX.parent/"native_scmpc/actor.npz")
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if min(args.horizons)<1 or max(args.horizons)>200 or min(args.seeds)<0 or args.noise<0 or min(args.scales)<0:
        parser.error("预测步数应为 1 至 200，种子、噪声和倍率应非负")
    if not np.isfinite([args.period, args.gap, args.noise, *args.scales]).all() or args.period<=0 or args.gap<=0:
        parser.error("参数应有限，周期和间隙必须为正")
    if not np.isclose(round(args.period / DT)*DT, args.period, atol=1e-9, rtol=0):
        parser.error("周期应为 0.01 秒的整数倍")
    sys.argv = sys.argv[:1]
    from omni.isaac.kit import SimulationApp
    app = SimulationApp({"headless": not args.gui, "anti_aliasing": 0, "fast_shutdown": False})
    try:
        experiment(args, app)
    finally:
        app.close()


if __name__ == "__main__":
    # 避免本机旧版 Kit 在退出后再次清理原生插件。
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
