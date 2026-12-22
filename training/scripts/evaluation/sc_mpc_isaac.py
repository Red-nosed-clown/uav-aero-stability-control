"""在 Isaac Sim 2023.1 的单面墙场景中重建论文图 6。仅用于仿真。"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .sc_mpc_paper import DT, MASS, feedback, reference_inputs, trajectory, wall_force
else:
    from sc_mpc_paper import DT, MASS, feedback, reference_inputs, trajectory, wall_force


# 以图 9 的约 32 cm 机体外宽构造四旋翼碰撞体。惯量为仿真假设，单位 kg·m²。
ARM = .095
RADIUS = .065
HALF_HEIGHT = .0175
INERTIA = np.array([.007, .007, .012])
CENTERS = ARM * np.array([[1., 1., 0.], [-1., 1., 0.], [-1., -1., 0.], [1., -1., 0.]])
MIX = np.vstack((np.ones(4), CENTERS[:, 1], -CENTERS[:, 0], [.016, -.016, .016, -.016]))
INVERSE_MIX = np.linalg.inv(MIX)
CASES = [("MPC k=1", 1., False), ("MPC k=4", 4., False),
         ("MPC k=10", 10., False), ("SC-MPC k=10", 10., True)]
COLORS = ["#008e8b", "#d47d08", "#9339a7", "#185bd0"]
THRESHOLD = .10
FIELDS = ("time_s ref_x ref_y ref_z x y z vx vy vz center_distance_m clearance_m "
          "start_wall_N start_model_N contact_N thrust_cmd_N wx_cmd wy_cmd wz_cmd "
          "motor1_N motor2_N motor3_N motor4_N qw qx qy qz").split()


def support_y(R):
    # 圆柱涵道在世界系 Y 轴的支撑距离，并计入姿态变化。
    axis = R[1]
    duct = (CENTERS @ axis).max() + RADIUS * np.linalg.norm(axis[:2]) + HALF_HEIGHT * abs(axis[2])
    return max(duct, np.abs(axis) @ np.array([.06, .05, .025]))


def motor_wrench(command, rates):
    # 角速度内环将指令转成力矩，再按四个旋翼各自的推力限幅重算合力与合力矩。
    torque = INERTIA * (command[1:] - rates) / .025 + np.cross(rates, INERTIA * rates)
    motors = np.clip(INVERSE_MIX @ np.r_[command[0], torque], 0., 6.75)
    return motors, MIX @ motors


def curve(stage, path, points, color, width):
    from pxr import UsdGeom, Vt
    line = UsdGeom.BasisCurves.Define(stage, path)
    line.CreateTypeAttr("linear")
    line.CreateCurveVertexCountsAttr([len(points)])
    line.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32)))
    line.CreateWidthsAttr([width])
    line.SetWidthsInterpolation("constant")
    line.CreateDisplayColorAttr([color])


def build_scene(world, wall, ref, gui, mass_kg=MASS):
    from omni.isaac.core.prims import RigidPrimView
    from omni.isaac.core.utils.stage import get_current_stage
    from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics

    stage = get_current_stage()

    def shape(path, offset, color, size=None, collides=True):
        if size is None:
            geom = UsdGeom.Cylinder.Define(stage, path)
            geom.CreateRadiusAttr(RADIUS)
            geom.CreateHeightAttr(2 * HALF_HEIGHT)
            geom.CreateAxisAttr("Z")
        else:
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(1.)
        geom.AddTranslateOp().Set(Gf.Vec3d(*map(float, offset)))
        if size is not None:
            geom.AddScaleOp().Set(Gf.Vec3f(*size))
        geom.CreateDisplayColorAttr([color])
        if collides:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(geom.GetPrim()).CreateContactOffsetAttr(.001)
        return geom

    shape("/World/Wall", (0, wall + .025, 1.2), (.43, .55, .67), (3., .05, 2.4))
    shape("/World/Floor", (0, 0, -.025), (.14, .17, .21), (6., 6., .05))
    root = "/World/Quad"
    body = UsdGeom.Xform.Define(stage, root)
    body.AddTranslateOp().Set(Gf.Vec3d(*map(float, ref[0])))
    body.AddOrientOp().Set(Gf.Quatf(1.))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(mass_kg)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, INERTIA)))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
    rigid.CreateLinearDampingAttr(0.)
    rigid.CreateAngularDampingAttr(0.)
    rigid.CreateSleepThresholdAttr(0.)
    shape(root + "/Body", (0, 0, 0), (.13, .19, .25), (.12, .1, .05))
    for i, center in enumerate(CENTERS):
        shape(root + f"/Duct{i}", center, (.95, .36, .06) if center[0] > 0 else (.09, .34, .66))
        arm = shape(root + f"/Arm{i}", center / 2, (.16, .18, .2), (.135, .018, .018), False)
        # 机臂旋转应在非均匀缩放之前应用。
        rotate = arm.AddRotateZOp()
        rotate.Set(float(np.degrees(np.arctan2(center[1], center[0]))))
        translate, scale, rotate = arm.GetOrderedXformOps()
        arm.SetXformOpOrder([translate, rotate, scale])
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(850.)
    curve(stage, "/World/Reference", ref, (.14, .96, .55), .005)
    if gui:
        from omni.isaac.core.utils.viewports import set_camera_view
        set_camera_view(eye=np.array([1.45, -2.2, 1.65]), target=np.array([0., 0., 1.2]))
    view = world.scene.add(RigidPrimView(root, name="quad", track_contact_forces=True))
    world.reset()
    if view.count != 1 or not np.isclose(view.get_masses()[0], mass_kg):
        raise RuntimeError("PhysX 机体初始化失败")
    return stage, view


def read_state(body):
    xyz, quat = body.get_world_poses()
    velocity = body.get_velocities()[0].astype(float)
    R = Rotation.from_quat(quat[0, [1, 2, 3, 0]]).as_matrix()
    return xyz[0].astype(float), R, velocity[:3], R.T @ velocity[3:], quat[0].copy()


def run_case(world, body, ref, wall, k, compensate, noise, args, app):
    p, v, a = ref
    model = k if compensate else 0.
    # 参考姿态水平时将实体墙换到图 6 的等效间隙坐标，预测中保留法向力的位置导数。
    effective = wall - (ARM + RADIUS)
    rot, u = reference_inputs(p, a, effective, THRESHOLD, model)
    gains = feedback(p, rot, u, effective, THRESHOLD, model, args.horizon)
    # 只在每组起点设置真实状态，其后完全由 PhysX 推进。
    body.set_world_poses(p[:1].astype(np.float32), np.array([[1., 0., 0., 0.]], np.float32))
    body.set_velocities(np.r_[v[0], np.zeros(3)].astype(np.float32)[None])
    x, R, vel, rates, _ = read_state(body)
    if not np.allclose(x, p[0], atol=1e-6) or not np.allclose(vel, v[0], atol=1e-6):
        raise RuntimeError("组间初始条件不一致")
    records = []
    start = world.current_time_step_index
    for i, perturbation in enumerate(noise):
        if not app.is_running() or not world.is_playing():
            raise InterruptedError("仿真已停止")
        angle = Rotation.from_matrix(R @ rot[i].T).as_rotvec()
        error = np.r_[x-p[i], vel-v[i], angle]
        cmd = np.clip(u[i] - gains[i] @ error, [5, -3, -3, -3], [27, 3, 3, 3])
        motors, wrench = motor_wrench(cmd + perturbation, rates)
        actual = wall_force(x[1], wall - support_y(R), THRESHOLD, k)
        predicted = wall_force(x[1], effective, THRESHOLD, model)
        force = R[:, 2] * wrench[0]
        force[1] += actual
        body.apply_forces_and_torques_at_pos(forces=force[None].astype(np.float32),
                                             torques=(R @ wrench[1:])[None].astype(np.float32),
                                             is_global=True)
        world.step(render=args.gui and i % 2 == 0)
        if world.current_time_step_index != start + i + 1:
            raise RuntimeError("物理步数与控制周期不匹配")
        x, R, vel, rates, quat = read_state(body)
        contact = np.linalg.norm(body.get_net_contact_forces(dt=DT)[0])
        gap = wall - x[1] - support_y(R)
        row = [(i+1)*DT, *p[i+1], *x, *vel, wall-x[1], gap, actual, predicted, contact, *cmd, *motors, *quat]
        if not np.isfinite(row).all():
            raise ArithmeticError("仿真产生非有限状态")
        records.append(row)
        if gap <= 0 or contact > 1e-4:
            break
    return np.asarray(records)


def plot(out, ref, results, wall):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13., 6.5))
    ax = fig.add_subplot(121, projection="3d")
    err = fig.add_subplot(222)
    gap = fig.add_subplot(224)
    edge = np.array([-.6, .6, .6, -.6, -.6])
    ax.plot(edge, [wall]*5, 1.2 + edge[[0, 0, 1, 1, 0]], "--", color="#738090", label="Wall")
    for (name, data), color in zip(results.items(), COLORS):
        xyz = np.vstack((ref[0], data[:, 4:7]))
        ax.plot(*xyz.T, color=color, label=name, lw=1.9)
        err.plot(data[:, 0], 100*(data[:, 5]-data[:, 2]), color=color, lw=1.6)
        gap.plot(data[:, 0], 100*data[:, 11], color=color, lw=1.6)
    ax.plot(*ref.T, color="#202637", ls="--", lw=1.1, label="Reference")
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.view_init(elev=23, azim=-46)
    ax.set_box_aspect((1., .75, 1.))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.095), ncol=3, frameon=False, fontsize=9)
    for chart, title in [(err, "Wall-normal tracking error (cm)"), (gap, "Duct-to-wall clearance (cm)")]:
        chart.set_title(title, loc="left", fontsize=12, weight="bold")
        chart.grid(color="#e5e9ef")
        chart.axhline(0., c="#6b7787", lw=.7)
        chart.spines[["top", "right"]].set_visible(False)
        chart.set_xlim(0, (len(ref)-1)*DT)
    gap.set_xlabel("Time (s)")
    fig.suptitle("Isaac Sim   /   Single-wall circular flight", weight="bold", fontsize=16)
    fig.subplots_adjust(left=.02, right=.97, bottom=.18, top=.85, hspace=.42, wspace=.17)
    fig.savefig(out/"tracking.png", dpi=160)
    plt.close(fig)


def export_replay(results, initial, out):
    """将实测位姿写进独立回放场景，原始动力学场景保留在 scene.usda。"""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    # 在独立图层中写时间采样，避免修改 Kit 正在渲染的物理场景。
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str((out/"scene.usda").resolve())))
    body = stage.GetPrimAtPath("/World/Quad")
    UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(True)
    pos = body.GetAttribute("xformOp:translate")
    quat = body.GetAttribute("xformOp:orient")
    stage.SetTimeCodesPerSecond(1 / DT)
    stage.SetFramesPerSecond(1 / DT)
    stage.SetStartTimeCode(0)
    frame = 0
    intervals = {}
    for index, (name, rows) in enumerate(results.items()):
        first = frame
        # 每段仅显示对应组的航迹，参考圆始终可见。
        for j in range(len(results)):
            path = UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/Flight_{j}"))
            path.CreateVisibilityAttr().Set("inherited" if index == j else "invisible", Usd.TimeCode(frame))
        pos.Set(Gf.Vec3d(*map(float, initial)), frame)
        quat.Set(Gf.Quatf(1.), frame)
        for row in rows:
            frame += 1
            pos.Set(Gf.Vec3d(*map(float, row[4:7])), frame)
            quat.Set(Gf.Quatf(*map(float, row[-4:])), frame)
        intervals[name] = [first, frame]
        frame += 1
    stage.SetEndTimeCode(frame-1)
    replay = str((out/"replay.usda").resolve())
    stage.GetRootLayer().Export(replay)
    check = Usd.Stage.Open(replay)
    positions = check.GetPrimAtPath("/World/Quad").GetAttribute("xformOp:translate")
    if positions.GetNumTimeSamples() != frame or not np.allclose(positions.Get(frame-1), rows[-1, 4:7]):
        raise RuntimeError("回放时间采样与物理轨迹不符")
    return intervals


def experiment(args, app):
    from omni.isaac.core import World
    from matplotlib.colors import to_rgb
    world = World(physics_dt=DT, rendering_dt=DT, stage_units_in_meters=1., backend="numpy", device="cpu")
    steps = round(args.period / DT)
    t = np.arange(steps + args.horizon + 1) * DT
    ref = trajectory("circle", t, args.period, .5)
    ref[0][:, 2] += 1.2
    wall = ARM + RADIUS + args.gap
    noise = np.random.default_rng(args.seed).normal(0., args.noise, (steps, 4))
    stage, body = build_scene(world, wall, ref[0][:steps+1], args.gui)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out/"reference.csv", np.column_stack((t, *ref))[:steps+1], delimiter=",", comments="",
               header="time_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,ax_m_s2,ay_m_s2,az_m_s2")
    np.savetxt(out/"noise.csv", noise, delimiter=",", comments="", header="thrust_N,wx,wy,wz")
    summary = dict(engine="Isaac Sim / PhysX CPU", dt=world.get_physics_dt(), mass_kg=MASS,
                   wall_y_m=wall, gap_m=args.gap, period_s=args.period, horizon=args.horizon,
                   seed=args.seed, noise_std=args.noise, threshold_m=THRESHOLD, cases={})
    if not np.isclose(summary["dt"], DT):
        raise RuntimeError("物理时间步不正确")
    results = {}
    with (out/"tracking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", *FIELDS])
        for j, (name, k, enabled) in enumerate(CASES):
            data = run_case(world, body, ref, wall, k, enabled, noise, args, app)
            results[name] = data
            writer.writerows([name, *row] for row in data)
            stream.flush()
            ok = bool(len(data) == steps and data[-1, 11] > 0 and data[-1, 14] <= 1e-4)
            stats = dict(completed=ok, steps=len(data), min_clearance_cm=100*data[:, 11].min(),
                         max_contact_N=data[:, 14].max())
            if ok:
                errors = 100*(data[:, 4:7] - data[:, 1:4])
                stats["rmse_cm"] = np.sqrt(np.mean(errors**2, axis=0)).tolist()
                stats["mae_y_cm"] = np.mean(abs(errors[:, 1]))
            summary["cases"][name] = stats
            print("PHYSX_RESULT", name, stats, flush=True)
            curve(stage, f"/World/Flight_{j}", np.vstack((ref[0][0], data[:, 4:7])), to_rgb(COLORS[j]), .003)
    world.stop()
    stage.GetRootLayer().Export(str((out/"scene.usda").resolve()))
    summary["replay_frames"] = export_replay(results, ref[0][0], out)
    plot(out, ref[0][:steps+1], results, wall)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("PHYSX_OUTPUT", out.resolve(), flush=True)
    world.clear()
    World.clear_instance()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", type=float, default=8.)
    parser.add_argument("--gap", type=float, default=.05, help="水平姿态下涵道外缘距墙的参考净空，单位米")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--noise", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gui", action="store_true", help="显示 Isaac Sim 场景")
    parser.add_argument("--out", type=Path, default=Path("logs/isaac_paper_circle"))
    args = parser.parse_args()
    if not np.isfinite([args.period, args.gap, args.noise]).all() or args.noise < 0 or args.seed < 0:
        parser.error("参数必须有限，噪声标准差和种子必须非负")
    if args.period < 4*DT or not np.isclose(round(args.period/DT)*DT, args.period, atol=1e-9, rtol=0):
        parser.error("周期必须是 0.01 秒的整数倍且至少为四步")
    if args.horizon < 1 or args.gap <= 0:
        parser.error("预测步数和间隙必须为正")
    # 避免把脚本参数交给 Kit 解析。
    sys.argv = sys.argv[:1]
    from omni.isaac.kit import SimulationApp
    app = SimulationApp({"headless": not args.gui, "anti_aliasing": 0, "fast_shutdown": False})
    try:
        experiment(args, app)
    finally:
        app.close()


if __name__ == "__main__":
    # 该版 Kit 在 Linux 上关闭后再次回收插件对象会崩溃。仅独立进程在完成
    # app.close() 后跳过解释器二次清理，保留运行错误和非零退出状态。
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
