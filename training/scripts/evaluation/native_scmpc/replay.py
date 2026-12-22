"""固定同一批 Isaac 轨迹，离线比较三种预测的下一拍法向扰动力误差。"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .build import TRAINING
from .residual import HISTORY, MAX_FORCE, History, MODEL


def replay(folder, s, actor):
    dt, mass = s["dt"], s["mass"]
    rng = np.random.default_rng(s["seed"])
    count = round(s["period"]/dt)
    rng.normal(0., s["noise"], (count, 4))
    noise = rng.normal(0., .03, (count, 3))
    # 两个能完成全程的控制器各贡献一条轨迹，所有估计方法共用同一段测量。
    totals = []
    with (folder/"tracking.csv").open(encoding="utf-8") as stream:
        data = defaultdict(list)
        for row in csv.DictReader(stream):
            data[row.pop("case")].append({k: float(v) for k,v in row.items()})
    for name in ("SC + mean", "SC + PPO"):
        if not s["cases"][name]["completed"]:
            continue
        policy = History(actor)
        prev_R = np.eye(3)
        prev_velocity = np.array([0., 0., np.pi/s["period"]])
        distance = s["gap_m"]+.16
        errors = []
        for i, row in enumerate(data[name]):
            nominal = mass*np.clip(s["gain"]*(s["onset"]-distance), 0., 1.5)
            mean = MAX_FORCE*np.clip(np.mean(policy.samples), -1., 1.) if i>=HISTORY else 0.
            ppo = policy.predict()
            expected = ppo if name=="SC + PPO" else mean
            if not np.isclose(expected, row["delta_N"], atol=1e-6):
                raise ValueError("回放与在线残差不一致")
            # 此处仅在离线计分时读取环境真值，不把它交给估计器。
            errors.append(nominal + np.array([0., mean, ppo]) - row["start_wall_N"])
            velocity = np.array([row[k] for k in ("vx","vy","vz")])
            specific = prev_R.T @ ((velocity-prev_velocity)/dt + [0.,0.,9.81]) + noise[i]
            policy.observe(specific, prev_R[1], distance, mass, s["gain"], s["onset"])
            prev_velocity = velocity
            prev_R = Rotation.from_quat([row[k] for k in ("qx","qy","qz","qw")]).as_matrix()
            distance = row["center_distance_m"]
        totals.extend(errors)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=TRAINING/"logs/isaac_native")
    parser.add_argument("--actor", type=Path, default=MODEL)
    args = parser.parse_args()
    grouped = defaultdict(list)
    for path in sorted(args.out.glob("*/summary.json")):
        s = json.loads(path.read_text())
        samples = replay(path.parent, s, args.actor)
        if samples:
            grouped[(s["profile"], s["horizon"], s["environment_multiplier"])].extend(samples)
    with (args.out/"force_replay.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "horizon", "scale", "samples", "SC_RMSE_N", "mean_RMSE_N", "PPO_RMSE_N"])
        for key, errors in sorted(grouped.items()):
            rmse = np.sqrt(np.mean(np.square(errors), axis=0))
            print(key, len(errors), rmse)
            writer.writerow([*key, len(errors), *rmse])


if __name__ == "__main__":
    main()
