"""核验 PhysX 日志并按实验条件汇总，截断的回合不计入全程误差。"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from .build import TRAINING


def check_run(path, s):
    cases = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            cases[row.pop("case")].append({k: float(v) for k, v in row.items()})
    assert cases.keys() == s["cases"].keys()
    for name, records in cases.items():
        metrics = s["cases"][name]
        assert len(records) == metrics["steps"]
        col = lambda key: np.array([row[key] for row in records])
        assert np.isfinite([list(r.values()) for r in records]).all()
        np.testing.assert_allclose(col("time_s"), s["dt"]*np.arange(1, len(records)+1))
        np.testing.assert_allclose(col("ref_x")**2+(col("ref_z")-1.2)**2, .25)
        np.testing.assert_allclose(col("clearance_m").min()*100, metrics["min_gap_cm"])
        if metrics["completed"]:
            assert np.all(col("clearance_m")>0) and np.all(col("contact_N")<=1e-4)
            np.testing.assert_allclose((np.mean((col("y")-col("ref_y"))**2)**.5)*100, metrics["y_rmse_cm"])
            np.testing.assert_allclose(col("time_s")[-1], s["period"])
        else:
            assert col("clearance_m")[-1]<=0 or col("contact_N")[-1]>1e-4
            assert "y_rmse_cm" not in metrics
        if name == "MPC":
            assert np.all(col("start_model_N")==0)
        else:
            common = s["common_steps"]
            f = (col("start_model_N")-col("start_wall_N"))[:common]
            np.testing.assert_allclose(np.sqrt(np.mean(f*f)), metrics["common_force_rmse_N"])
            assert np.all(col("delta_N")[:8]==0) and np.max(abs(col("delta_N")))<=.75
            if name=="SC-MPC":
                assert np.all(col("delta_N")==0)
            np.testing.assert_allclose(np.r_[s["gap_m"]+.16, col("center_distance_m")[:-1]],
                                       s["wall_D"]-(s["wall_D"]-s["gap_m"]-.16+np.r_[0., col("y")[:-1]]))
    return sum(map(len, cases.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=TRAINING/"logs/isaac_native")
    base = parser.parse_args().out
    runs = defaultdict(list)
    steps = 0
    for path in sorted(base.glob("*/summary.json")):
        s = json.loads(path.read_text())
        steps += check_run(path.parent/"tracking.csv", s)
        for name, metrics in s["cases"].items():
            key = (s["profile"], s["horizon"], s["environment_multiplier"], s["period"], s["gap_m"], s["noise"], name)
            runs[key].append((s["seed"], metrics))
    if not runs:
        raise FileNotFoundError(base)
    with (base/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        fields = ["y_rmse_cm", "min_gap_cm", "common_force_rmse_N", "common_next_vy_rmse_m_s", "solve_p95_ms"]
        writer.writerow(["profile", "horizon", "scale", "period_s", "gap_m", "noise", "case",
                         "seeds", "finished", "trials", "mean_duration_s"] + ["mean_"+k for k in fields])
        for key, samples in runs.items():
            seeds, group = zip(*samples)
            assert len(set(seeds))==len(group)
            count = sum(x["completed"] for x in group)
            # 只有所有种子均完成才报告整圈 RMSE，避免只挑成功回合。
            avg = [round(float(np.mean([x[k] for x in group])), 7) if all(k in x for x in group) else ""
                   for k in fields]
            writer.writerow([*key, " ".join(map(str, seeds)), count, len(group),
                             round(float(np.mean([x["steps"] for x in group]))*.01, 4), *avg])
    print(f"已核对 {steps} 个物理步，汇总至 {base/'comparison.csv'}")


if __name__ == "__main__":
    main()
