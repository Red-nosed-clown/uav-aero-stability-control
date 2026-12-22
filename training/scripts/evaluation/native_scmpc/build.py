"""从本地 SC-MPC 源码构建独立求解进程，保留 ROS 工程原文件。"""
import argparse
from pathlib import Path
import re
import subprocess
import yaml

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[2]
ROOT = next(p / "SC-MPC" for p in HERE.parents if (p / "SC-MPC/GTSAMIntegration/JPCM.cpp").is_file())
SRC = ROOT / "GTSAMIntegration"
CONFIG = ROOT / "config/ctrl_param_fpv_MPC_vicon.yaml"
OUTPUT = TRAINING / "logs/native_scmpc"
PREFIX = TRAINING / "logs/gtsam403"


def extract(build):
    # 去掉仅供融合定位用的两个不稳定版头文件。MPC 因子使用稳定版 GTSAM。
    for name in ("gtsam_wrapper.h", "factors.h", "factors.cpp"):
        text = (SRC/name).read_text(encoding="utf-8")
        text = re.sub(r"^#include <gtsam_unstable/.*$", "", text, flags=re.M)
        # 逐因子打印会污染进程的控制量输出。
        text = re.sub(r'^\s*printf\(" F_w_suction:.*$', "", text, flags=re.M)
        (build/name).write_text(text, encoding="utf-8")
    graph = (SRC/"JPCM.cpp").read_text(encoding="utf-8")
    start = graph.index("void buildJPCMFG::buildFactorGraph", graph.index("Single-point JPCM"))
    graph = graph[start:graph.index("\n}", start)+2]
    if "const Odom_Data_t &odom" not in graph or "DynamicsFactorTGyro" not in graph:
        raise RuntimeError("未找到原版单点建图函数")
    (build/"single_point.inc").write_text(graph+"\n", encoding="utf-8")
    # 从原版 MPC 分支提取 LM 终止条件，保留其默认求解器设置。
    control = (ROOT/"src/controller.cpp").read_text(encoding="utf-8")
    begin = control.index("gtsam::LevenbergMarquardtParams parameters;", control.index("else if(mode_switch == MPC "))
    (build/"lm.inc").write_text(control[begin:control.index("graph_.empty()", begin)], encoding="utf-8")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["Factor_graph"]
    aliases = dict(low="CLF_LOW", high="CLF_HIGH", glow="G_CLF_LOW", ghigh="G_CLF_HIGH",
                   thr="CLF_THR", gthr="G_CLF_THR", alpha="CLF_ALPHA")
    fields = sorted(set(re.findall(r"param_\.factor_graph\.(\w+)", graph)))
    with (build/"parameters.inc").open("w", encoding="utf-8") as f:
        for field in fields:
            value = cfg[aliases.get(field, field)]
            dtype = "int" if field == "OPT_LENS_TRAJ" else "double"
            f.write(f"{dtype} {field} = {float(value):.16g};\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=PREFIX, help="GTSAM 4.0.3 安装目录")
    prefix = parser.parse_args().prefix.resolve()
    lib = prefix/"lib"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    extract(OUTPUT)
    if not (prefix/"include/gtsam/config.h").exists():
        raise FileNotFoundError("请先构建 GTSAM 4.0.3，或用 --prefix 指定安装目录")
    subprocess.run(["g++", "-std=c++17", "-O2", "-DNDEBUG", "-DEIGEN_INITIALIZE_MATRICES_BY_ZERO",
                    "-include", "boost/serialization/version.hpp", "-include", "boost/serialization/library_version_type.hpp",
                    "-I"+str(OUTPUT), "-I"+str(prefix/"include"), "-I/usr/include/eigen3",
                    str(HERE/"solver.cpp"), str(OUTPUT/"factors.cpp"), "-L"+str(lib), "-Wl,-rpath,"+str(lib),
                    "-lgtsam", "-lboost_serialization", "-o", str(OUTPUT/"solver")], check=True)
    print(OUTPUT/"solver")


if __name__ == "__main__":
    main()
