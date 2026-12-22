"""隔离 Isaac Kit 和 GTSAM 的动态库，按控制周期收发原版单点因子图数据。"""
import os
import subprocess
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .build import CONFIG, OUTPUT, PREFIX

CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


class Solver:
    def __init__(self, prefix=PREFIX):
        self.proc = subprocess.Popen([str(OUTPUT/"solver")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1,
                                     env={"LD_LIBRARY_PATH": str(Path(prefix).resolve()/"lib"),
                                          "LC_ALL": "C"})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.proc.stdin.close()
        code = self.proc.wait(timeout=10)
        self.proc.stdout.close()
        if code and not exc[0]:
            raise RuntimeError(f"GTSAM 进程退出码 {code}")

    def solve(self, state, ref, mass, k, wall, onset, residual=None, dt=.01):
        head = [len(ref), dt, mass, k, wall, onset, int(residual is not None), residual or 0.]
        request = np.concatenate((head, state, ref.ravel()))
        if state.shape != (10,) or ref.shape[1:] != (10,) or not np.isfinite(request).all():
            raise ValueError("控制器输入格式错误")
        self.proc.stdin.write(" ".join(map(str, head + request[8:].tolist()))+"\n")
        result = np.fromstring(self.proc.stdout.readline(), sep=" ")
        if len(result) != 9 or not np.isfinite(result).all():
            raise RuntimeError("GTSAM 求解失败")
        return result


def reference_window(p, v, shift, yaw=0.):
    # 单点建图函数接收完整参考序列，圆轨迹各组使用完全相同的水平姿态参考。
    quat = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
    ref = np.column_stack((p, v, np.tile(quat, (len(p), 1))))
    ref[:, 1] += shift
    return ref


def state_vector(x, vel, R, shift):
    state = np.r_[x, vel, Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]]
    state[1] += shift
    return state
