"""无需 Isaac 的原因子、零残差退化、残差方向和观测时序回归检查。"""
import numpy as np
from .controller import Solver
from .residual import History, HISTORY


def main():
    rng = np.random.default_rng(42)
    with Solver() as solver:
        for n in (20, 60):
            refs = np.tile([0., 0., 1.2, 0., 0., 0., 1., 0., 0., 0.], (n, 1))
            for gap in (.04, .12):
                for mass in (1., .979):
                    for _ in range(3):
                        state = refs[0].copy()
                        state[:6] += rng.normal(size=6) * .005
                        params = state, refs, mass, 10., .16+gap, .26
                        baseline = solver.solve(*params)
                        zero = solver.solve(*params, 0.)
                        np.testing.assert_allclose(zero[:7], baseline[:7], atol=1e-10, rtol=0)
            for mass in (1., .979):
                params = refs[0], refs, mass, 10., .21, .26
                minus, base, plus = [solver.solve(*params, d) for d in (-.1, None, .1)]
                assert minus[1] < base[1] < plus[1] and minus[5] < base[5] < plus[5]
                # 在线性区施加正残差与等效平移吸力起点应给出同一控制。
                shifted = solver.solve(*params[:-1], .26+.1/(mass*10.))
                np.testing.assert_allclose(plus[:7], shifted[:7], atol=1e-6, rtol=0)
    policy = History()
    for _ in range(HISTORY):
        assert policy.predict() == 0.
        policy.observe(np.array([0., .7, 9.81]), np.array([0., 1., 0.]), .21, 1., 10., .26)
    assert .1 < policy.predict() < .3
    policy.observe(np.zeros(3), np.array([0., 0., 1.]), .21, 1., 10., .26)
    assert policy.predict() == 0.
    print("PASS 24 组零残差、两种质量、正负方向、等效线性区和历史清空")


if __name__ == "__main__":
    main()
