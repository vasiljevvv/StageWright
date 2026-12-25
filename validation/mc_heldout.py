"""Held-out тест оценки времени прихода (абсолютной), по каналам, seed ВНЕ набора подбора (100–159).
python validation/mc_heldout.py <root> <seed0> <n> [limited]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
root, seed0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
limited = len(sys.argv) > 4
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, root)
from phasepilot.core.optimizer import Optimizer
from phasepilot.core.rew_io import make_grid, to_grid
from validation.mc_system import spec_for
from validation.synth import make_scenario

g = make_grid(ppo=48)
errs, drv, edge = [], [], []
for sd in range(seed0, seed0 + n):
    sp = spec_for("N" if limited else "A", np.random.default_rng(sd + 7))
    sc = make_scenario(sd, sp)
    rs = [to_grid(m, g) for m in sc.meas]
    o = Optimizer(sc.project, rs)
    for k, c in enumerate(sc.project.channels):
        t = o.arr0[k]
        errs.append((t - sc.truth["tau"][k]) * 1e3)
        drv.append(c.driver)
errs = np.array(errs); drv = np.array(drv)
def line(name, e):
    a = np.abs(e)
    print(f"{name:12s} n={len(e):4d} bias {e.mean():+.3f} mean|e| {a.mean():.3f} med {np.median(a):.3f} p95 {np.percentile(a,95):.3f} p99 {np.percentile(a,99):.3f} max {a.max():.3f} >0.03: {np.mean(a>0.03):.2f}")
line("ALL", errs)
for d in sorted(set(drv)):
    line(d, errs[drv == d])
