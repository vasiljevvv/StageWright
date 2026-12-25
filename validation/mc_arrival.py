"""Монте-Карло оценки времени прихода одного канала: ошибка vs истина (с вычитанием состояния DSP при замере)."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def collect(root, seeds, cls="A", spec_fn=None):
    sys.path.insert(0, os.path.join(HERE, ".."))
    sys.path.insert(0, root)
    from phasepilot.core.dsp import state_phase
    from phasepilot.core.rew_io import make_grid, to_grid
    from validation.mc_system import spec_for
    from validation.synth import make_scenario

    g = make_grid(ppo=48)
    rows = []
    for sd in seeds:
        rng = np.random.default_rng(sd + 7)
        sp = spec_for(cls, rng)
        if spec_fn:
            sp = spec_fn(sp)
        sc = make_scenario(sd, sp)
        for k, c in enumerate(sc.project.channels):
            r = to_grid(sc.meas[k], g)
            base = state_phase(g, c.base_delay_ms * 1e-3, c.base_pol, c.base_rot, c.anchor(), "a10d", None)
            rows.append(dict(seed=sd, k=k, ch=c, meas=sc.meas[k], r=r, phi0=r.phi - base, tau=sc.truth["tau"][k],
                             flo=sc.truth["flo"], fhi=sc.truth["fhi"]))
    return rows


def report(name, errs, rows):
    e = np.abs(np.array(errs)) * 1e3
    print(f"{name:28s} mean {e.mean():.3f} med {np.median(e):.3f} p95 {np.percentile(e,95):.3f} max {e.max():.3f}  >0.03: {np.mean(e>0.03):.3f}")
    by = {}
    for r, x in zip(rows, e):
        by.setdefault(r["ch"].driver, []).append(x)
    print("   " + " | ".join(f"{d}: mean {np.mean(v):.3f} p95 {np.percentile(v,95):.3f}" for d, v in sorted(by.items())))
