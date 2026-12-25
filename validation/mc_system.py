"""Монте-Карло: полный конвейер (to_grid → optimize) на случайных системах с известной истиной.

Запуск:  python validation/mc_system.py --root /путь/к/ядру --n 300 --seed0 1000 --out res.json [--class A|B]
`--root` позволяет прогнать ту же проверку на исходной (baseline) и на доработанной версии ядра.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def _setup(root):
    sys.path.insert(0, os.path.join(HERE, ".."))  # для пакета validation
    sys.path.insert(0, root)  # ядро берём из root (первый в path)


def spec_for(cls: str, rng):
    from validation.synth import Spec

    sp = Spec()
    sp.topology = "2way" if rng.random() < 0.5 else "3way"
    sp.rear = bool(rng.random() < 0.6)
    sp.sub = bool(rng.random() < 0.6)
    sp.scene = float(rng.choice([0.0, 0.7, 1.0]))
    sp.model_err = float(rng.choice([0.0, 0.0, 0.02]))
    sp.jitter_ms = float(rng.choice([0.0, 0.003]))
    if cls == "P":  # одна сторона, одна пара: точный оракул (полный перебор)
        sp.topology = "2way"
        sp.rear = False
        sp.sub = False
        sp.one_side = True
        sp.scene = 0.0
        sp.coherent = False
        sp.filt_kinds = ("linkwitz_riley", "butterworth", "bessel")
        sp.hidden_phase = bool(rng.random() < 0.5)
    if cls == "B":
        sp.hidden_phase = True
        sp.rear = False
        sp.sub = False
        sp.scene = 0.0
    if cls == "C":  # любые семейства фильтров + скрытая фаза: истина = перебор (оракул), не равенство приходов
        sp.coherent = False
        sp.filt_kinds = ("linkwitz_riley", "butterworth", "bessel")
        sp.hidden_phase = True
    if cls == "N":  # тяжёлый режим: плохой SNR и узкая полоса
        sp.noise_floor_db = (35.0, 55.0)
        sp.band_lo = (40.0, 80.0)
        sp.band_hi = (8000.0, 12000.0)
    return sp


def run_one(args):
    root, seed, cls, init_seed, clean = args
    _setup(root)
    import numpy as np

    from phasepilot.core.optimizer import optimize
    from phasepilot.core.rew_io import make_grid, to_grid
    from validation.metrics import evaluate2, neighbours, pair_oracle_gap
    from validation.synth import make_scenario

    rng = np.random.default_rng(seed + 7)
    sc = make_scenario(seed, spec_for(cls, rng), clean=clean)
    t0 = time.time()
    try:
        g = make_grid(ppo=48)
        rs = [to_grid(m, g) for m in sc.meas]
        from phasepilot.core import optimizer as O

        kw = {}
        if init_seed is not None and "init_seed" in optimize.__code__.co_varnames:
            kw["init_seed"] = init_seed
        res = optimize(sc.project, rs, **kw)
        out = evaluate2(sc, res)
        if cls == "P":
            a_, b_, fc_, hw_ = neighbours(sc)[0]
            gap, best, got = pair_oracle_gap(sc, res, a_, b_, fc_, hw_)
            out["oracle_gap"], out["oracle_best"], out["oracle_got"] = float(gap), float(best), float(got)
        out["ok_run"] = True
        out["settings"] = [(c.delay_ms, c.pol_deg, c.rot_deg) for c in res.channels]
        out["warnings"] = len(res.warnings)
        out["search"] = getattr(res, "search", None)
    except Exception as e:  # noqa: BLE001
        out = {"seed": seed, "ok_run": False, "error": repr(e)}
    out["t"] = time.time() - t0
    out["cls"] = cls
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, ".."))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--cls", default="A")
    ap.add_argument("--init-seed", type=int, default=None)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--out", default="mc.json")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    jobs = [(root, a.seed0 + i, a.cls, a.init_seed, a.clean) for i in range(a.n)]
    with Pool(a.procs) as p:
        rows = p.map(run_one, jobs, chunksize=2)
    json.dump(rows, open(a.out, "w"))
    print("saved", a.out, len(rows))


if __name__ == "__main__":
    main()
