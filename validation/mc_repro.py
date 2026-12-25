"""Воспроизводимость: одна и та же физическая система, разные (а) состояния DSP при замере + шум, (б) seed поиска.

Результаты должны совпадать: задержки с точностью до шага/0.04 мс, полярность и rotation — идентичны
(или эквивалентны по стоимости). Использование:
  python validation/mc_repro.py --root <ядро> --n 40 --seed0 50000 --out res.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def one(args):
    root, seed = args
    sys.path.insert(0, os.path.join(HERE, ".."))
    sys.path.insert(0, root)
    import numpy as np

    from phasepilot.core.optimizer import optimize
    from phasepilot.core.rew_io import make_grid, to_grid
    from validation.mc_system import spec_for
    from validation.synth import make_scenario

    rng = np.random.default_rng(seed + 7)
    sp = spec_for("A", rng)
    sp.scene = 0.7
    g = make_grid(ppo=48)
    out = {"seed": seed, "variants": [], "search": []}
    for v in range(3):  # разные состояния DSP при замере и разный шум
        sc = make_scenario(seed, sp, variant=v)
        res = optimize(sc.project, [to_grid(m, g) for m in sc.meas])
        out["variants"].append([(c.delay_ms, c.pol_deg, c.rot_deg) for c in res.channels])
    sc = make_scenario(seed, sp, variant=0)
    rs = [to_grid(m, g) for m in sc.meas]
    for ss in (1, 2):  # разные случайные старты поиска на тех же данных
        sc.project.settings.search_seed = ss
        res = optimize(sc.project, rs)
        out["search"].append([(c.delay_ms, c.pol_deg, c.rot_deg) for c in res.channels])
    out["search"].insert(0, out["variants"][0])
    return out


def pair_stats(a, b):
    dd = [abs(x[0] - y[0]) for x, y in zip(a, b)]
    return max(dd), all(x[1] == y[1] for x, y in zip(a, b)), all(x[2] == y[2] for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, ".."))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=50000)
    ap.add_argument("--out", default="repro.json")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    with Pool(2) as p:
        rows = p.map(one, [(root, a.seed0 + i) for i in range(a.n)])
    json.dump(rows, open(a.out, "w"))
    for key, name in (("variants", "разные состояния DSP + шум"), ("search", "разные seed поиска")):
        mx, ident, same_pr = [], 0, 0
        for r in rows:
            vs = r[key]
            ps = [pair_stats(vs[0], vs[j]) for j in (1, 2)]
            mx += [p_[0] for p_ in ps]
            for p_ in ps:
                same_pr += int(p_[1] and p_[0] <= 0.04)
                ident += int(p_[1] and p_[2] and p_[0] <= 0.04)
        n = 2 * len(rows)
        import numpy as np

        print(f"{name}: идентичные решения {ident}/{n} ({ident/n:.3f}); полярность+задержка ≤0.04 мс: {same_pr}/{n}; "
              f"макс. |Δзадержки| mean {np.mean(mx):.3f} p95 {np.percentile(mx,95):.3f} max {np.max(mx):.3f} мс")


if __name__ == "__main__":
    main()
