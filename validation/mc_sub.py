"""Сабвуфер: фазовая ошибка на кроссовере сабвуфер–СЧ/вуфер (независимая метрика когерентности) и ошибка абсолютного прихода."""
import sys, numpy as np
sys.path.insert(0, "/home/claude/PhasePilot")
from validation import mc_system as M
from validation.metrics import neighbours, xo_shift, pair_oracle_gap
from validation.synth import make_scenario
import phasepilot.core.optimizer as O
from phasepilot.core.rew_io import make_grid, to_grid
import os
if os.environ.get('OLDW'):
    O.Optimizer._xo_w = lambda self, a, b, s: max(1.0 - s, self.XO_FLOOR)
seed0, n = int(sys.argv[1]), int(sys.argv[2])
g = make_grid(ppo=48); gaps = []; deg = []; ms = []; arr = []; fcs = []
for sd in range(seed0, seed0 + n):
    sp = M.spec_for("A", np.random.default_rng(sd + 7)); sp.sub = True
    if len(sys.argv) > 3: sp.scene = float(sys.argv[3])
    sc = make_scenario(sd, sp)
    chs = sc.project.channels
    pairs = [(a, b, fc, hw) for (a, b, fc, hw) in neighbours(sc) if "subwoofer" in (chs[a].driver, chs[b].driver)]
    if not pairs: continue
    res = O.optimize(sc.project, [to_grid(m, g) for m in sc.meas])
    for a, b, fc, hw in pairs:
        s, _ = xo_shift(sc, res, a, b, fc, hw)
        gp = pair_oracle_gap(sc, res, a, b, fc, hw); gaps.append(gp[0] if isinstance(gp, tuple) else gp)
        ms.append(abs(s)); deg.append(abs(s) * fc * 0.36); fcs.append(fc)
ms, deg = np.array(ms), np.array(deg)
print("пар с сабвуфером:", len(ms), "| сдвиг мс: mean %.3f p95 %.3f max %.3f" % (ms.mean(), np.percentile(ms, 95), ms.max()),
      "| фаза °: median %.1f p95 %.1f >6°: %.2f" % (np.median(deg), np.percentile(deg, 95), np.mean(deg > 6)))

gaps = np.array(gaps); print("зазор когерентности к оракулу: mean %.4f p95 %.4f max %.4f доля >0.01: %.2f >0.03: %.2f" % (gaps.mean(), np.percentile(gaps,95), gaps.max(), np.mean(gaps>0.01), np.mean(gaps>0.03)))
