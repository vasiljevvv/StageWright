"""Вероятность попадания в локальный минимум: по разбросу итоговой стоимости независимых стартов (res.search.costs)."""
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/PhasePilot")
from validation import mc_system as M
import phasepilot.core.optimizer as O
from phasepilot.core.rew_io import make_grid, to_grid
from validation.synth import make_scenario
cls, seed0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
g = make_grid(ppo=48); out = []
for sd in range(seed0, seed0 + n):
    sc = make_scenario(sd, M.spec_for(cls, np.random.default_rng(sd + 7)))
    res = O.optimize(sc.project, [to_grid(m, g) for m in sc.meas])
    s = res.search
    out.append(dict(seed=sd, costs=[float(x) for x in s["costs"]], best=int(s["best_start"])))
json.dump(out, open(sys.argv[4], "w"))
fr = [np.mean(np.array(o["costs"]) > min(o["costs"]) + 0.01) for o in out]
sp = [max(o["costs"]) - min(o["costs"]) for o in out]
print(cls, "сценариев", n, "| доля стартов, застрявших выше лучшего на >0.01: %.2f" % np.mean(fr),
      "| сценариев с ≥1 таким стартом: %.2f" % np.mean(np.array(sp) > 0.01),
      "| лучший — базовый (первый) старт: %.2f" % np.mean([o["best"] == 0 for o in out]),
      "| медиана разброса %.3f" % np.median(sp))
