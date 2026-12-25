"""Gain по сумме каналов: самый тихий излучатель задаёт уровень, сумма следует целевой кривой."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phasepilot.core.demo import make_demo_project  # noqa: E402
from phasepilot.core.optimizer import finalize_levels, load_responses, optimize, prepare_levels  # noqa: E402
from phasepilot.core.rew_io import GridResponse  # noqa: E402


def _run(tmp_path, hot=None, mmm=False):
    p = make_demo_project(str(tmp_path))
    fr = np.geomspace(20, 20000, 60)
    T = np.interp(np.log10(fr), np.log10([20, 100, 1000, 20000]), [6, 3, 0, -4])
    tf = os.path.join(str(tmp_path), "t.txt")
    open(tf, "w").write("\n".join(f"{a:.2f}\t{b:.2f}" for a, b in zip(fr, T)))
    p.settings.auto_gain, p.settings.target_file = True, tf
    resp = load_responses(p)
    for i, c in enumerate(p.channels):
        if hot and c.name in hot:
            r = resp[i]
            resp[i] = GridResponse(r.f, r.mag * 10 ** (hot[c.name] / 20), r.phi, r.bulk_delay_s, r.phimin, getattr(r, "meta", None), getattr(r, "ext", None))
        if mmm:
            c.mmm_file, c.mmm_index = c.file, -1
    r1, g1 = prepare_levels(p, resp)
    res1 = optimize(p, r1, None, g1)
    fin = finalize_levels(p, r1, g1, res1)
    res2 = optimize(p, fin[0], None, fin[1]) if fin else res1
    gains = fin[1] if fin else g1
    return p, fr, T, res1, res2, gains


def _dev(res, fr, T):
    f = res.f
    t = np.interp(np.log(f), np.log(fr), T)
    m = (f >= 40) & (f <= 16000)
    out = []
    for _side, (_b, a) in res.sums.items():
        e = 20 * np.log10(np.abs(a))[m] - t[m]
        out.append(float(np.sqrt(np.mean((e - e.mean()) ** 2))))
    return max(out)


def test_quietest_sets_level_and_sum_follows_target(tmp_path):
    p, fr, T, res1, res2, g = _run(tmp_path, hot={"Твитер лев": 8.0, "Твитер прав": 8.0, "Вуфер лев": -5.0})
    gs = {c["name"]: c["gain_db"] for c in g["channels"]}
    step = p.settings.gain_step_db
    fronts = [c.name for c in p.channels if c.driver != "rear_fill"]
    assert max(gs[n] for n in fronts) == 0.0  # самый тихий излучатель — 0 dB
    assert all(v <= 1e-9 for v in gs.values())  # усиления нет
    assert all(abs(v / step - round(v / step)) < 1e-6 for v in gs.values())
    assert _dev(res2, fr, T) < 1.0 and _dev(res2, fr, T) <= _dev(res1, fr, T) + 0.05


def test_mmm_level_is_source_of_truth(tmp_path):
    """Свип снят громче MMM на отдельных каналах: уровень задаёт MMM, сумма всё равно на цели."""
    p, fr, T, _res1, res2, g = _run(tmp_path, hot={"Твитер лев": 8.0}, mmm=True)
    assert all(c["source"] == "mmm" for c in g["channels"])
    assert _dev(res2, fr, T) < 1.0
