"""Режим «замер без фильтров»: виртуальные фильтры должны давать то же, что замер с реальными фильтрами."""
import copy
import os

import numpy as np

from phasepilot.core import demo
from phasepilot.core.model import Channel, FilterSpec, Project, preset_channels
from phasepilot.core.optimizer import load_responses, optimize
from phasepilot.core.rew_io import make_grid


def _write(tmpdir, project, with_filters):
    f = make_grid(2.0, 20000.0, 48)
    out = copy.deepcopy(project)
    for ch in out.channels:
        dist, lvl, fs, inv = demo._GEOM[ch.name]
        src = copy.deepcopy(ch)
        if not with_filters:
            src.hp, src.lp = FilterSpec(), FilterSpec()
        h = demo.synth_channel(src, f, dist, lvl, fs, inv)
        path = os.path.join(tmpdir, ("f_" if with_filters else "b_") + ch.name.replace(" ", "_") + ".txt")
        demo.write_rew_txt(path, f, h, ch.name)
        ch.file = path
        ch.bypass = not with_filters
    return out


def test_virtual_filters_match_real(tmp_path):
    base = Project(name="t", channels=preset_channels("3way_rear_sub2"))
    real = _write(str(tmp_path), base, True)
    virt = _write(str(tmp_path), base, False)
    rr, rv = load_responses(real), load_responses(virt)
    for c, a, b in zip(real.channels, rr, rv):
        lo, hi = c.passband(60.0, 8000.0)
        m = (a.f >= max(lo, 40)) & (a.f <= hi) & (a.mag > a.mag.max() * 0.1)
        dm = 20 * np.log10(b.mag[m] / a.mag[m])
        dp = np.degrees(np.angle(np.exp(1j * (b.phi[m] - a.phi[m]))))
        assert np.max(np.abs(dm)) < 0.1, (c.name, np.max(np.abs(dm)))
        assert np.max(np.abs(dp)) < 3.0, (c.name, np.max(np.abs(dp)))


def test_same_result_both_ways(tmp_path):
    base = Project(name="t", channels=preset_channels("3way_rear_sub2"))
    real = _write(str(tmp_path), base, True)
    virt = _write(str(tmp_path), base, False)
    a = optimize(real, load_responses(real))
    b = optimize(virt, load_responses(virt))
    assert b.summary["coh_after"] > 0.98
    assert abs(a.summary["coh_after"] - b.summary["coh_after"]) < 0.02
    assert b.summary["lr_after"] < 0.06
    for ca, cb in zip(a.channels, b.channels):
        assert abs(ca.arrival_before_ms - cb.arrival_before_ms) < 0.08, (ca.name, ca.arrival_before_ms, cb.arrival_before_ms)
