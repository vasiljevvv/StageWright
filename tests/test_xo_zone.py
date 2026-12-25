"""Точность спада кроссовера в зоне ±1 октава от желаемой частоты среза."""
import tempfile
from types import SimpleNamespace as NS

import numpy as np

from phasepilot.core import autotune as AT
from phasepilot.core.demo import make_demo_v1
from phasepilot.core.dsp import filter_response
from phasepilot.core.model import FilterSpec
from phasepilot.core.xover import design_crossovers, desired_db


def _db(z):
    return 20 * np.log10(np.maximum(np.abs(z), 1e-9))


def test_digital_filter_compensates_natural_rolloff():
    """У твитера собственный спад 12 dB/окт на 2 kHz: цифровой фильтр подбирается так, чтобы ИТОГОВЫЙ спад
    в зоне ±1 окт. от 3 kHz совпал с желаемым LR24 (а не складывался с естественным, делая спад круче)."""
    f = np.geomspace(100, 20000, 800)
    nat = _db(filter_response(f, "butterworth", 12, 2000.0, True))
    des = FilterSpec("linkwitz_riley", 3000, 24)
    ch = NS(xo_hp=des, xo_lp=FilterSpec())
    st = NS(peq_f_min=20, peq_f_max=20000)
    out = design_crossovers(f, nat, np.zeros_like(f), ch, st)
    hp = out["hp"]
    dig = _db(filter_response(f, hp.kind, hp.slope, hp.freq, True)) if hp.active else np.zeros_like(f)
    want = desired_db(f, des, FilterSpec())
    z = (f >= 1500) & (f <= 6000)
    far = f >= 4500
    res = nat + dig - want
    res = res - res[far].mean()
    naive = nat + _db(filter_response(f, "linkwitz_riley", 24, 3000.0, True)) - want
    naive = naive - naive[far].mean()
    assert np.abs(res[z]).max() < np.abs(naive[z]).max() - 1.0  # заметно лучше «как задано»
    assert np.abs(res[z]).max() < 2.5


def test_autotune_zone_slope_and_sum():
    pr = make_demo_v1(tempfile.mkdtemp(), "3way_rear_sub1", seed=101)
    _, t, _ = AT.autotune(pr)
    fd = np.array(t["fd"])
    worst = 0.0
    for c in t["channels"]:
        res = np.array(c["curves"]["final"]) - np.array(c["curves"]["want"])
        for k in ("xo_hp", "xo_lp"):
            x = c[k]
            if x and x.get("freq"):
                m = (fd >= x["freq"] / 2) & (fd <= x["freq"] * 2)
                worst = max(worst, float(np.abs(res[m]).max()))
    assert worst <= 2.5, worst
    assert max(v["max_db"] for v in t["sum"].values()) <= 1.5
