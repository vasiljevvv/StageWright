"""Быстрая выборка Монте-Карло (фиксированные seed, не из набора подбора). Полный набор — validation/run_all.sh."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from validation.mc_system import run_one  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_pair_oracle_smoke():
    rows = [run_one((ROOT, s, "P", None, False)) for s in range(60000, 60010)]
    assert all(r["ok_run"] for r in rows)
    assert all(r["constraints_ok"] for r in rows)
    assert all(all(r["pol_ok"]) for r in rows)
    gaps = np.array([r["oracle_gap"] for r in rows])
    assert np.percentile(gaps, 90) < 0.02, gaps
    xs = np.abs([v for r in rows for v in r["xo_shift_ms"]])
    assert xs.max() < 0.03


def test_system_smoke():
    rows = [run_one((ROOT, s, "A", None, False)) for s in range(60100, 60108)]
    assert all(r["ok_run"] for r in rows)
    assert all(r["constraints_ok"] for r in rows)
    pol = [v for r in rows for v in r["pol_ok"]]
    assert np.mean(pol) >= 0.95
