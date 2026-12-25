"""Воспроизводимый бенчмарк вычислительного ядра (синтетика с известной геометрией).

python tools/benchmark_core.py [--seeds 100-107] [--preset 3way_rear_sub1] [--out report.md]

Метрики на каждый seed: отклонение суммы каналов от целевой кривой (max/rms, dB), точность спада кроссоверов в зоне
±1 октава (max/rms, dB), доля каналов с EQ в допуске, максимальный буст полосы, запас до клипа. Результат — таблица и
агрегаты (среднее, p95, максимум). Это проверка на СИНТЕТИКЕ: она не заменяет реальные замеры.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phasepilot.core import autotune as AT  # noqa: E402
from phasepilot.core.demo import make_demo_v1  # noqa: E402


def zone_stats(t):
    z = [z for c in t["channels"] for z in c.get("xo_zone", [])]
    return [x["max_db"] for x in z], [x["rms_db"] for x in z]


def run(seed, preset):
    pr = make_demo_v1(tempfile.mkdtemp(), preset, seed=seed)
    r, t, _ = AT.autotune(pr)
    zmx, zms = zone_stats(t)
    sm = t["sum"]
    return {
        "seed": seed,
        "sum_max_db": max(v["max_db"] for v in sm.values()),
        "sum_rms_db": max(v["rms_db"] for v in sm.values()),
        "zone_max_db": max(zmx) if zmx else 0.0,
        "zone_rms_db": float(np.mean(zms)) if zms else 0.0,
        "eq_in_tol": float(np.mean([bool(c["eq"].get("within_tol")) for c in t["channels"]])),
        "max_band_boost_db": max((c["eq"].get("max_boost_db", 0.0) for c in t["channels"]), default=0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-103")
    ap.add_argument("--preset", default="3way_rear_sub1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    rows = []
    for s in seeds:
        rows.append(run(s, a.preset))
        print(rows[-1], flush=True)
    keys = [k for k in rows[0] if k != "seed"]
    lines = ["| seed | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for r in rows:
        lines.append(f"| {r['seed']} | " + " | ".join(f"{r[k]:.2f}" for k in keys) + " |")
    for name, fn in (("среднее", np.mean), ("p95", lambda v: np.percentile(v, 95)), ("максимум", np.max)):
        lines.append(f"| {name} | " + " | ".join(f"{fn([r[k] for r in rows]):.2f}" for k in keys) + " |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
