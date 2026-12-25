"""Сводка метрик по файлу(ам) mc*.json."""
from __future__ import annotations

import json
import sys

import numpy as np


def stats(x):
    x = np.abs(np.asarray(x, float))
    if len(x) == 0:
        return "—"
    return f"mean {x.mean():.3f} | p95 {np.percentile(x, 95):.3f} | max {x.max():.3f}"


def scene_of(r):
    sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
    from validation.mc_system import spec_for

    return spec_for(r.get("cls", "A"), np.random.default_rng(r["seed"] + 7)).scene


def xo_phase_deg(r):
    """Фазовая ошибка на кроссовере, ° = сдвиг(мс)·fc·0.36. fc берём из воспроизведённого по seed сценария."""
    from validation.metrics import neighbours
    from validation.synth import make_scenario
    from validation.mc_system import spec_for

    sc = make_scenario(r["seed"], spec_for(r.get("cls", "A"), np.random.default_rng(r["seed"] + 7)))
    fcs = [fc for (_a, _b, fc, _h) in neighbours(sc)]
    return [abs(v) * fc * 0.36 for v, fc in zip(r.get("xo_shift_ms", []), fcs)]


def summarize(path, thr=0.03, thr_deg=3.0):
    rows = json.load(open(path))
    for r in rows:
        if r.get("ok_run"):
            r["scene"] = scene_of(r)
    ok = [r for r in rows if r.get("ok_run")]
    for r in ok:
        r["xo_deg"] = xo_phase_deg(r)
    print(f"== {path}: {len(rows)} сценариев, упало с исключением: {len(rows) - len(ok)}")
    if not ok:
        return {}
    de = [v for r in ok for v in r["delay_err_ms"]]
    lr = [v for r in ok if r["scene"] > 0 for v in r["lr_resid_ms"]]  # L/R-критерий только при сцене > 0
    xo = [v for r in ok for v in r["xo_resid_ms"]]
    gap = [v for r in ok for v in r["coh_gap"]]
    po = [v for r in ok for v in r["pol_ok"]]
    rn = [v for r in ok for v in r["rot_nonzero"]]
    print("остаток L/R (корреляция), мс  :", stats(lr), " доля >0.03:", f"{np.mean(np.abs(lr) > 0.03):.3f}" if lr else "")
    print("остаток на кроссоверах (GCC)  :", stats(xo))
    print("полярность верна (пары)       :", f"{np.mean(po):.4f}", f"({len(po)} пар)")
    rl = [v for r in ok for v in r.get("rear_lag_ms", [])]
    if rl:
        print("тыл: запаздывание в окне 1.35–4.15 мс:", f"{np.mean([(1.35 <= v <= 4.15) for v in rl]):.3f}")
    ctr = np.mean([r["constraints_ok"] for r in ok])
    # сценарий «успешен» — все каналы <=thr по задержке, L/R<=thr, полярность верна, зазор когерентности ≤0.02
    succ = [
        all(abs(v) <= thr for v in r.get("xo_shift_ms", [])) and (r["scene"] == 0 or all(abs(v) <= thr for v in r["lr_resid_ms"]))
        and all(r["pol_ok"]) and r["constraints_ok"] and r.get("oracle_gap", 0.0) <= 0.01
        for r in ok
    ]
    # критерий приёмки по фазе: |фазовая ошибка на кроссовере| ≤ 3° (полшага rotation) ИЛИ сдвиг ≤0.03 мс
    succ2 = [
        all((abs(v) <= thr or d <= thr_deg) for v, d in zip(r.get("xo_shift_ms", []), r["xo_deg"]))
        and (r["scene"] == 0 or all(abs(v) <= thr for v in r["lr_resid_ms"]))
        and all(r["pol_ok"]) and r["constraints_ok"] and r.get("oracle_gap", 0.0) <= 0.01
        for r in ok
    ]
    dg = [d for r in ok for d in r["xo_deg"]]
    if dg:
        dg = np.array(dg)
        print("фаза на кроссовере, °         :", stats(dg), f" p99 {np.percentile(dg, 99):.2f}  доля >3°: {np.mean(dg > 3):.3f}  >6°: {np.mean(dg > 6):.3f}")
    print("УСПЕХ-ФАЗА (xo ≤3° или ≤0.03 мс, L/R ≤0.03, полярность, огр., оракул):", f"{np.mean(succ2):.3f}", f"({sum(succ2)}/{len(succ2)})")
    print("ограничения DSP соблюдены     :", f"{ctr:.4f}")
    print("УСПЕХ (сдвиги кроссоверов и L/R ≤0.03 мс, полярность, ограничения, оракул ≤0.01):", f"{np.mean(succ):.3f}", f"({sum(succ)}/{len(succ)})")
    xs = [v for r in ok for v in r.get("xo_shift_ms", [])]
    if xs:
        print("остаточный сдвиг на кроссоверах (макс. когерентности), мс:", stats(xs), " доля >0.03:", f"{np.mean(np.abs(xs) > 0.03):.3f}")
    og = [r["oracle_gap"] for r in ok if "oracle_gap" in r]
    if og:
        og = np.array(og)
        print("зазор к ТОЧНОМУ оракулу пары   :", stats(og), " доля >0.01:", f"{np.mean(og > 0.01):.3f}", " >0.05:", f"{np.mean(og > 0.05):.3f}")
    lp = [x for r in ok if r["scene"] > 0 for x in r.get("lr_params", [])]
    if lp:
        print("L/R: полярность согласована    :", f"{np.mean([x['pol_consistent'] for x in lp]):.3f}", " rotation равны:", f"{np.mean([x['rot_equal'] for x in lp]):.3f}", " ошибка (dR−dL) vs истина, мс:", stats([x['delay_err_ms'] for x in lp if x['rot_equal']]))
    print("время/сценарий, с             :", f"{np.mean([r['t'] for r in ok]):.2f}")
    return {"succ": succ, "rows": ok}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
