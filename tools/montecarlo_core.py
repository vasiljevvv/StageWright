"""Monte-Carlo полного автонастройщика на синтетике с известной геометрией (воспроизводимо: сценарий = f(seed)).

python tools/montecarlo_core.py --n 100 --workers 2 --out /tmp/mc   # → mc/results.jsonl, mc/failures/*.json, mc/summary.md

Варьируется: схема (2way/3way), seed драйверов (резонансы, уровни, интерференционный провал), шум MMM и свипа (АЧХ и фаза),
частоты кроссоверов (±~40%), крутизна (12–48) и тип (LR/Butterworth) для каждой границы. Неудача сценария: исключение,
сумма дальше 1.5 dB от цели (только для когерентных LR 24/48), ошибка спада в зоне ±1 окт. > 2.0 dB или нет запаса до клипа. Сценарии неудач сохраняются.
"""
import argparse
import json
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SUM_LIM, ZONE_LIM = 1.5, 2.0


def scenario(i, base_seed=5000, ext=False):
    r = np.random.default_rng(base_seed + i)
    preset = ["3way_rear_sub1", "2way_rear_sub1"][int(r.integers(0, 2))]
    k = lambda: float(np.exp(r.uniform(-0.35, 0.35)))
    bd = {"tw": 3000 * k(), "mw": 300 * k(), "ws": 70 * k()}
    def spec():
        return {"kind": ["linkwitz_riley", "butterworth"][int(r.integers(0, 2))], "slope": int(r.choice([12, 24, 24, 36, 48]))}
    sp = {n: spec() for n in bd}
    if r.random() < 0.4:  # 40% сценариев — когерентные LR 24/48 на всех границах (для них сумма должна быть плоской)
        sp = {n: {"kind": "linkwitz_riley", "slope": int(r.choice([24, 24, 48]))} for n in bd}
    for n in sp:  # LR бывает только 24/48 (чётные порядки по 2 биквада)
        if sp[n]["kind"] == "linkwitz_riley" and sp[n]["slope"] not in (12, 24, 48):
            sp[n]["slope"] = 24
    x = {}
    if ext:  # расширенный режим: свой поток rng, чтобы базовые сценарии не менялись
        e = np.random.default_rng(base_seed * 7 + i)
        x = {"ext": True, "dist_scale": float(e.uniform(0.8, 1.35)), "dist_jitter": float(e.uniform(0, 0.2)), "sub_modes": int(e.integers(0, 5)),
             "f_lo": float(e.choice([5, 10, 20, 30, 50])), "f_hi": float(e.choice([8000, 12000, 16000, 20000])),
             "ppo": int(e.choice([12, 24, 48])), "gap": float(e.choice([0, 0, 0.02, 0.05])), "sub_two": bool(e.random() < 0.5)}
    return {**x, "i": i, "seed": int(r.integers(1, 10**6)), "preset": preset, "bd": bd, "sp": sp,
            "mmm_noise": float(r.uniform(0.08, 0.6)), "sw_db": float(r.uniform(0.0, 0.5)), "sw_deg": float(r.uniform(0.0, 3.0))}


def dsp_violations(r, t):
    """Нарушения физических ограничений Awave A10D в итоговых значениях."""
    bad = []
    q = lambda v, st: abs(v / st - round(v / st)) < 1e-6  # noqa: E731
    for c in r.channels:
        if not (0 <= c.delay_ms <= 15 and q(c.delay_ms, 0.02)):
            bad.append(f"{c.name}: delay {c.delay_ms}")
        if c.pol_deg not in (0, 180):
            bad.append(f"{c.name}: polarity {c.pol_deg}")
        if not (0 <= c.rot_deg <= 360 and q(c.rot_deg, 6)):
            bad.append(f"{c.name}: rotation {c.rot_deg}")
    for c in t["channels"]:
        if len(c.get("bands", [])) > 31:
            bad.append(f"{c['name']}: bands {len(c['bands'])}")
        for b in c.get("bands", []):
            if b["kind"] == "allpass":
                continue
            if not (abs(b["freq"] - round(b["freq"])) < 1e-9 and -15 <= b["gain_db"] <= 15 and q(b["gain_db"], 0.1) and 0.3 <= b["q"] <= 15 and q(b["q"], 0.01)):
                bad.append(f"{c['name']}: band {b}")
    return bad


def run_one(args):
    sc, outdir = args
    from phasepilot.core import autotune as AT
    from phasepilot.core.demo import make_demo_v1
    from phasepilot.core.model import FilterSpec
    res = {"i": sc["i"], "ok": False}
    try:
        kw = {}
        if sc.get("ext"):
            kw = dict(dist_scale=sc["dist_scale"], dist_jitter_m=sc["dist_jitter"], sub_modes=sc["sub_modes"], f_lo=sc["f_lo"], f_hi=sc["f_hi"],
                      ppo=sc["ppo"], gap_frac=sc["gap"])
        pr = make_demo_v1(tempfile.mkdtemp(), sc["preset"], seed=sc["seed"], mmm_noise_db=sc["mmm_noise"],
                          sweep_noise_db=sc["sw_db"], sweep_noise_deg=sc["sw_deg"], **kw)
        if sc.get("sub_two"):
            for ch in pr.channels:
                if ch.driver == "subwoofer":
                    ch.meas_ch, ch.use_ch = 1, 2
        F = lambda n, hp: FilterSpec(sc["sp"][n]["kind"], sc["bd"][n], sc["sp"][n]["slope"])
        for ch in pr.channels:
            nm = ch.name
            if nm.startswith("Твитер"):
                ch.xo_hp = F("tw", 1)
            elif nm.startswith("Мидбас"):
                ch.xo_hp, ch.xo_lp = F("ws", 1), F("tw", 0)
            elif nm.startswith("Мид "):
                ch.xo_hp, ch.xo_lp = F("mw", 1), F("tw", 0)
            elif nm.startswith("Вуфер"):
                ch.xo_hp, ch.xo_lp = F("ws", 1), F("mw", 0)
            elif nm.startswith("Саб"):
                ch.xo_lp = F("ws", 0)
        r, t, _ = AT.autotune(pr)
        zmx = [z["max_db"] for c in t["channels"] for z in c.get("xo_zone", [])]
        sm = t["sum"]
        res.update(
            # «когерентный» класс: LR 24/48 — у него сумма должна быть плоской; Butterworth и LR12 суммируются неплоско по определению
            coherent=all(v["kind"] == "linkwitz_riley" and v["slope"] in (24, 48) for v in sc["sp"].values()),
            sum_max_db=max(v["max_db"] for v in sm.values()), sum_rms_db=max(v["rms_db"] for v in sm.values()),
            zone_max_db=max(zmx) if zmx else 0.0, eq_in_tol=float(np.mean([bool(c["eq"].get("within_tol")) for c in t["channels"] if "eq" in c])),
            headroom_db=min(c["clip"]["headroom_db"] for c in t["channels"]),
            max_boost_db=max(c["eq"].get("max_boost_db", 0.0) for c in t["channels"] if "eq" in c),
            gains=[round(c.gain_db, 2) for c in r.channels], delays=[round(c.delay_ms, 2) for c in r.channels],
            dsp_ok=all(0 <= c.delay_ms <= 15 for c in r.channels), n_warn=len(r.warnings))
        bad = dsp_violations(r, t)
        res["dsp_ok"] = res["dsp_ok"] and not bad
        res["dsp_bad"] = bad[:5]
        if sc.get("ext") and sc["i"] % 8 == 0:  # воспроизводимость: повторный расчёт даёт те же значения
            r2, t2, _ = AT.autotune(pr)
            same = ([(c.delay_ms, c.pol_deg, c.rot_deg, round(c.gain_db, 6)) for c in r.channels] == [(c.delay_ms, c.pol_deg, c.rot_deg, round(c.gain_db, 6)) for c in r2.channels]
                    and [c["bands"] for c in t["channels"]] == [c["bands"] for c in t2["channels"]])
            res["repro"] = bool(same)
        if sc.get("ext") and sc["i"] % 4 == 0:  # замыкание: «замеры после настройки» = прогноз → проверка обязана пройти
            from phasepilot.core.verify_tune import synth_after_measurements, verify_tune
            d = {"channels": [{"name": c.name, "delay_ms": c.delay_ms, "pol_deg": c.pol_deg, "rot_deg": c.rot_deg, "gain_db": c.gain_db} for c in r.channels], "tune": t}
            vt = verify_tune(pr, d, synth_after_measurements(pr, d, tempfile.mkdtemp()))
            res["verify_ok"] = bool(vt["ok"])
        res["ok"] = res.get("repro", True) and res.get("verify_ok", True) and (res["sum_max_db"] <= SUM_LIM or not res["coherent"]) and res["zone_max_db"] <= ZONE_LIM and res["headroom_db"] >= 0 and res["dsp_ok"]
    except Exception:
        res["error"] = traceback.format_exc()[-800:]
    if not res["ok"]:
        (Path(outdir) / "failures").mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "failures" / f"{sc['i']:04d}.json").write_text(json.dumps({"scenario": sc, "result": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    res["scenario"] = sc
    return res


def summarize(rows, out):
    ok = [r for r in rows if "sum_max_db" in r]
    L = [f"Сценариев: {len(rows)}, исключений: {len(rows) - len(ok)}, успешных: {sum(r['ok'] for r in rows)} ({100 * sum(r['ok'] for r in rows) / max(1, len(rows)):.1f}%)",
         "", "| метрика | среднее | медиана | σ | p95 | p99 | максимум |", "|---|---|---|---|---|---|---|"]
    for k in ("sum_max_db", "sum_rms_db", "zone_max_db", "max_boost_db", "n_warn"):
        v = np.array([r[k] for r in ok], float)
        L.append(f"| {k} | {v.mean():.2f} | {np.median(v):.2f} | {v.std():.2f} | {np.percentile(v, 95):.2f} | {np.percentile(v, 99):.2f} | {v.max():.2f} |")
    L.append(f"\nМин. запас до клипа: {min(r['headroom_db'] for r in ok):.2f} dB; доля каналов EQ в допуске: {np.mean([r['eq_in_tol'] for r in ok]):.3f}")
    L.append(f"Нарушений ограничений DSP (delay 0–15 ms, шаги, PEQ): {sum(not r['dsp_ok'] for r in ok)}")
    rp = [r["repro"] for r in ok if "repro" in r]
    vo = [r["verify_ok"] for r in ok if "verify_ok" in r]
    if rp:
        L.append(f"Воспроизводимость (повторный расчёт идентичен): {sum(rp)}/{len(rp)}")
    if vo:
        L.append(f"Замыкание «проверка после настройки» (синтетический замер = прогноз): {sum(vo)}/{len(vo)}")
    for lab, g in (("LR 24/48 на всех границах (сумма должна быть плоской)", [r for r in ok if r["coherent"]]),
                   ("есть Butterworth или LR12 (сумма неплоская по определению; критерий только спад, клип, DSP)", [r for r in ok if not r["coherent"]])):
        if g:
            v = np.array([r["sum_max_db"] for r in g])
            L.append(f"- {lab}: {len(g)} сц., успех {100 * np.mean([r['ok'] for r in g]):.0f}%, сумма max: среднее {v.mean():.2f}, p95 {np.percentile(v, 95):.2f}, максимум {v.max():.2f} dB")
    for key in ("preset",):
        for val in sorted({r['scenario'][key] for r in ok}):
            g = [r for r in ok if r['scenario'][key] == val]
            L.append(f"- {val}: {len(g)} сц., успех {100 * np.mean([r['ok'] for r in g]):.0f}%, сумма max среднее {np.mean([r['sum_max_db'] for r in g]):.2f} dB")
    bad = [r for r in rows if not r["ok"]]
    if bad:
        L.append("\nНеудачи: " + ", ".join(f"#{r['i']}" + (" (исключение)" if "error" in r else f" (сумма {r['sum_max_db']:.2f}, спад {r['zone_max_db']:.2f})") for r in bad))
    (Path(out) / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="mc")
    ap.add_argument("--extended", action="store_true", help="геометрия салона, моды саба, обрезка диапазона, пропуски, 1→2 выхода саба, DSP-ограничения, воспроизводимость, проверка после настройки")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    done = set()
    rp = Path(a.out) / "results.jsonl"
    rows = []
    if rp.exists():
        for ln in rp.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            rows.append(r)
            done.add(r["i"])
    todo = [(scenario(i, ext=a.extended), a.out) for i in range(a.start, a.start + a.n) if i not in done]
    with ProcessPoolExecutor(a.workers) as ex, open(rp, "a", encoding="utf-8") as fh:
        for r in ex.map(run_one, todo):
            rows.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    summarize(sorted(rows, key=lambda r: r["i"]), a.out)


if __name__ == "__main__":
    main()
