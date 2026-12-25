"""Проверка «прогноз против факта».

Пользователь вводит рассчитанные значения в DSP, снимает замеры заново (с теми же опорой времени и
положением микрофона) — функция сравнивает снятое с тем, что предсказывала программа:
  прогноз = базовый замер, пересчитанный в состояние DSP (задержка, полярность, rotation).
По каждому каналу определяются остаточная задержка, инверсия, ошибка фазы и АЧХ; затем сравнивается
итог по кроссоверам и сцене, и даются подсказки, что поправить.
"""
from __future__ import annotations

import numpy as np

from .dsp import state_phase
from .optimizer import Optimizer
from .rew_io import load_measurement, make_grid, to_grid
from .scene import level_diffs, scene_metrics

TOL_DELAY_MS = 0.1  # допуск остаточной задержки (≈ 5 шагов DSP по 0.02 ms)
TOL_PHASE_DEG = 15.0
TOL_MAG_DB = 2.0
COMMON_MODE_MS = 0.05  # общий сдвиг всех каналов больше этого считаем разной опорой времени


def _resid_stats(f, meas, pred, w, tmax=2.0e-3, step=2e-6):
    """Остаточная задержка (с), признак инверсии и ошибка фазы после их вычитания."""
    z = meas * np.conj(pred)
    zn = z / np.maximum(np.abs(z), 1e-30)
    wt = w * np.gradient(f)
    taus = np.arange(-tmax, tmax + step / 2, step)
    c = np.empty(len(taus), dtype=complex)
    for i in range(0, len(taus), 400):
        t = taus[i : i + 400]
        c[i : i + 400] = np.exp(2j * np.pi * np.outer(t, f)) @ (zn * wt)
    i = int(np.argmax(np.abs(c)))
    a = np.abs(c)
    tau = taus[i]
    if 0 < i < len(a) - 1:
        den = a[i - 1] - 2 * a[i] + a[i + 1]
        if den != 0:
            tau = taus[i] + 0.5 * (a[i - 1] - a[i + 1]) / den * step
    flip = bool(c[i].real < 0)
    # ошибка фазы после снятия задержки/инверсии/константы
    e = np.angle(zn * np.exp(2j * np.pi * f * tau) * (-1.0 if flip else 1.0))
    mean = np.angle(np.sum(wt * np.exp(1j * e)))
    e = np.angle(np.exp(1j * (e - mean)))
    rms = float(np.degrees(np.sqrt(np.sum(wt * e * e) / np.sum(wt))))
    return float(tau), flip, rms


def _sums(o, resp):
    out = {}
    for side in ("L", "R"):
        ks_all = [k for k in range(o.n) if o.chs[k].side in (side, "C")]
        ks = [k for k in ks_all if o.chs[k].driver != "rear_fill"] or ks_all
        if ks:
            out[side] = sum(resp[k] for k in ks)
    return out


def _pair_coh(o, resp):
    res = []
    for a, b, fc, idx, w in o.pairs:
        x, y = resp[a][idx], resp[b][idx]
        c = np.abs(x + y) ** 2 / (np.abs(x) + np.abs(y)) ** 2
        res.append((o.chs[a].name, o.chs[b].name, float(fc), float(np.sum(w * c) / w.sum())))
    return res


def verify_responses(project, base_responses, new_responses, applied) -> dict:
    """applied: список (delay_ms, pol_deg, rot_deg[, gain_db]) в порядке включённых каналов проекта."""
    o = Optimizer(project, base_responses)
    f, n = o.f, o.n
    if len(new_responses) != n or len(applied) != n:
        raise ValueError("Число новых замеров и настроек должно совпадать с числом каналов.")
    s = project.settings
    pred, meas, rows = [], [], []
    for k in range(n):
        d_ms, pol, rot = applied[k][:3]
        g_lin = 10 ** (((applied[k][3] if len(applied[k]) > 3 else 0.0) - getattr(o.chs[k], 'base_gain_db', 0.0)) / 20.0)
        phi_p = o.phi0[k] + state_phase(f, d_ms * 1e-3, 1 if pol else 0, rot, o.anchor[k], o.mode, o.rparams)
        pred.append(o.mag[k] * g_lin * np.exp(1j * phi_p))
        nr = new_responses[k]
        meas.append(nr.mag * np.exp(1j * nr.phi))
        # полоса сравнения: рабочая полоса канала, где прогноз и факт не слабее −20/−30 dB от пика
        lo, hi = project_band(o.chs[k])
        band = (f >= lo) & (f <= hi) & (o.mag[k] >= o.mag[k].max() * 0.1) & (nr.mag >= nr.mag.max() * 10 ** (-30 / 20))
        if band.sum() < 8:
            band = (f >= 60) & (f <= 8000)
        w = np.sqrt(o.mag[k] * nr.mag)[band]
        w = w / w.max()
        tau, flip, prms = _resid_stats(f[band], meas[k][band], pred[k][band], w)
        # оценка по времени прихода (избыточная фаза): независима от первой
        arr_p = o.arrival_predicted(k, d_ms, rot)
        arr_m = o.arrival_measured(k, nr)
        dl = 20 * np.log10(np.maximum(np.abs(meas[k][band]), 1e-12) / np.maximum(np.abs(pred[k][band]), 1e-12))
        lvl = float(np.median(dl))
        mrms = float(np.sqrt(np.average((dl - lvl) ** 2, weights=w)))
        rows.append({
            "name": o.chs[k].name, "delay_ms": float(d_ms), "pol_deg": int(pol), "rot_deg": float(rot),
            "resid_delay_ms": tau * 1e3, "flip": flip, "phase_rms_deg": prms,
            "arrival_pred_ms": arr_p * 1e3, "arrival_meas_ms": arr_m * 1e3,
            "level_offset_db": lvl, "mag_rms_db": mrms,
            "band": [float(f[band][0]), float(f[band][-1])],
        })

    # общий сдвиг (другая опора времени?) убираем медианой по каналам
    med = float(np.median([r["resid_delay_ms"] for r in rows]))
    common = abs(med) > COMMON_MODE_MS
    notes = []
    if common:
        notes.append(
            f"Все каналы сместились в среднем на {med:+.2f} ms — вероятно, другая опора времени или другой "
            "loopback-интервал. Ниже остаточные задержки приведены относительно этого общего сдвига."
        )
    for r in rows:
        r["resid_rel_ms"] = r["resid_delay_ms"] - (med if common else 0.0)
        r["arr_err_ms"] = r["arrival_meas_ms"] - r["arrival_pred_ms"] - (
            float(np.median([x["arrival_meas_ms"] - x["arrival_pred_ms"] for x in rows])) if common else 0.0)
        issues = []
        if r["flip"]:
            issues.append("полярность инвертирована относительно прогноза (проверьте 0°/180° и подключение)")
        if abs(r["resid_rel_ms"]) > TOL_DELAY_MS:
            issues.append(f"задержка отличается от прогноза на {r['resid_rel_ms']:+.2f} ms "
                          f"(исправьте значение в DSP на {-r['resid_rel_ms']:+.2f} ms от текущего)")
        if r["phase_rms_deg"] > TOL_PHASE_DEG:
            hint = " Возможно, модель phase rotation неточна — выполните калибровку rotation." if r["rot_deg"] else ""
            issues.append(f"фаза отличается от прогноза (СКО {r['phase_rms_deg']:.0f}°).{hint}")
        if r["mag_rms_db"] > TOL_MAG_DB:
            issues.append(f"АЧХ отличается от прогноза (СКО {r['mag_rms_db']:.1f} dB): проверьте фильтры и gain")
        r["issues"] = issues
        r["ok"] = not issues

    # итог по кроссоверам и сцене: прогноз против факта
    cp, cm = _pair_coh(o, pred), _pair_coh(o, meas)
    pairs = [{"a": a, "b": b, "fc": fc, "predicted": p, "measured": m}
             for (a, b, fc, p), (_, _, _, m) in zip(cp, cm)]
    sp, sm = _sums(o, pred), _sums(o, meas)
    scene = {}
    if "L" in sp and "R" in sp:
        scene = {
            "predicted": scene_metrics(f, sp["L"], sp["R"], sp["L"], sp["R"]),
            "measured": scene_metrics(f, sm["L"], sm["R"], sm["L"], sm["R"]),
        }
        # в обоих блоках «before»=«after», оставляем только нужные поля
        for key in ("predicted", "measured"):
            scene[key] = {"itd_ms": scene[key]["itd_after_ms"],
                          "bands": [{"lo": b["lo"], "hi": b["hi"], "ild": b["ild_after"], "coh": b["coh_after"]}
                                    for b in scene[key]["bands"]]}
        names = [c.name for c in o.chs]
        scene["levels"] = level_diffs(f, dict(zip(names, meas)), [(a, b) for a, b, _ in o.mirror_pairs], o.chs)
    lr = []
    for kl, kr, _ in o.mirror_pairs:
        lr.append({
            "left": o.chs[kl].name, "right": o.chs[kr].name,
            "predicted_ms": rows[kr]["arrival_pred_ms"] - rows[kl]["arrival_pred_ms"],
            "measured_ms": rows[kr]["arrival_meas_ms"] - rows[kl]["arrival_meas_ms"],
        })
    ok = all(r["ok"] for r in rows)
    if ok:
        notes.append("Замеры совпали с прогнозом в пределах допусков.")
    return {"channels": rows, "pairs": pairs, "scene": scene, "lr": lr, "notes": notes,
            "common_shift_ms": med, "ok": ok}


def project_band(ch):
    lo, hi = ch.passband(60.0, 8000.0)
    if hi <= lo * 1.2:
        lo, hi = 60.0, 8000.0
    return lo, hi


def verify(project, applied, new_specs, progress=None) -> dict:
    """new_specs: [(путь, номер_измерения), …] для включённых каналов; базовые файлы — из проекта."""
    from .optimizer import load_responses

    grid = make_grid(ppo=project.settings.grid_ppo)
    base = load_responses(project, progress)
    chs = [c for c in project.channels if c.enabled]
    if len(new_specs) != len(chs):
        raise ValueError("Для каждого канала нужен новый замер.")
    new = []
    for c, (path, idx) in zip(chs, new_specs):
        if not path:
            raise ValueError(f"Канал «{c.name}»: не выбран новый замер.")
        try:
            new.append(to_grid(load_measurement(path, idx), grid))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Канал «{c.name}»: {e}") from e
    return verify_responses(project, base, new, applied)
