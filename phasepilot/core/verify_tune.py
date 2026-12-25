"""Проверка после настройки (версия 1.0): новые замеры излучателей, снятые с введёнными в DSP настройками, сравниваются с прогнозом.

Прогноз нового замера = исходный замер «без фильтров» × цифровые HPF/LPF × PEQ × gain (с учётом gain при исходном замере) ×
задержка. Сравниваются: АЧХ (после снятия среднего уровня), ошибка уровня (gain), время прихода (по фазе) и доля полосы в допуске.
Фаза Phase Rotation не сравнивается напрямую (её правит отдельная калибровка модели); время прихода — независимая оценка.
Нет ложной уверенности: при плохом SNR канал помечается «ненадёжно».
"""
from __future__ import annotations

import numpy as np

from .autoeq import smooth_freq_dependent
from .dsp import filter_response, rotation_phase
from .model import FilterSpec
from .peq import Band, chain_response
from .verify import _resid_stats
from .rew_io import estimate_snr_db, load_measurement, make_grid, scale_level, to_grid

TOL_DB = 1.5  # допуск совпадения АЧХ с прогнозом
LEVEL_TOL_DB = 1.0
ARRIVAL_TOL_MS = 0.05
PHASE_TOL_DEG = 25.0


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def predict_new(base, ch_tune: dict, res_ch: dict, ch, fs: float = 48000.0, q_type: str = "rbj"):
    """Комплексный прогноз нового замера канала на сетке base.f (без фазы rotation)."""
    f = base.f
    h = base.mag * np.exp(1j * base.phi)
    for key, hp in (("hp", True), ("lp", False)):
        sp = ch_tune.get(key)
        if sp:
            h = h * filter_response(f, sp["kind"], sp["slope"], sp["freq"], hp)
    bands = [Band(b["kind"], b["freq"], b["gain_db"], b["q"]) for b in ch_tune.get("bands", [])]
    if bands:
        h = h * chain_response(bands, f, fs, q_type)
    h = h * 10 ** ((float(res_ch.get("gain_db", 0.0)) - float(getattr(ch, "base_gain_db", 0.0))) / 20.0)
    h = h * np.exp(-2j * np.pi * f * (float(res_ch.get("delay_ms", 0.0)) - float(getattr(ch, "base_delay_ms", 0.0))) * 1e-3)
    if int(res_ch.get("pol_deg", 0)) != int(getattr(ch, "base_pol", 0)):
        h = -h
    return h


def verify_tune(project, result: dict, new_specs, progress=None) -> dict:
    """result — словарь, который вернул движок после автонастройки (`channels` + `tune`); new_specs — [(файл, индекс)] по включённым каналам."""
    from .optimizer import load_responses

    chs = [c for c in project.channels if c.enabled]
    if len(new_specs) != len(chs):
        raise ValueError("Для каждого излучателя нужен новый замер.")
    tune_ch = {c["name"]: c for c in result["tune"]["channels"]}
    res_ch = {c["name"]: c for c in result["channels"]}
    grid = make_grid(ppo=project.settings.grid_ppo)
    base_all = load_responses(project)
    rows = []
    for k, (c, (path, idx)) in enumerate(zip(chs, new_specs)):
        if not path:
            raise ValueError(f"Излучатель «{c.name}»: не выбран новый замер.")
        if c.name not in tune_ch or c.name not in res_ch:
            raise ValueError(f"Излучатель «{c.name}» отсутствует в результате расчёта — выполните автонастройку заново.")
        try:
            new = to_grid(load_measurement(path, idx), grid)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Излучатель «{c.name}»: {e}") from e
        base = base_all[k]
        # исходный замер уже масштабирован под число выходов (use/meas); новый снят с тем же числом выходов, что и исходный
        base_raw = scale_level(base, -c.level_offset_db()) if c.level_offset_db() else base
        pred = predict_new(base_raw, tune_ch[c.name], res_ch[c.name], c)
        f = base.f
        pm, mm = smooth_freq_dependent(f, _db(pred)), smooth_freq_dependent(f, _db(new.mag))
        d = mm - pm
        band = (f >= 40) & (f <= 16000) & (pm >= pm.max() - 30.0) & (mm >= mm.max() - 30.0)
        if band.sum() < 8:
            band = (f >= 60) & (f <= 8000)
        lvl = float(np.median(d[band]))
        dd = d[band] - lvl
        snr = float(estimate_snr_db(_db(new.mag)))
        # время прихода и полярность — по остаточной фазе в рабочей полосе (с учётом модели phase rotation); не зависит от оценки «bulk delay»
        rot = float(res_ch[c.name].get("rot_deg", 0.0))
        pred_c = pred * np.exp(1j * rotation_phase(f, rot, 1000.0, "a10d", project.settings.rot_params)) if rot else pred
        w = np.sqrt(np.abs(pred_c) * new.mag)[band]
        w = w / max(float(w.max()), 1e-30)
        tau, flip, prms = _resid_stats(f[band], (new.mag * np.exp(1j * new.phi))[band], pred_c[band], w)
        arr_err = tau * 1e3
        reliable = bool(snr >= 20.0 and band.sum() >= 8)
        ok = bool(np.abs(dd).max() <= TOL_DB and abs(lvl) <= LEVEL_TOL_DB and abs(arr_err) <= ARRIVAL_TOL_MS and not flip and prms <= PHASE_TOL_DEG)
        advice = []
        if abs(lvl) > LEVEL_TOL_DB:
            advice.append(f"уровень отличается от прогноза на {lvl:+.1f} dB — проверьте gain канала и усиление при замере")
        if abs(arr_err) > ARRIVAL_TOL_MS:
            advice.append(f"время прихода отличается на {arr_err:+.2f} ms — проверьте delay и loopback")
        if np.abs(dd).max() > TOL_DB:
            fw = f[band][int(np.argmax(np.abs(dd)))]
            advice.append(f"АЧХ расходится с прогнозом до {np.abs(dd).max():.1f} dB (около {fw:.0f} Hz) — проверьте PEQ и фильтры")
        if flip:
            advice.append("полярность канала противоположна прогнозу — проверьте polarity (0°/180°) и подключение")
        if prms > PHASE_TOL_DEG and not flip:
            advice.append(f"фаза расходится с прогнозом (rms {prms:.0f}°) — проверьте phase rotation и фильтры")
        if not reliable:
            advice.append("замер шумный: вывод ненадёжен, повторите с большим уровнем сигнала")
        rows.append({"name": c.name, "level_err_db": lvl, "rms_db": float(np.sqrt(np.mean(dd ** 2))), "max_db": float(np.abs(dd).max()),
                     "arrival_err_ms": arr_err, "polarity_flipped": bool(flip), "phase_rms_deg": float(prms), "snr_db": snr,
                     "reliable": reliable, "ok": ok, "advice": advice})
        if progress:
            progress(f"Проверен: {c.name}", (k + 1) / len(chs))
    return {"channels": rows, "ok": all(r["ok"] for r in rows), "n_bad": sum(not r["ok"] for r in rows),
            "tol": {"curve_db": TOL_DB, "level_db": LEVEL_TOL_DB, "arrival_ms": ARRIVAL_TOL_MS}}


def synth_after_measurements(project, result: dict, out_dir: str):
    """Синтетические «замеры после настройки» = прогноз по введённым значениям (для самопроверки и Monte-Carlo)."""
    from pathlib import Path

    from .demo import write_rew_txt
    from .optimizer import load_responses

    chs = [c for c in project.channels if c.enabled]
    base = load_responses(project)
    grid = make_grid(ppo=project.settings.grid_ppo)
    tune = {c["name"]: c for c in result["tune"]["channels"]}
    res = {c["name"]: c for c in result["channels"]}
    specs = []
    for k, c in enumerate(chs):
        b = scale_level(base[k], -c.level_offset_db()) if c.level_offset_db() else base[k]
        h = predict_new(b, tune[c.name], res[c.name], c)
        rot = float(res[c.name].get("rot_deg", 0.0))
        if rot:
            h = h * np.exp(1j * rotation_phase(grid, rot, 1000.0, "a10d", project.settings.rot_params))
        p = str(Path(out_dir) / f"after_{k}.txt")
        write_rew_txt(p, grid, h, c.name)
        specs.append((p, -1))
    return specs
