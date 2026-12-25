"""Калибровка модели phase rotation по замерам одного и того же излучателя при разных углах.

Исходные данные: замер при 0° (опорный) и замеры при других углах rotation. Отношение H(a)/H(0)
должно быть чистым all-pass (амплитуда не меняется), а его фаза зависит только от DSP, а не от
динамика и салона. По фазе подбираются F0, T, Q модели a10d (см. dsp.rotation_phase).
"""
from __future__ import annotations

import numpy as np

from .dsp import A10D_F0, A10D_Q, A10D_T, rotation_phase
from .rew_io import load_measurement, make_grid, to_grid

BOUNDS = {"F0": (5000.0, 60000.0), "T": (20.0, 80.0), "Q": (0.3, 3.0)}


def _unpack(p):
    return float(np.exp(p[0])), float(p[1]), float(np.exp(p[2]))


def _clip(p):
    lo = [np.log(BOUNDS["F0"][0]), BOUNDS["T"][0], np.log(BOUNDS["Q"][0])]
    hi = [np.log(BOUNDS["F0"][1]), BOUNDS["T"][1], np.log(BOUNDS["Q"][1])]
    return np.clip(p, lo, hi)


def fit_rotation(f, obs, angles, weights, start=None):
    """obs[i] — комплексное отношение H(a_i)/H(0) на сетке f; weights[i] — веса по частоте.

    Возвращает (F0, T, Q), оценки СКО параметров, СКО фазы в градусах по углам.
    """
    angles = [float(a) for a in angles]

    def resid(p):
        prm = _unpack(p)
        out = []
        for o, a, w in zip(obs, angles, weights):
            m = rotation_phase(f, a, 0.0, "a10d", prm)
            out.append(w * np.angle(o * np.exp(-1j * m)))
        return np.concatenate(out)

    def jac(p, r0):
        J = np.empty((len(r0), 3))
        for i in range(3):
            d = np.zeros(3)
            d[i] = 1e-4
            J[:, i] = (resid(_clip(p + d)) - r0) / 1e-4
        return J

    def lm(p):
        p = _clip(np.asarray(p, float))
        r = resid(p)
        c = float(r @ r)
        lam = 1e-2
        for _ in range(80):
            J = jac(p, r)
            A, g = J.T @ J, J.T @ r
            moved = False
            for _ in range(12):
                try:
                    dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                pn = _clip(p + dp)
                rn = resid(pn)
                cn = float(rn @ rn)
                if cn < c:
                    p, r, c, lam, moved = pn, rn, cn, lam * 0.3, True
                    break
                lam *= 10
            if not moved or np.max(np.abs(dp)) < 1e-7:
                break
        return p, c

    p0 = np.array([np.log(A10D_F0), A10D_T, np.log(A10D_Q)]) if start is None else np.asarray(start, float)
    starts = [p0] + [p0 + np.array(d) for d in ((-0.7, -8, 0.0), (0.7, 8, 0.0), (0.0, 0, 0.4), (-1.5, 0, -0.4))]
    best = min((lm(s) for s in starts), key=lambda x: x[1])
    p, c = best
    r = resid(p)
    n = len(r)
    sd = [float("nan")] * 3
    try:
        J = jac(p, r)
        cov = np.linalg.inv(J.T @ J) * (c / max(n - 3, 1))
        s = np.sqrt(np.maximum(np.diag(cov), 0.0))
        F0, T, Q = _unpack(p)
        sd = [float(F0 * s[0]), float(s[1]), float(Q * s[2])]
    except np.linalg.LinAlgError:
        pass
    prm = _unpack(p)
    rms = []
    for o, a, w in zip(obs, angles, weights):
        e = np.angle(o * np.exp(-1j * rotation_phase(f, a, 0.0, "a10d", prm)))
        rms.append(float(np.degrees(np.sqrt(np.sum(w * e * e) / np.sum(w)))))
    return prm, sd, rms


def calibrate(entries, ppo=96, progress=None) -> dict:
    """entries: [{'file','index','angle'}, …]. Опорный — первый с углом 0° (или 360°)."""
    if len(entries) < 3:
        raise ValueError("Для калибровки нужны замер при 0° и минимум два замера при других углах.")
    ref_i = next((i for i, e in enumerate(entries) if float(e["angle"]) % 360.0 == 0.0), None)
    if ref_i is None:
        raise ValueError("Среди замеров нет опорного — с углом 0° (или 360°).")
    grid = make_grid(20.0, 20000.0, ppo)
    resp = []
    for i, e in enumerate(entries):
        resp.append(to_grid(load_measurement(e["file"], int(e.get("index", -1))), grid))
        if progress:
            progress(f"Загружен замер {i + 1} из {len(entries)}", 0.5 * (i + 1) / len(entries))
    ref = resp[ref_i]
    H0 = ref.mag * np.exp(1j * ref.phi)
    obs, wts, angs, mag_dev, bands = [], [], [], [], []
    for i, (e, r) in enumerate(zip(entries, resp)):
        a = float(e["angle"]) % 360.0
        if i == ref_i or a == 0.0:
            continue
        ok = (r.mag >= r.mag.max() * 0.1) & (ref.mag >= ref.mag.max() * 0.1) & (grid >= 30.0)
        if ok.sum() < 20:
            raise ValueError(f"Замер {i + 1}: слишком узкая полоса с достаточным уровнем для калибровки.")
        ratio = r.mag * np.exp(1j * r.phi) / H0
        w = np.where(ok, np.sqrt(r.mag * ref.mag) / np.sqrt(r.mag.max() * ref.mag.max()), 0.0)
        obs.append(np.where(ok, ratio, 1.0))
        wts.append(w)
        angs.append(a)
        idx = np.where(ok)[0]
        bands.append((float(grid[idx[0]]), float(grid[idx[-1]])))
        mag_dev.append(float(np.percentile(np.abs(20 * np.log10(np.abs(ratio[ok]))), 95)))  # края полосы шумят
    if progress:
        progress("Подбор параметров модели…", 0.6)
    (F0, T, Q), sd, rms = fit_rotation(grid, obs, angs, wts)
    dflt = []
    for o, a, w in zip(obs, angs, wts):
        e = np.angle(o * np.exp(-1j * rotation_phase(grid, a, 0.0, "a10d", None)))
        dflt.append(float(np.degrees(np.sqrt(np.sum(w * e * e) / np.sum(w)))))
    warnings = []
    if sd[0] == sd[0] and sd[0] > 0.25 * F0:
        warnings.append("Частота F0 определена неуверенно (слишком узкая полоса замеров). "
                        "Параметры лучше не применять — оставьте модель по умолчанию.")
    if max(mag_dev) > 1.0:
        warnings.append(f"Амплитуда при вращении изменилась до {max(mag_dev):.1f} dB — rotation должен менять только фазу. "
                        "Проверьте, что уровень и фильтры в замерах одинаковы.")
    if len(angs) < 4:
        warnings.append("Мало углов: надёжнее брать 8–12 точек от 0° до 324°.")
    improved = float(np.mean(dflt)) - float(np.mean(rms))
    return {
        "params": [F0, T, Q], "sd": sd,
        "default_params": [A10D_F0, A10D_T, A10D_Q],
        "angles": angs, "rms_fit_deg": rms, "rms_default_deg": dflt,
        "mean_fit_deg": float(np.mean(rms)), "mean_default_deg": float(np.mean(dflt)),
        "improvement_deg": improved,
        "mag_dev_db": float(max(mag_dev)),
        "band": [float(min(b[0] for b in bands)), float(max(b[1] for b in bands))],
        "warnings": warnings,
        "apply": bool(improved > 1.0 and not warnings),
    }
