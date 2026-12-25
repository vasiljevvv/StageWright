"""Автонастройка v1.0: сырые замеры (свип + MMM) → цифровые кроссоверы → авто-EQ → согласование → gain → защита от клипа.

Порядок (каждый шаг использует результат предыдущего):
  1. загрузка свипа (комплексный) и MMM (амплитуда) БЕЗ фильтров DSP; целевая кривая;
  2. цифровые кроссоверы по желаемому акустическому срезу с учётом естественных спадов (xover.design_crossovers);
  3. авто-EQ по MMM (autoeq.design): форма канала = цель × желаемый акустический срез, уровень свободен;
  4. кроссоверы и EQ накладываются виртуально на свип и MMM; существующий оптимизатор подбирает задержки/полярность/rotation;
  5. gain: сумма каналов → целевая кривая (самый тихий излучатель задаёт уровень), затем повторное согласование;
  6. защита от клипа: общий сдвиг gain, чтобы gain + ‖h‖₁ цепочки (EQ × кроссовер × rotation) ≤ −margin у каждого канала.
"""
from __future__ import annotations

import copy

import numpy as np

from .autoeq import EqPolicy, boost_limit_curve, chain_l1_db, chain_peak_db, clip_guard, design, fine_grid, smooth_freq_dependent
from .dsp import filter_response, rotation_phase
from .levels import read_target, target_on_grid
from .model import FilterSpec, Project
from .optimizer import apply_virtual_filters, finalize_levels, optimize, prepare_levels
from .peq import Band, DspLimits, chain_response
from .rew_io import GridResponse, load_measurement, make_grid, scale_level, to_grid, to_grid_mag
from .xover import desired_db, design_crossovers, smooth_db

DISP_N = 220


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def apply_h(r: GridResponse, H) -> GridResponse:
    """Накладывает минимально-фазовый комплексный отклик H (EQ) на GridResponse: амплитуда, фаза и min-phase часть."""
    ang = np.unwrap(np.angle(H))
    return GridResponse(r.f, r.mag * np.abs(H), r.phi + ang, r.bulk_delay_s, None if r.phimin is None else r.phimin + ang,
                        getattr(r, "meta", None), getattr(r, "ext", None))


def _spec_dict(sp: FilterSpec):
    return {"kind": sp.kind, "freq": float(sp.freq), "slope": int(sp.slope)} if sp.active else None


def _disp(fd, f, y):
    return [round(float(v), 2) for v in np.interp(np.log(fd), np.log(f), y)]


def _xo_sos(spec: FilterSpec, highpass: bool, fs: float):
    """Цифровая реализация кроссовера (билинейное преобразование с предыскажением): sos-секции scipy."""
    from scipy import signal as sg

    n = max(1, int(round(spec.slope / 6.0)))
    fc = min(float(spec.freq), fs * 0.45)
    btype = "highpass" if highpass else "lowpass"
    if spec.kind == "butterworth":
        return sg.butter(n, fc, btype, fs=fs, output="sos")
    if spec.kind == "linkwitz_riley":
        sos = sg.butter(max(1, n // 2), fc, btype, fs=fs, output="sos")
        return np.vstack([sos, sos])
    if spec.kind == "bessel":
        return sg.bessel(n, fc, btype, fs=fs, output="sos", norm="mag")
    raise ValueError(spec.kind)


def chain_l1_time_db(bands, lim: DspLimits, hp: FilterSpec, lp: FilterSpec, rot_deg: float, rot_params=None, rot_mode="a10d",
                     n: int = 1 << 16) -> float:
    """Норма L1 импульсной характеристики ВСЕЙ цепочки канала во временной области: кроссоверы (цифровые, билинейные) → PEQ →
    phase rotation (all-pass 2-го порядка A10D). Точная граница: max|y| ≤ ‖h‖₁·max|x| (клип невозможен при gain + L1 ≤ −margin).
    Задержка и полярность на норму не влияют."""
    from scipy import signal as sg

    from .dsp import A10D_F0, A10D_Q, A10D_T
    from .peq import biquad_coeffs, q_to_rbj

    secs = []
    for spec, hpf in ((hp, True), (lp, False)):
        if spec.active:
            secs.append(_xo_sos(spec, hpf, lim.fs))
    for b in bands:
        q = q_to_rbj(b.q, b.gain_db, lim.q_type) if b.kind == "peak" else b.q
        b0, b1, b2, a1, a2 = biquad_coeffs(b.kind, b.freq, b.gain_db if b.kind != "allpass" else 0.0, q, lim.fs)
        secs.append(np.array([[b0, b1, b2, 1.0, a1, a2]]))
    a = float(rot_deg) % 360.0
    if rot_mode == "a10d" and a > 0.0:
        F0, T, Q = (A10D_F0, A10D_T, A10D_Q) if rot_params is None else rot_params
        f0 = F0 * 2.0 ** (-a / T)
        b0, b1, b2, a1, a2 = biquad_coeffs("allpass", min(f0, lim.fs * 0.49), 0.0, Q, lim.fs)
        secs.append(np.array([[b0, b1, b2, 1.0, a1, a2]]))
    if not secs:
        return 0.0
    x = np.zeros(n)
    x[0] = 1.0
    h = sg.sosfilt(np.vstack(secs), x)
    return float(20.0 * np.log10(max(float(np.sum(np.abs(h))), 1e-12)))


def _front_sums(result, chs, mmm_eq, g_rel, f, extra=None):
    """Сумма фронтальных каналов каждой стороны (L/R; общий канал C — в обеих): АМПЛИТУДА каналов по MMM (усреднение по позициям),
    ФАЗА по свипу после согласования. Это оценка среднего по местам прослушивания, в отличие от суммы свипа в одной точке."""
    out = {}
    for side in ("L", "R"):
        idx = [k for k, c in enumerate(chs) if c.driver != "rear_fill" and c.side in (side, "C")]
        if not idx:
            continue
        H = []
        for k in idx:
            r = np.asarray(result.resp_after[chs[k].name])
            mag = np.abs(r) if mmm_eq[k] is None else mmm_eq[k].mag * 10 ** (g_rel[k] / 20.0)
            ph = np.angle(r) if extra is None or extra[k] is None else np.angle(r * extra[k])
            H.append(mag * np.exp(1j * ph))
        H = np.array(H)
        tot = H.sum(axis=0)
        pw = (np.abs(H) ** 2).sum(axis=0)
        out[side] = {"idx": idx, "H": H, "sum_db": _db(tot), "coh_loss_db": 10 * np.log10(np.maximum(pw, 1e-20)) - 2 * _db(tot)}
    return out


def _dev(f, sums, t_db):
    """Отклонение суммы от цели (dB, уровень свободен) в 30…16000 Гц на частотно-сглаженных кривых."""
    m = (f >= 30) & (f <= 16000)
    res = {}
    for side, d in sums.items():
        y = smooth_freq_dependent(f, d["sum_db"]) - t_db
        y = y - float(np.mean(y[m]))
        res[side] = y
    return res, m


def _metric(f, sums, t_db):
    dev, m = _dev(f, sums, t_db)
    mx = max(float(np.abs(v[m]).max()) for v in dev.values()) if dev else 0.0
    rms = float(np.sqrt(np.mean([np.mean(v[m] ** 2) for v in dev.values()]))) if dev else 0.0
    return mx, rms


AP_Q = (0.5, 0.71, 1.0, 1.5, 2.0)


def _allpass_refine(chs, result, mmm_eq, g_rel, grid, t_db, lim, s, used):
    """Необязательная доводка фазы в области кроссоверов all-pass фильтрами (RBJ). Для каждого канала перебираются f0 в пределах ±1/2 окт. вокруг его
    цифровых срезов и Q; принимается фильтр, который уменьшает rms отклонения суммы от цели (30 Гц – 16 кГц) не менее чем на 3%.
    Всё считается по тем же суммам (амплитуда MMM, фаза свипа). Возвращает ({k: [Band…]}, суммы, метрика до/после)."""
    from .peq import Band, quantize_band

    extra = [None] * len(chs)
    found = {k: [] for k in range(len(chs))}
    sums = _front_sums(result, chs, mmm_eq, g_rel, grid, extra)
    base_mx, base_rms = _metric(grid, sums, t_db)
    cur_rms = base_rms
    free = {k: min(int(s.allpass_max), max(0, lim.bands - used[k])) for k in range(len(chs))}
    for _round in range(int(s.allpass_max)):
        improved = False
        for k, c in enumerate(chs):
            if len(found[k]) >= free[k] or c.driver == "rear_fill":
                continue
            fx = [sp.freq for sp in (c.hp, c.lp) if sp.active]
            if not fx:
                continue
            best = None
            for f0c in fx:
                for f0 in np.geomspace(f0c / 1.41, min(f0c * 1.41, lim.fs * 0.45), 9):
                    for q in AP_Q:
                        b = quantize_band(Band("allpass", float(f0), 0.0, q), lim)
                        Hap = chain_response([b], grid, lim.fs, lim.q_type)
                        trial = list(extra)
                        trial[k] = Hap if extra[k] is None else extra[k] * Hap
                        mx, rms = _metric(grid, _front_sums(result, chs, mmm_eq, g_rel, grid, trial), t_db)
                        if rms < cur_rms * 0.97 and (best is None or rms < best[0]):
                            best = (rms, b, trial[k])
            if best is not None:
                cur_rms, b, ex = best
                extra[k] = ex
                found[k].append(b)
                improved = True
        if not improved:
            break
    sums2 = _front_sums(result, chs, mmm_eq, g_rel, grid, extra)
    return found, sums2, (base_mx, base_rms), _metric(grid, sums2, t_db)


def autotune(project: Project, progress=None):
    s = project.settings
    prog = progress or (lambda *a, **k: None)
    proj = copy.deepcopy(project)
    chs = [c for c in proj.channels if c.enabled]
    if not chs:
        raise ValueError("Нет включённых каналов.")
    grid = make_grid(ppo=s.grid_ppo)
    lim = DspLimits.from_settings(s)
    pol = EqPolicy(t60_max_s=s.eq_t60_max_s, power_budget_db=s.eq_power_budget_db, exc_budget_db=s.eq_exc_budget_db)
    target = read_target(s.target_file) if s.target_file else None
    t_db = target_on_grid(grid, target)
    warns: list = []

    # 1. загрузка (сырые замеры)
    raw, mmm = [], []
    for i, c in enumerate(chs):
        if not c.file:
            raise ValueError(f"Канал «{c.name}»: не выбран файл свипа.")
        try:
            off = c.level_offset_db()
            raw.append(scale_level(to_grid(load_measurement(c.file, c.meas_index), grid), off))
            mmm.append(scale_level(to_grid_mag(load_measurement(c.mmm_file, c.mmm_index, need_phase=False), grid), off) if c.mmm_file else None)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Канал «{c.name}»: {e}") from e
        if abs(off) > 0.01:
            warns.append(f"«{c.name}»: замер с {c.meas_ch} кан., в работе {c.use_ch} кан. — к уровню добавлено {off:+.1f} dB "
                         "(когерентное сложение выходов); gain рассчитан для рабочего режима.")
        prog(f"Загружены замеры: {c.name}", 0.03 * (i + 1) / len(chs))
        if not c.mmm_file:
            warns.append(f"«{c.name}»: нет замера MMM — эквализация по замеру в одной точке (интерференционные провалы и пики места "
                         "прослушивания попадут в фильтры, см. Toole). Добавьте MMM.")

    # 2. цифровые кроссоверы и исходные данные для EQ (один раз)
    K = len(chs)
    nat_sm, dig_db, want0, wgt, bl_k, wlev = [], [], [], [], [], []
    xo_info = []
    # левый и правый излучатели одного типа с одинаковым желаемым срезом получают ОДИНАКОВЫЕ цифровые кроссоверы:
    # подбор идёт по усреднённой (по мощности) АЧХ группы, а не по шуму каждого замера
    def _key(c):
        return (c.driver, c.xo_hp.kind, c.xo_hp.freq, c.xo_hp.slope, c.xo_lp.kind, c.xo_lp.freq, c.xo_lp.slope)

    base_mag = [(m if m is not None else r).mag for r, m in zip(raw, mmm)]
    grp_mag = []
    for c in chs:
        mem = [base_mag[j] ** 2 for j, cj in enumerate(chs) if _key(cj) == _key(c)]
        grp_mag.append(np.sqrt(np.mean(mem, axis=0)))
    for i, (c, r, m) in enumerate(zip(chs, raw, mmm)):
        prog(f"Цифровые кроссоверы: {c.name}", 0.03 + 0.07 * i / K)
        base = m if m is not None else r
        nat_sm.append(smooth_freq_dependent(grid, _db(base.mag)))
        xo = {"notes": [], "rms_hp": None, "rms_lp": None, "base_hp": None, "base_lp": None}
        if s.auto_xo and (c.xo_hp.active or c.xo_lp.active):
            xo = design_crossovers(grid, smooth_db(grid, grp_mag[i], 2.0), t_db, c, s)
            c.hp, c.lp = xo["hp"], xo["lp"]
        elif c.xo_hp.active or c.xo_lp.active:  # авто-подбор выключен: желаемый срез реализуется цифровым фильтром как есть
            c.hp, c.lp = FilterSpec(c.xo_hp.kind, c.xo_hp.freq, c.xo_hp.slope), FilterSpec(c.xo_lp.kind, c.xo_lp.freq, c.xo_lp.slope)
        warns.extend(f"«{c.name}»: {n}" for n in xo.get("notes", []))
        xo_info.append(xo)
        c.bypass = True
        dig_db.append(desired_db(grid, c.hp, c.lp))
        des = desired_db(grid, c.xo_hp, c.xo_lp)
        want0.append(t_db + des)
        pw = 10 ** (des / 10)
        w_i = np.clip((pw - 0.1) / 0.4, 0.0, 1.0)
        wlev.append(w_i * ((grid >= lim.f_min * 1.25) & (grid <= min(lim.f_max, 18000.0))))
        # зона ±1 октава от каждой желаемой частоты среза: спад должен совпасть с желаемым (до −36 dB), а не только полоса до −10 dB
        for xs in (c.xo_hp, c.xo_lp):
            if xs.active and xs.freq > 0:
                w_i = np.maximum(w_i, ((grid >= xs.freq / 2.0) & (grid <= xs.freq * 2.0) & (des > -36.0)).astype(float))
        wgt.append(w_i * ((grid >= lim.f_min * 1.25) & (grid <= min(lim.f_max, 18000.0))))
        bl_k.append(boost_limit_curve(grid, s.eq_max_boost_db, c.xo_hp.freq if c.xo_hp.active else 0.0,
                                      c.xo_lp.freq if c.xo_lp.active else 0.0))

    def run_eq(wants, frac0, frac1):
        bands_k, infos, sweeps, mmm_eq, eq_dbs = [], [], [], [], []
        for i, c in enumerate(chs):
            prog(f"Эквализация: {c.name}", frac0 + (frac1 - frac0) * i / K)
            bands, info = [], None
            if s.auto_eq:
                bands, info = design(grid, nat_sm[i] + dig_db[i], wants[i], wgt[i], lim, s.eq_mode, s.eq_max_boost_db, bl_k[i],
                                     s.eq_tol_db, xo_db=dig_db[i], policy=pol, level_weight=wlev[i])
            H = chain_response(bands, grid, lim.fs, lim.q_type) if bands else np.ones_like(grid, dtype=complex)
            bands_k.append(bands)
            infos.append(info)
            eq_dbs.append(_db(H))
            sweeps.append(apply_h(apply_virtual_filters(raw[i], c), H))
            mmm_eq.append(None if mmm[i] is None else apply_h(apply_virtual_filters(mmm[i], c), H))
        return bands_k, infos, eq_dbs, sweeps, mmm_eq

    def align(sweeps, mmm_eq, frac0):
        proj.settings.auto_gain = True
        responses, gains = prepare_levels(proj, sweeps, lambda m, fr=0.0: prog(m, frac0 + 0.1 * fr), mmm_grid=mmm_eq)
        res = optimize(proj, responses, lambda m, fr=0.0: prog(m, frac0 + 0.1 * fr), gains)
        if gains:
            fin = finalize_levels(proj, responses, gains, res)
            if fin is not None:
                res = optimize(proj, fin[0], lambda m, fr=0.0: prog(m, frac0 + 0.1 * fr), fin[1])
                gains = fin[1]
            else:
                res.gains = gains
        return res, gains

    # 3. EQ по каналам → согласование → (замкнутый контур) уточнение EQ по реальной сумме
    wants = [w.copy() for w in want0]
    best = None
    n_pass = 1 + max(0, int(s.eq_refine)) if s.auto_eq else 1
    for it in range(n_pass):
        f0 = 0.10 + 0.40 * it / n_pass
        bands_k, infos, eq_dbs, sweeps, mmm_eq = run_eq(wants, f0, f0 + 0.2)
        prog("Согласование по времени и фазе" + (f" (проход {it + 1})" if n_pass > 1 else ""), f0 + 0.2)
        result, gains = align(sweeps, mmm_eq, f0 + 0.2)
        g_rel = gains["_g_rel"] if gains else [0.0] * K
        sums = _front_sums(result, chs, mmm_eq, g_rel, grid)
        mx, rms = _metric(grid, sums, t_db)
        prog(f"Сумма каналов vs цель: макс. {mx:.1f} dB, rms {rms:.2f} dB", f0 + 0.3)
        cand = {"it": it, "mx": mx, "rms": rms, "bands_k": bands_k, "infos": infos, "eq_dbs": eq_dbs, "result": result, "gains": gains,
                "sums": sums, "mmm_eq": mmm_eq, "wants": [w.copy() for w in wants]}
        if best is None or (rms < best["rms"] * 0.98 and mx <= best["mx"] + 0.05):
            best = cand
        elif it > 0:
            warns.append(f"Уточнение EQ по сумме (проход {it + 1}) не улучшило совпадение — оставлен предыдущий вариант.")
        if it + 1 < n_pass and sums:
            dev, m = _dev(grid, sums, t_db)
            # вклад канала в сумму (доля мощности) и коррекция его желаемой формы: фазовые провалы суммы EQ не лечит — пропускаем их
            new = [w.copy() for w in want0]
            for k in range(K):
                num = np.zeros_like(grid)
                den = np.zeros_like(grid)
                for side, d in sums.items():
                    if k not in d["idx"]:
                        continue
                    pw_k = np.abs(d["H"][d["idx"].index(k)]) ** 2
                    pw_all = (np.abs(d["H"]) ** 2).sum(axis=0)
                    share = pw_k / np.maximum(pw_all, 1e-20)
                    res_db = -np.clip(dev[side], -6.0, 6.0)
                    res_db = np.where(d["coh_loss_db"] > 3.0, 0.0, res_db)  # дефицит из-за фазы, а не из-за АЧХ
                    num += share * res_db
                    den += 1.0
                new[k] = want0[k] + 0.85 * num / np.maximum(den, 1.0)
            wants = new

    result, gains, bands_k, infos, eq_dbs, mmm_eq, sums = (best["result"], best["gains"], best["bands_k"], best["infos"], best["eq_dbs"],
                                                          best["mmm_eq"], best["sums"])
    wants = best["wants"]
    g_rel = gains["_g_rel"] if gains else [0.0] * K
    ap_found, ap_report = {}, None
    if s.use_allpass and sums:
        prog("All-pass: доводка фазы у кроссоверов", 0.93)
        used = [len(b) for b in bands_k]
        ap_found, sums, m0, m1 = _allpass_refine(chs, result, mmm_eq, g_rel, grid, t_db, lim, s, used)
        ap_report = {"rms_before": m0[1], "rms_after": m1[1], "max_before": m0[0], "max_after": m1[0],
                     "n": sum(len(v) for v in ap_found.values())}
        if ap_report["n"] == 0:
            warns.append("All-pass: ни один фильтр не улучшил совпадение суммы с целью — не добавлены.")

    # 4. данные для показа по каналам
    fd = np.geomspace(20.0, 20000.0, DISP_N)
    tune_ch = []
    for i, c in enumerate(chs):
        bands, info = bands_k[i], infos[i]
        eq_db, xo = eq_dbs[i], xo_info[i]
        fin = nat_sm[i] + dig_db[i] + eq_db
        m_act = wlev[i] > 0.5
        want = want0[i]
        off = float(np.average(want[m_act] - fin[m_act])) if m_act.any() else 0.0
        resid = fin + off - want
        e_ = {
            "name": c.name, "side": c.side, "driver": c.driver,
            "hp": _spec_dict(c.hp), "lp": _spec_dict(c.lp), "xo_hp": _spec_dict(c.xo_hp), "xo_lp": _spec_dict(c.xo_lp),
            "xo_rms_hp": xo.get("rms_hp"), "xo_rms_lp": xo.get("rms_lp"), "xo_base_hp": xo.get("base_hp"), "xo_base_lp": xo.get("base_lp"),
            "bands": [b.to_dict() for b in bands] + [b.to_dict() for b in ap_found.get(i, [])],
            "curves": {"nat": _disp(fd, grid, nat_sm[i]), "dig": _disp(fd, grid, dig_db[i]), "eq": _disp(fd, grid, eq_db),
                       "final": _disp(fd, grid, fin + off), "want": _disp(fd, grid, want), "resid": _disp(fd, grid, resid),
                       "w": [round(float(v), 2) for v in np.interp(np.log(fd), np.log(grid), wgt[i])]},
            "has_mmm": mmm[i] is not None, "bands_max": lim.bands,
        }
        zones = []  # точность спада кроссовера: итог против желаемого в зоне ±1 октава (dB)
        for key, xs in (("HPF", c.xo_hp), ("LPF", c.xo_lp)):
            if xs.active and xs.freq > 0:
                # только там, где желаемый спад не глубже −36 dB: глубже он акустически несущественен и EQ его не правит
                mz = (grid >= xs.freq / 2.0) & (grid <= xs.freq * 2.0) & (desired_db(grid, c.xo_hp, c.xo_lp) > -36.0)
                if mz.sum() > 3:
                    rz = resid[mz]
                    zones.append({"kind": key, "freq": float(xs.freq), "max_db": float(np.abs(rz).max()),
                                  "rms_db": float(np.sqrt(np.mean(rz * rz)))})
        e_["xo_zone"] = zones
        if info is not None:
            f1, f2 = info["edges_hz"]
            mm = (wgt[i] > 0.5) & (grid >= f1 / 1.06) & (grid <= f2 * 1.06)
            rr = resid[mm] if mm.any() else np.zeros(1)  # resid уже приведён к уровню полосы пропускания
            e_["eq"] = {
                "n": info["n"], "rms_before": info["rms_before"], "rms_after": info["rms_after"], "max_dev_db": float(np.abs(rr).max()),
                "rms_dev_db": float(np.sqrt(np.mean(rr * rr))), "within_tol": bool(np.abs(rr).max() <= s.eq_tol_db + 1e-9),
                "worst_hz": info["worst_hz"], "frac_in_tol": info["frac_in_tol"], "bad_ranges": info["bad_ranges"],
                "edges_hz": list(info["edges_hz"]), "ignored_dips": [list(x) for x in info["ignored_dips"]],
                "shift_db": info["shift_db"], "power_gain_db": info["power_gain_db"], "exc_gain_db": info["exc_gain_db"],
                "max_boost_db": info["max_boost_db"], "tol_db": s.eq_tol_db,
            }
            if not e_["eq"]["within_tol"]:
                br = ", ".join(f"{a:.0f}–{b:.0f} Hz ({d:+.1f} dB)" for a, b, d in info["bad_ranges"][:3])
                warns.append(f"«{c.name}»: канал не укладывается в ±{s.eq_tol_db:g} dB — {br}. Причина: ограничения буста/мощности "
                             "или узкая особенность; решайте положением динамика/акустикой.")
        tune_ch.append(e_)

    # 5. защита от клипа
    prog("Защита от клипа", 0.95)
    fg = fine_grid(lim)
    l1s, peaks = [], []
    for c, e_, rc in zip(chs, tune_ch, result.channels):
        bl = [Band(b["kind"], b["freq"], b["gain_db"], b["q"]) for b in e_["bands"]]  # включая all-pass

        l1s.append(chain_l1_time_db(bl, lim, c.hp, c.lp, rc.rot_deg, s.rot_params, s.rot_mode))
        xo_fine = np.zeros_like(fg)
        for sp, hp in ((c.hp, True), (c.lp, False)):
            if sp.active:
                xo_fine = xo_fine + _db(filter_response(fg, sp.kind, sp.slope, sp.freq, hp))
        peaks.append(chain_peak_db(bl, lim, xo_fine, fg))
    use = l1s if s.clip_mode == "strict" else peaks
    g0 = [float(rc.gain_db) for rc in result.channels]
    gstep = float(s.gain_step_db) if s.gain_step_db and s.gain_step_db > 0 else 0.1
    ng, shift, ok = clip_guard(use, g0, s.clip_margin_db, gstep, -float(s.gain_max_cut_db) - 60.0)
    for rc, g in zip(result.channels, ng):
        rc.gain_db = round(float(g), 3)
    if result.gains:
        for gi, g in zip(result.gains["channels"], ng):
            gi["gain_db"] = round(float(g), 3)
    if not ok:
        warns.append("Защита от клипа: требуемое снижение gain выходит за допустимый диапазон DSP — уменьшите буст EQ.")
    for e_, l1, pk, g in zip(tune_ch, l1s, peaks, ng):
        e_["clip"] = {"l1_db": round(l1, 2), "peak_db": round(pk, 2), "gain_db": round(float(g), 2),
                      "headroom_db": round(float(-(g + (l1 if s.clip_mode == "strict" else pk))), 2)}
    result.warnings.extend(warns)

    # 6. сумма каналов против цели (по MMM-амплитуде и фазе свипа) — главный показатель «совпадения с целью»
    sum_rep, sum_curves = {}, {}
    dev, m = _dev(grid, sums, t_db)
    for side, d in sums.items():
        y = smooth_freq_dependent(grid, d["sum_db"])
        lvl = float(np.mean((y - t_db)[m]))
        sum_curves[side] = {"sum": _disp(fd, grid, y), "target": _disp(fd, grid, t_db + lvl), "dev": _disp(fd, grid, dev[side])}
        sum_rep[side] = {"max_db": float(np.abs(dev[side][m]).max()), "rms_db": float(np.sqrt(np.mean(dev[side][m] ** 2))),
                         "within_tol": bool(np.abs(dev[side][m]).max() <= s.eq_tol_db + 1e-9),
                         "frac_in_tol": float(np.mean(np.abs(dev[side][m]) <= s.eq_tol_db))}
    # сумма до эквализации (те же каналы, только кроссоверы) — для сравнения «было/стало»
    tune = {"channels": tune_ch, "fd": [round(float(x), 2) for x in fd], "sum": sum_rep, "sum_curves": sum_curves,
            "refine_passes": best["it"], "allpass": ap_report,
            "clip": {"mode": s.clip_mode, "margin_db": s.clip_margin_db, "shift_db": round(shift, 2), "ok": ok},
            "settings": {"q_type": s.peq_q_type, "eq_mode": s.eq_mode, "bands": lim.bands, "tol_db": s.eq_tol_db,
                         "use_rotation": s.use_rotation, "use_allpass": s.use_allpass}}
    return result, tune, proj
