"""Оптимизатор согласования: задержка / полярность / phase rotation для каждого канала.

Приоритеты (по убыванию для сцены):
  1. одинаковое время прихода и фаза левых и правых одноимённых излучателей;
  2. синфазное сложение соседних полос в области кроссовера;
  3. rear fill приходит позже фронта в заданном окне и не разрушает сумму на НЧ/СЧ.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .arrival import estimate_arrival, filter_chain, slope_of
from .dsp import group_delay, min_phase
from .model import Project
from .rew_io import GridResponse, load_measurement, make_grid, scale_level, to_grid

ARR_TOL = 0.2e-3  # 0.2 ms — «единица штрафа» за рассогласование прихода L/R
SIG_DB = 30.0  # фазу сравниваем только там, где сигнал не ниже пика на столько dB
ARR_DEADBAND = 0.03e-3  # 30 мкс — ниже шага DSP и погрешности оценки прихода, не штрафуем


def _arr_pen(d):
    """Штраф за рассогласование прихода d (с) с мёртвой зоной."""
    e = np.sign(d) * np.maximum(np.abs(d) - ARR_DEADBAND, 0.0)
    return (e / ARR_TOL) ** 2


@dataclass
class ChannelResult:
    name: str
    side: str
    driver: str
    delay_ms: float
    pol_deg: int
    rot_deg: float
    arrival_before_ms: float
    arrival_after_ms: float
    gain_db: float = 0.0


@dataclass
class PairInfo:
    a_name: str
    b_name: str
    fc: float
    f: np.ndarray
    coh_before: np.ndarray
    coh_after: np.ndarray
    dphi_before: np.ndarray
    dphi_after: np.ndarray
    mean_before: float
    mean_after: float


@dataclass
class Result:
    f: np.ndarray
    channels: list
    pairs: list
    resp_before: dict
    resp_after: dict
    sums: dict
    lr: list
    rear: list
    warnings: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    sums_all: dict = field(default_factory=dict)  # сумма вместе с rear fill
    scene: dict = field(default_factory=dict)  # ITD/ILD/когерентность L/R и уровни пар
    gains: dict = None  # расчёт gain: {'channels': [...], 'quietest': имя, 'target_db': [...]} или None
    search: dict = None  # диагностика поиска: стоимости финалистов, лучший старт


def apply_virtual_filters(r: GridResponse, ch) -> GridResponse:
    """Накладывает на замер «без фильтров» фильтры канала (hp/lp) математически.

    Фильтры минимально-фазовые, поэтому и фаза, и минимально-фазовая часть (для оценки прихода) получают
    одно и то же приращение. Фаза фильтра разворачивается от стороны, где она стремится к нулю
    (ВЧ-фильтр — сверху по частоте, НЧ-фильтр — снизу).
    """
    from .dsp import filter_response

    mag, phi = r.mag.copy(), r.phi.copy()
    pm = None if r.phimin is None else r.phimin.copy()
    for spec, hp in ((ch.hp, True), (ch.lp, False)):
        if not spec.active:
            continue
        h = filter_response(r.f, spec.kind, spec.slope, spec.freq, hp)
        ang = np.angle(h)
        ang = np.unwrap(ang[::-1])[::-1] if hp else np.unwrap(ang)
        mag = mag * np.abs(h)
        phi = phi + ang
        if pm is not None:
            pm = pm + ang
    return GridResponse(r.f, mag, phi, r.bulk_delay_s, pm, getattr(r, "meta", None), getattr(r, "ext", None))


def load_responses(project: Project, progress=None):
    grid = make_grid(ppo=project.settings.grid_ppo)
    out = []
    chs = [c for c in project.channels if c.enabled]
    for i, c in enumerate(chs):
        if not c.file:
            raise ValueError(f"Канал «{c.name}»: не выбран файл замера.")
        try:
            gr = scale_level(to_grid(load_measurement(c.file, c.meas_index), grid), c.level_offset_db())
            out.append(apply_virtual_filters(gr, c) if getattr(c, "bypass", False) else gr)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Канал «{c.name}»: {e}") from e
        if progress:
            progress(f"Загружен замер: {c.name}", 0.05 * (i + 1) / max(1, len(chs)))
    return out


def _side_ok(a: str, b: str) -> bool:
    return a == b or "C" in (a, b)


class Optimizer:
    def __init__(self, project: Project, responses: list, progress=None):
        from .dsp import rotation_phase, state_phase  # локально, чтобы не плодить импорты

        self._state_phase = state_phase
        self.project = project
        self.s = project.settings
        self.chs = [c for c in project.channels if c.enabled]
        self.n = len(self.chs)
        if self.n == 0:
            raise ValueError("Нет включённых каналов.")
        if len(responses) != self.n:
            raise ValueError("Число замеров не совпадает с числом каналов.")
        self.progress = progress or (lambda msg, frac: None)
        s = self.s
        self.f = responses[0].f
        f = self.f
        self.mag = [r.mag for r in responses]
        self.phi_meas = [r.phi for r in responses]
        self.step_s = s.delay_step_ms * 1e-3
        self.tau = np.arange(0.0, s.delay_max_ms * 1e-3 + 1e-12, self.step_s)
        if s.use_rotation:
            self.rot = np.arange(0.0, s.rot_max_deg + 1e-9, s.rot_step_deg)
        else:
            self.rot = np.array([0.0])
        self.rparams = s.rot_params
        self.nd, self.nr = len(self.tau), len(self.rot)
        self.mode = s.rot_mode
        self.anchor = [c.anchor() for c in self.chs]

        self.phi0, self.rotph, self.sel, self.arr0, self.arr_rot = [], [], [], [], []
        self.arr_before, self.ext_ctx, self.arr_conf = [], [], []
        self.arr0c, self.arr_rotc, self.arr_beforec = [], [], []  # «сравнительная» оценка для L/R: консервативнее, стабильнее
        self.wsel, self.phimin = [], []
        for k, c in enumerate(self.chs):
            base = state_phase(f, c.base_delay_ms * 1e-3, c.base_pol, c.base_rot, self.anchor[k], self.mode, self.rparams)
            self.phi0.append(self.phi_meas[k] - base)
            self.rotph.append(np.array([rotation_phase(f, a, self.anchor[k], self.mode, self.rparams) for a in self.rot]))
            sel = self._arrival_mask(k)
            self.sel.append(sel)
            wv = self.mag[k][sel] / self.mag[k][sel].max()
            self.wsel.append(wv)
            pm = getattr(responses[k], "phimin", None)
            self.phimin.append(pm if pm is not None else min_phase(f, self.mag[k]))
            self._init_arrival(k, responses[k], base)

        self.warnings: list = []
        self._quality_warnings(responses)
        self._arrival_warnings()
        self.sc = self.s.scene_priority  # текущий вес сцены (меняется при «плавном включении»)
        self._build_terms()

    # ---------- подготовка ----------
    SNR_WARN_DB = 40.0
    CMP_FLOOR_DB = 30.0  # порог надёжности АЧХ для сравнительной оценки прихода (L/R одинаковых излучателей)

    def _quality_warnings(self, responses):
        """Проверки замеров, влияющие на точность: опора времени и запас сигнал/шум."""
        refs = {}
        for c, r in zip(self.chs, responses):
            m = getattr(r, "meta", None) or {}
            if m.get("timing_mode"):
                refs.setdefault((m["timing_mode"], m.get("timing_ref", "")), []).append(c.name)
            snr = m.get("snr_db")
            if snr is not None and snr < self.SNR_WARN_DB:
                self.warnings.append(
                    f"«{c.name}»: низкий запас сигнал/шум (~{snr:.0f} dB). Фаза в тихих участках ненадёжна — "
                    "повторите замер громче или с более длинным свипом."
                )
        if len(refs) > 1:
            parts = "; ".join(f"{m} / {n}: {', '.join(v)}" for (m, n), v in refs.items())
            self.warnings.append(
                "Замеры сделаны с разной опорой времени (" + parts + "). Абсолютные времена прихода "
                "между такими каналами сравнивать нельзя — повторите замеры с одной и той же опорой."
            )

    def arrival_uncertainty(self, k):
        """Ожидаемая погрешность абсолютного прихода канала k, ms, и причина (None — достоверно ≤0.03 ms).

        Эмпирика Монте-Карло (validation/mc_heldout.py): если сигнал на НЧ-краю замера ещё силён (lf_db > −15 dB) —
        приход неоднозначен на 1–3 ms; −30…−15 dB — ~0.5–1 ms; для сабвуфера/вуфера даже при закрытом крае ~0.1–0.4 ms.
        """
        i = self.arr_conf[k] if k < len(self.arr_conf) else None
        if not i:
            return None, None
        lf = i.get("lf_db", -999.0)
        drv = self.chs[k].driver
        if lf > -15:
            return 2.0, "сигнал на нижней границе замера ещё силён: начните замер ниже (≈10 Hz) или перемерьте"
        if lf > -30:
            return 0.8, "АЧХ у нижней границы замера спадает недостаточно"
        if drv in ("subwoofer", "woofer"):
            return 0.3, "НЧ-излучатель: абсолютный приход определяется по крутому спаду, точность ≈0.1–0.4 ms"
        return None, None

    def _arrival_warnings(self):
        for k, c in enumerate(self.chs):
            u, why = self.arrival_uncertainty(k)
            if u is not None and u > 0.03:
                self.warnings.append(
                    f"«{c.name}»: приход ±{u:g} ms — {why}."
                )

    def _init_arrival(self, k, resp, base_full):
        """Время прихода канала k (без состояния DSP при замере) и прирост прихода от rotation.

        Новая оценка (phasepilot.core.arrival) работает на расширенной сетке всего диапазона замера, исключает известные
        электрические фильтры аналитически и продолжает АЧХ за границы замера по тренду. Если расширенных данных
        нет (отклик собран вручную), используется прежняя оценка по рабочей полосе.
        """
        from .dsp import rotation_phase, state_phase

        c = self.chs[k]
        ext = getattr(resp, "ext", None)
        if ext is not None:
            fe = ext["f"]
            base_e = state_phase(fe, c.base_delay_ms * 1e-3, c.base_pol, c.base_rot, self.anchor[k], self.mode, self.rparams)
            filt = (None, None) if getattr(c, "bypass", False) else filter_chain(fe, c)
            tau, info = estimate_arrival(fe, ext["mag"], ext["phi"] - base_e, ext["valid"], filt=filt, sigma=ext.get("sigma"))
            if info.get("w") is not None:
                self.arr0.append(tau)
                self.arr_rot.append(np.array([
                    slope_of(fe, info["sel"], info["w"], rotation_phase(fe, a, self.anchor[k], self.mode, self.rparams))
                    for a in self.rot]))
                self.arr_before.append(tau + slope_of(fe, info["sel"], info["w"], base_e))
                self.ext_ctx.append((fe, info, filt))
                self.arr_conf.append(info)
                tc, ic = estimate_arrival(fe, ext["mag"], ext["phi"] - base_e, ext["valid"], filt=filt,
                                          sigma=ext.get("sigma"), snr_floor_db=self.CMP_FLOOR_DB)
                if ic.get("w") is None:
                    tc, ic = tau, info
                self.arr0c.append(tc)
                self.arr_rotc.append(np.array([
                    slope_of(fe, ic["sel"], ic["w"], rotation_phase(fe, a, self.anchor[k], self.mode, self.rparams))
                    for a in self.rot]))
                self.arr_beforec.append(tc + slope_of(fe, ic["sel"], ic["w"], base_e))
                return
        self.arr0.append(self._arrival(k, self.phi0[k]))
        self.arr_rot.append(np.array([self._slope(k, rp) for rp in self.rotph[k]]))
        self.arr_before.append(self._arrival(k, self.phi_meas[k]))
        self.arr0c.append(self.arr0[-1])
        self.arr_rotc.append(self.arr_rot[-1])
        self.arr_beforec.append(self.arr_before[-1])
        self.ext_ctx.append(None)
        self.arr_conf.append(None)

    def arrival_predicted(self, k, d_ms, rot_deg):
        """Прогноз прихода канала k при заданных задержке и rotation (тем же оценщиком)."""
        from .dsp import rotation_phase

        ctx = self.ext_ctx[k]
        if ctx is None:
            return self._arrival(k, self.phi0[k] + self.state_phase_at(k, d_ms, rot_deg))
        fe, info, _ = ctx
        return self.arr0[k] + d_ms * 1e-3 + slope_of(fe, info["sel"], info["w"],
                                                   rotation_phase(fe, rot_deg, self.anchor[k], self.mode, self.rparams))

    def state_phase_at(self, k, d_ms, rot_deg):
        return self._state_phase(self.f, d_ms * 1e-3, 0, rot_deg, self.anchor[k], self.mode, self.rparams)

    def arrival_measured(self, k, resp):
        """Приход по НОВОМУ замеру (состояние DSP уже внутри) тем же оценщиком."""
        ext = getattr(resp, "ext", None)
        ctx = self.ext_ctx[k]
        if ext is None or ctx is None:
            phm = getattr(resp, "phimin", None)
            return self._slope(k, resp.phi - (phm if phm is not None else self.phimin[k]))
        filt = ctx[2]
        if len(ext["f"]) != len(ctx[0]) or not np.allclose(ext["f"], ctx[0]):
            filt = filter_chain(ext["f"], self.chs[k]) if not getattr(self.chs[k], "bypass", False) else (None, None)
        tau, _ = estimate_arrival(ext["f"], ext["mag"], ext["phi"], ext["valid"], filt=filt, sigma=ext.get("sigma"))
        return tau

    def _arrival_mask(self, k):
        c, f = self.chs[k], self.f
        hp = c.hp.freq if c.hp.active else None
        lp = c.lp.freq if c.lp.active else None
        lo = max(25.0, hp * 1.4) if hp else 25.0
        hi = min(16000.0, lp / 1.4) if lp else 16000.0
        if hi <= lo * 1.15:
            lo = max(25.0, hp or 25.0)
            hi = min(16000.0, lp or 16000.0)
            if hi <= lo * 1.05:
                lo, hi = 25.0, 16000.0
        sel = (f >= lo) & (f <= hi)
        thr = self.mag[k][sel].max() * 10 ** (-15 / 20)
        s2 = sel & (self.mag[k] >= thr)
        return s2 if s2.sum() >= 5 else sel

    def _slope(self, k, r):
        """Взвешенная МНК-задержка (с): наклон фазы r(f) = −2πfτ + const в полосе прихода канала k."""
        sel, w = self.sel[k], self.wsel[k]
        x = 2.0 * np.pi * self.f[sel]
        y = np.asarray(r)[sel]
        xm, ym = np.sum(w * x) / np.sum(w), np.sum(w * y) / np.sum(w)
        return -float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))

    def _arrival(self, k, phi):
        """Время прихода = задержка по избыточной фазе (фаза минус минимально-фазовая часть).

        В отличие от групповой задержки в полосе не включает срез самого динамика
        и не зависит от выбранной полосы, поэтому сравнима между разными излучателями.
        """
        return self._slope(k, np.asarray(phi) - self.phimin[k])

    def _build_terms(self):
        f, s, chs, n = self.f, self.s, self.chs, self.n
        self.pairs = []
        self.pair_terms = defaultdict(list)
        for a in range(n):
            for b in range(n):
                ca, cb = chs[a], chs[b]
                if a == b or "rear_fill" in (ca.driver, cb.driver):
                    continue
                # пары ищем по цифровым фильтрам; если подбор увёл их далеко друг от друга (или фильтра нет) — по желаемым срезам:
                # когерентность в кроссовере нужна там, где пользователь назначил кроссовер
                fa = ca.lp if ca.lp.active else ca.xo_lp
                fb = cb.hp if cb.hp.active else cb.xo_hp
                if not (fa.active and fb.active):
                    continue
                if abs(np.log2(fa.freq / fb.freq)) > 0.6 or not _side_ok(ca.side, cb.side):
                    da, db = ca.xo_lp, cb.xo_hp
                    if not (da.active and db.active) or abs(np.log2(da.freq / db.freq)) > 0.6 or not _side_ok(ca.side, cb.side):
                        continue
                    fa, fb = da, db
                fc = float(np.sqrt(fa.freq * fb.freq))
                slope = min(fa.slope or 12, fb.slope or 12)
                hw = float(np.clip(18.0 / slope, 0.4, 2.0))
                idx = np.where((f >= fc * 2 ** -hw) & (f <= fc * 2 ** hw))[0]
                if len(idx) < 8:
                    continue
                x = np.log2(f[idx] / fc) / hw
                w = np.cos(0.5 * np.pi * x) ** 2 + 1e-3
                self.pairs.append((a, b, fc, idx, w))
                self.pair_terms[a].append((b, idx, w))
                self.pair_terms[b].append((a, idx, w))

        groups = defaultdict(lambda: {"L": [], "R": []})
        for k, c in enumerate(chs):
            # сабвуфер ниже порога локализации: его L/R-приход по краю замера неоднозначен (ms), поэтому в «зеркальный»
            # член сцены не входит; его задержка задаётся когерентностью с соседом по кроссоверу
            if c.side in ("L", "R"):
                groups[c.driver][c.side].append(k)
        self.mirror = {}
        self.mirror_pairs = []
        self.lr_band = {}
        for g in groups.values():
            for kl, kr in zip(g["L"], g["R"]):
                self.mirror[kl], self.mirror[kr] = kr, kl
                pl, pr = chs[kl].passband(), chs[kr].passband()
                lo = max(s.lr_band_lo, pl[0], pr[0])
                hi = min(s.lr_band_hi, pl[1], pr[1])
                idx = None
                if hi > lo * 1.2:
                    thr_l = self.mag[kl].max() * 10 ** (-SIG_DB / 20)
                    thr_r = self.mag[kr].max() * 10 ** (-SIG_DB / 20)
                    idx = np.where((f >= lo) & (f <= hi) & (self.mag[kl] >= thr_l) & (self.mag[kr] >= thr_r))[0]
                    if len(idx) < 8:
                        idx = None
                self.mirror_pairs.append((kl, kr, idx))
                self.lr_band[(kl, kr)] = idx
                self.lr_band[(kr, kl)] = idx

        for k, c in enumerate(chs):
            if c.driver != "rear_fill" and not self.pair_terms[k] and len(chs) > 1:
                if c.driver != "fullrange":
                    self.warnings.append(
                        f"«{c.name}»: не найден соседний канал по частоте кроссовера "
                        f"(проверьте частоты/тип фильтров) — кроссовер не оптимизируется."
                    )

    # ---------- отклик / стоимость ----------
    def _phase_at(self, k, st, idx=None):
        ti, pol, ri = st
        f = self.f if idx is None else self.f[idx]
        rp = self.rotph[k][ri] if idx is None else self.rotph[k][ri][idx]
        p0 = self.phi0[k] if idx is None else self.phi0[k][idx]
        return p0 - 2 * np.pi * f * self.tau[ti] + (np.pi if pol else 0.0) + rp

    def _resp(self, k, st, idx=None):
        m = self.mag[k] if idx is None else self.mag[k][idx]
        return m * np.exp(1j * self._phase_at(k, st, idx))

    def _arr(self, k, st):
        return self.arr0[k] + self.tau[st[0]] + self.arr_rot[k][st[2]]

    def _coh_cost(self, k, idx, w, P, A):
        """1 − когерентность для всех кандидатов (pol, delay, rot) → (2, nd, nr)."""
        mag = self.mag[k][idx]
        H0 = mag * np.exp(1j * self.phi0[k][idx])
        den = (mag + A) ** 2 + 1e-30
        W = w.sum()
        base = np.sum(w * (mag ** 2 + np.abs(P) ** 2) / den) / W
        G = w * H0 * np.conj(P) / den
        Rm = np.exp(1j * self.rotph[k][:, idx])
        Dm = np.exp(-2j * np.pi * np.outer(self.tau, self.f[idx]))
        S = Dm @ (G[None, :] * Rm).T
        re = 2.0 * S.real / W
        return np.stack([1.0 - (base + re), 1.0 - (base - re)])

    def _coh_at(self, k, st, idx, w, P, A):
        c = self._resp(k, st, idx)
        mag = self.mag[k][idx]
        den = (mag + A) ** 2 + 1e-30
        return float(np.sum(w * np.abs(c + P) ** 2 / den) / np.sum(w))

    def _arrc(self, k, st):
        return self.arr0c[k] + self.tau[st[0]] + self.arr_rotc[k][st[2]]

    def _arr_cost(self, k, states):
        m = self.mirror[k]
        arr_m = self._arrc(m, states[m])
        arr_k = self.arr0c[k] + self.tau[:, None] + self.arr_rotc[k][None, :]
        bias = self.s.lr_bias_ms * 1e-3
        d = (arr_m - arr_k - bias) if self.chs[k].side == "L" else (arr_k - arr_m - bias)
        return _arr_pen(d)  # (nd, nr)

    def _simplicity(self):
        """Лёгкий штраф: при равных результатах выбираем более простые настройки."""
        pol = np.array([0.0, 1.0])[:, None, None]
        rot = (self.rot / max(self.rot[-1], 1.0))[None, None, :]
        return 0.005 * pol + 0.005 * rot

    def _xo_w(self, a, b, s):
        """Вес кроссовера. Сабвуфер в сцене не участвует (ниже порога локализации) — его пара всегда с полным весом."""
        if "subwoofer" in (self.chs[a].driver, self.chs[b].driver):
            return 1.0
        return max(1.0 - s, self.XO_FLOOR)

    def _cand_cost(self, k, states, scene=True):
        s = self.sc if scene else 0.0
        cost = np.zeros((2, self.nd, self.nr)) + self._simplicity()
        for p, idx, w in self.pair_terms[k]:
            P = self._resp(p, states[p], idx)
            cost += self._xo_w(k, p, s) * self._coh_cost(k, idx, w, P, self.mag[p][idx])
        if scene and k in self.mirror:
            m = self.mirror[k]
            cost += s * self._arr_cost(k, states)[None]
            idx = self.lr_band.get((k, m))
            if idx is not None:
                P = self._resp(m, states[m], idx)
                cost += s * 0.5 * self._coh_cost(k, idx, np.ones(len(idx)), P, self.mag[m][idx])
        return cost

    def _total_cost(self, states):
        s = self.sc
        tot = 0.0
        bias = self.s.lr_bias_ms * 1e-3
        for a, b, fc, idx, w in self.pairs:
            P = self._resp(b, states[b], idx)
            tot += self._xo_w(a, b, s) * (1 - self._coh_at(a, states[a], idx, w, P, self.mag[b][idx]))
        for kl, kr, idx in self.mirror_pairs:
            if self.chs[kl].driver == "rear_fill":
                continue
            d = self._arrc(kr, states[kr]) - self._arrc(kl, states[kl]) - bias
            tot += s * float(_arr_pen(d))
            if idx is not None:
                P = self._resp(kr, states[kr], idx)
                tot += s * 0.5 * (1 - self._coh_at(kl, states[kl], idx, np.ones(len(idx)), P, self.mag[kr][idx]))
        return tot

    # ---------- поиск ----------
    def _descend(self, ks, states, passes, cost_fn=None):
        cost_fn = cost_fn or self._cand_cost
        for _ in range(passes):
            changed = False
            for k in ks:
                cost = cost_fn(k, states)
                pol, ti, ri = np.unravel_index(int(np.argmin(cost)), cost.shape)
                cur = cost[states[k][1], states[k][0], states[k][2]]
                if cost[pol, ti, ri] < cur - 1e-12:
                    states[k] = [int(ti), int(pol), int(ri)]
                    changed = True
            if not changed:
                break

    def _side_shifts(self, states, fronts):
        limit = int(round(0.003 / self.step_s))
        for side in ("L", "R"):
            mem = [k for k in fronts if self.chs[k].side == side]
            if not mem:
                continue
            base = [states[k][0] for k in mem]
            lo = max(-min(base), -limit)
            hi = min(self.nd - 1 - max(base), limit)
            best_c, best_sh = None, 0
            for sh in range(lo, hi + 1):
                for k, t0 in zip(mem, base):
                    states[k][0] = t0 + sh
                c = self._total_cost(states)
                if best_c is None or c < best_c - 1e-12 or (abs(c - best_c) <= 1e-12 and abs(sh) < abs(best_sh)):
                    best_c, best_sh = c, sh
            for k, t0 in zip(mem, base):
                states[k][0] = t0 + best_sh

    def _mirror_moves(self, states):
        """Копируем настройки одной стороны на зеркальный канал другой (полярность, rotation) и
        подбираем задержку по приходу; принимаем, если общая стоимость снижается."""
        bias = self.s.lr_bias_ms * 1e-3
        changed = False
        for kl, kr, _idx in self.mirror_pairs:
            if self.chs[kl].driver == "rear_fill":
                continue
            for src, dst in ((kl, kr), (kr, kl)):
                cur = self._total_cost(states)
                keep = list(states[dst])
                a_src = self._arrc(src, states[src])
                want = a_src + (bias if dst == kr else -bias)
                ri, pol = states[src][2], states[src][1]
                t0 = (want - self.arr0c[dst] - self.arr_rotc[dst][ri]) / self.step_s
                best, best_c = None, cur
                for dt in (-2, -1, 0, 1, 2):
                    ti = int(np.clip(round(t0) + dt, 0, self.nd - 1))
                    states[dst] = [ti, pol, ri]
                    c = self._total_cost(states)
                    if c < best_c - 1e-9:
                        best, best_c = list(states[dst]), c
                states[dst] = best if best is not None else keep
                changed = changed or best is not None
        return changed

    def _front_ref(self, side, states, fronts):
        ks = [k for k in fronts if self.chs[k].driver != "subwoofer" and _side_ok(self.chs[k].side, side)]
        ks = ks or [k for k in fronts if _side_ok(self.chs[k].side, side)] or fronts
        return float(np.median([self._arr(k, states[k]) for k in ks]))

    def _rear_cost(self, r, states, fronts, fref):
        s = self.s
        c = self.chs[r]
        sc = self.sc
        cost = np.zeros((2, self.nd, self.nr)) + self._simplicity()
        lo, hi = c.passband()
        lo, hi = max(s.rear_band_lo, lo), min(s.rear_band_hi, hi)
        fk = [k for k in fronts if _side_ok(self.chs[k].side, c.side)]
        if fk and hi > lo * 1.2:
            thr = self.mag[r].max() * 10 ** (-SIG_DB / 20)
            idx = np.where((self.f >= lo) & (self.f <= hi) & (self.mag[r] >= thr))[0]
            if len(idx) >= 8:
                P = sum(self._resp(k, states[k], idx) for k in fk)
                A = sum(self.mag[k][idx] for k in fk)
                cost += 0.6 * self._coh_cost(r, idx, np.ones(len(idx)), P, A)
        arr = self.arr0[r] + self.tau[:, None] + self.arr_rot[r][None, :]
        lag = arr - fref
        lmin, lmax = s.rear_lag_min_ms * 1e-3, s.rear_lag_max_ms * 1e-3
        pen = 1e5 * (np.maximum(lmin - lag, 0) + np.maximum(lag - lmax, 0))
        cost += pen[None]
        if r in self.mirror:
            cost += sc * self._arr_cost(r, states)[None]
        return cost

    def _rear_stage(self, states, fronts, rears):
        s = self.s
        lmin, lmax = s.rear_lag_min_ms * 1e-3, s.rear_lag_max_ms * 1e-3
        lagc = 0.5 * (lmin + lmax)
        refs = {}
        for r in rears:
            sd = self.chs[r].side
            refs[sd] = self._front_ref(sd, states, fronts)
        need_min = min(refs[self.chs[r].side] + lmin - self.arr0[r] for r in rears)
        if need_min < 0:
            shift = int(np.ceil(-need_min / self.step_s))
            room = (self.nd - 1) - max(states[k][0] for k in fronts) if fronts else 0
            if shift > room:
                self.warnings.append(
                    "Не хватает диапазона задержки DSP, чтобы отнести rear fill позже фронта на нужное время."
                )
                shift = max(0, room)
            for k in fronts:
                states[k][0] += shift
            for sd in refs:
                refs[sd] += shift * self.step_s
        for r in rears:
            t = refs[self.chs[r].side] + lagc - self.arr0[r]
            states[r] = [int(np.clip(round(t / self.step_s), 0, self.nd - 1)), 0, 0]
        for _ in range(3):
            changed = False
            for r in rears:
                fref = refs[self.chs[r].side]
                cost = self._rear_cost(r, states, fronts, fref)
                pol, ti, ri = np.unravel_index(int(np.argmin(cost)), cost.shape)
                cur = cost[states[r][1], states[r][0], states[r][2]]
                if cost[pol, ti, ri] < cur - 1e-12:
                    states[r] = [int(ti), int(pol), int(ri)]
                    changed = True
            if not changed:
                break

    def _gd_at(self, k, fc):
        sel = (self.f >= fc / 1.26) & (self.f <= fc * 1.26)
        return float(np.median(group_delay(self.f, self.phi0[k])[sel]))

    def _init_states(self, fronts):
        """Начальное приближение: время прихода + цепочка групповых задержек на кроссоверах."""
        n = self.n
        states = [[0, 0, 0] for _ in range(n)]
        if not fronts:
            return states
        adj = defaultdict(list)
        for a, b, fc, _, _ in self.pairs:
            adj[a].append((b, fc, a, b))
            adj[b].append((a, fc, a, b))
        comp_tau, seen, roots = {}, set(), []
        for root in sorted(fronts, key=lambda k: -self.anchor[k]):
            if root in seen:
                continue
            roots.append(root)
            comp_tau[root] = 0.0
            seen.add(root)
            queue = [root]
            while queue:
                u = queue.pop(0)
                for v, fc, a, b in adj[u]:
                    if v in seen:
                        continue
                    seen.add(v)
                    # tau_a + gd_a = tau_b + gd_b  (приход обеих полос совпадает на fc)
                    ga, gb = self._gd_at(a, fc), self._gd_at(b, fc)
                    comp_tau[v] = comp_tau[u] + ((gb - ga) if u == b else (ga - gb))
                    queue.append(v)
        # привязка компонент: приход корня (по группов. задержке) выравниваем между компонентами
        comp_of = {}
        for root in roots:
            stack, members = [root], {root}
            while stack:
                u = stack.pop()
                for v, *_ in adj[u]:
                    if v not in members:
                        members.add(v)
                        stack.append(v)
            for m in members:
                comp_of[m] = root
        amax = max(self.arr0[r] for r in roots)
        off = 0.003
        tau = {}
        for k in fronts:
            r = comp_of.get(k, k)
            tau[k] = comp_tau.get(k, 0.0) + (amax - self.arr0[r])
        tmin = min(tau.values())
        for k in fronts:
            t = tau[k] - tmin + off
            states[k][0] = int(np.clip(round(t / self.step_s), 0, self.nd - 1))
        return states

    CANON_EPS = 0.003  # допуск стоимости при выборе «самого простого» из равноценных решений
    POLISH_SKIP = 0.985
    XO_FLOOR = 0.25  # минимальный вес сложения на кроссоверах: даже при «сцена 100 %» полярность/rotation выбираются осмысленно

    def _stage_a(self, states, order):
        """Этап A: каждая сторона согласуется сама (только кроссоверы). Возвращает стоимость кроссоверов."""
        self.sc = 0.0
        self._descend(order, states, 6, cost_fn=lambda k, st: self._cand_cost(k, st, scene=False))
        # оценка кандидата при итоговом весе сцены: зеркалим настройки на другую сторону и выравниваем стороны
        fronts = [k for k in range(self.n) if self.chs[k].driver != "rear_fill"]
        self.sc = self.s.scene_priority
        self._mirror_moves(states)
        self._side_shifts(states, fronts)
        return self._total_cost(states)

    def _stage_b(self, states, fronts, order):
        """Этап B: сцена — «плавное включение» веса L/R, затем доводка. Возвращает итоговую стоимость."""
        final_sc = self.s.scene_priority
        ramp = sorted({round(final_sc * x, 3) for x in (0.15, 0.3, 0.5, 0.7, 0.85, 1.0)})
        for sc in ramp:
            self.sc = sc
            self._side_shifts(states, fronts)
            self._descend(order, states, 4)
            if self._mirror_moves(states):
                self._descend(order, states, 4)
        self.sc = final_sc
        self._side_shifts(states, fronts)
        if getattr(self.s, "polish", True):
            self._polish(states, fronts, order)
        return self._total_cost(states)

    def _polish(self, states, fronts, order):
        """Парные ходы: для каждой пары соседей перебираем (полярность, rotation) одного канала и для каждого варианта
        подбираем лучший отклик второго. Оценка варианта — стоимость второго канала при его лучшем отклике (быстро);
        три лучших проверяем полной стоимостью. Это выводит поиск из «ложных» минимумов, где поодиночке улучшить нельзя."""
        for _ in range(2):
            improved = False
            for a, b, fc, idx, w in self.pairs:
                Pb = self._resp(b, states[b], idx)
                if self._coh_at(a, states[a], idx, w, Pb, self.mag[b][idx]) >= self.POLISH_SKIP:
                    continue  # пара уже складывается хорошо — перебор не нужен
                for lo, hi in ((a, b), (b, a)):
                    base = self._total_cost(states)
                    cur = states[hi]
                    scores = []
                    for pol in (0, 1):
                        for ri in range(self.nr):
                            if (pol, ri) == (cur[1], cur[2]):
                                continue
                            trial = [list(x) for x in states]
                            trial[hi] = [cur[0], pol, ri]
                            cost = self._cand_cost(lo, trial)
                            scores.append((float(cost.min()), pol, ri, cost))
                    scores.sort(key=lambda t: t[0])
                    best_c, best = base, None
                    for sc_, pol, ri, cost in scores[:3]:
                        trial = [list(x) for x in states]
                        trial[hi] = [cur[0], pol, ri]
                        p_, ti, r_ = np.unravel_index(int(np.argmin(cost)), cost.shape)
                        trial[lo] = [int(ti), int(p_), int(r_)]
                        self._descend([hi, lo], trial, 2)
                        c = self._total_cost(trial)
                        if c < best_c - 1e-9:
                            best_c, best = c, trial
                    if best is not None:
                        for k in range(len(states)):
                            states[k] = best[k]
                        improved = True
            self._side_shifts(states, fronts)
            if not improved:
                break

    def _canonicalize(self, states, fronts):
        """Из равноценных решений (стоимость не хуже лучшей на CANON_EPS) выбираем самое простое: меньше rotation, нет
        инверсии без нужды, задержка ближе к текущей. Решение не зависит от начального приближения и от состояния DSP
        при замере: равноценные варианты (задержка ↔ rotation) схлопываются в один."""
        for _ in range(4):
            changed = False
            for k in sorted(fronts, key=lambda k: -self.anchor[k]):
                cost = self._cand_cost(k, states)
                cur = cost[states[k][1], states[k][0], states[k][2]]
                ok = cost <= cost.min() + self.CANON_EPS
                if not ok[states[k][1], states[k][0], states[k][2]] and cur > cost.min() + self.CANON_EPS:
                    pass
                pol_i, ti_i, ri_i = np.nonzero(ok)
                # порядок сложности: rotation, полярность, затем близость задержки к текущей
                key = ri_i * 1_000_000 + pol_i * 100_000 + np.abs(ti_i - states[k][0])
                j = int(np.argmin(key))
                new = [int(ti_i[j]), int(pol_i[j]), int(ri_i[j])]
                if new != states[k]:
                    states[k] = new
                    changed = True
            if not changed:
                break

    def _random_start(self, rng, states0, fronts):
        st = [list(x) for x in states0]
        for k in fronts:
            st[k][1] = int(rng.integers(0, 2))
            st[k][2] = int(rng.integers(0, self.nr)) if (self.nr > 1 and rng.random() < 0.6) else 0
            st[k][0] = int(np.clip(st[k][0] + rng.integers(-75, 76), 0, self.nd - 1))
        return st

    def run(self, init_states=None, n_starts=None, seed=None) -> Result:
        n, s = self.n, self.s
        fronts = [k for k in range(n) if self.chs[k].driver != "rear_fill"]
        rears = [k for k in range(n) if self.chs[k].driver == "rear_fill"]
        base_states = self._init_states(fronts) if init_states is None else [list(x) for x in init_states]
        order = sorted(fronts, key=lambda k: -self.anchor[k])
        n_starts = int(getattr(s, "n_starts", 6) if n_starts is None else n_starts)
        seed = int(getattr(s, "search_seed", 0) if seed is None else seed)
        rng = np.random.default_rng(seed)
        starts = [base_states] + [self._random_start(rng, base_states, fronts) for _ in range(max(0, n_starts - 1))]
        if len(fronts) < 2:
            starts = starts[:1]
        keep = int(getattr(s, "n_finalists", 2))
        pool = []
        for i, st0 in enumerate(starts):
            st = [list(x) for x in st0]
            ca = self._stage_a(st, order)
            pool.append((round(ca, 9), i, st))
            self.progress("Поиск оптимума (старт %d из %d)…" % (i + 1, len(starts)), 0.1 + 0.45 * (i + 1) / len(starts))
        pool.sort(key=lambda t: (t[0], t[1]))
        results = []
        for j, (ca, i, st) in enumerate(pool[: max(1, keep)]):
            c = self._stage_b(st, fronts, order)
            results.append((c, i, st))
            self.progress("Согласование сцены (L/R)…", 0.55 + 0.35 * (j + 1) / max(1, min(keep, len(pool))))
        results.sort(key=lambda t: (round(t[0], 9), t[1]))
        states = results[0][2]
        self._canonicalize(states, fronts)
        self._side_shifts(states, fronts)
        self.search_costs = [r[0] for r in results]
        self.search_best_start = results[0][1]
        self.sc = s.scene_priority
        if rears:
            self.progress("Rear fill…", 0.9)
            if fronts:
                self._rear_stage(states, fronts, rears)
            else:
                for r in rears:
                    states[r] = [0, 0, 0]
        mn = min(st[0] for st in states)
        for st in states:
            st[0] -= mn
        for k, st in enumerate(states):
            if st[0] >= self.nd - 1:
                self.warnings.append(f"«{self.chs[k].name}»: задержка упёрлась в предел DSP.")
        self.progress("Готово", 1.0)
        res = self._build_result(states, fronts, rears)
        res.search = {"costs": [float(x) for x in self.search_costs], "best_start": int(self.search_best_start),
                      "n_starts": len(starts), "n_pool": len(pool)}
        return res

    # ---------- результат ----------
    def _build_result(self, states, fronts, rears) -> Result:
        f, chs, n = self.f, self.chs, self.n
        before = [self.mag[k] * np.exp(1j * self.phi_meas[k]) for k in range(n)]
        after = [self._resp(k, states[k]) for k in range(n)]
        phi_after = [self._phase_at(k, states[k]) for k in range(n)]
        arr_b = list(self.arr_before)
        arr_a = [self.arr0[k] + self.tau[states[k][0]] + self.arr_rot[k][states[k][2]] for k in range(n)]

        res_ch = [
            ChannelResult(
                chs[k].name, chs[k].side, chs[k].driver,
                float(round(self.tau[states[k][0]] * 1e3, 4)),
                180 if states[k][1] else 0,
                float(self.rot[states[k][2]]),
                arr_b[k] * 1e3, arr_a[k] * 1e3,
            )
            for k in range(n)
        ]

        def coh(a, b, idx):
            return np.abs(a[idx] + b[idx]) ** 2 / (np.abs(a[idx]) + np.abs(b[idx])) ** 2

        pairs = []
        for a, b, fc, idx, w in self.pairs:
            cb, ca = coh(before[a], before[b], idx), coh(after[a], after[b], idx)
            pairs.append(PairInfo(
                chs[a].name, chs[b].name, fc, f[idx], cb, ca,
                np.degrees(np.angle(before[b][idx] * np.conj(before[a][idx]))),
                np.degrees(np.angle(after[b][idx] * np.conj(after[a][idx]))),
                float(np.sum(w * cb) / w.sum()), float(np.sum(w * ca) / w.sum()),
            ))

        sums, sums_all = {}, {}
        for side in ("L", "R"):
            ks_all = [k for k in range(n) if chs[k].side in (side, "C")]
            ks = [k for k in ks_all if chs[k].driver != "rear_fill"] or ks_all
            if ks:
                sums[side] = (sum(before[k] for k in ks), sum(after[k] for k in ks))
                sums_all[side] = (sum(before[k] for k in ks_all), sum(after[k] for k in ks_all))

        lr = []
        for kl, kr, _ in self.mirror_pairs:
            ca = [self.arr0c[k] + self.tau[states[k][0]] + self.arr_rotc[k][states[k][2]] for k in (kl, kr)]
            lr.append((chs[kl].driver, chs[kl].name, chs[kr].name,
                       (self.arr_beforec[kr] - self.arr_beforec[kl]) * 1e3, (ca[1] - ca[0]) * 1e3))

        rear = []
        if rears and fronts:
            st_b = {k: arr_b[k] for k in range(n)}
            st_a = {k: arr_a[k] for k in range(n)}
            for r in rears:
                ks = [k for k in fronts if chs[k].driver != "subwoofer" and _side_ok(chs[k].side, chs[r].side)]
                ks = ks or fronts
                rear.append((chs[r].name,
                             (st_b[r] - float(np.median([st_b[k] for k in ks]))) * 1e3,
                             (st_a[r] - float(np.median([st_a[k] for k in ks]))) * 1e3))
            lo, hi = self.s.rear_lag_min_ms, self.s.rear_lag_max_ms
            for name, _, la in rear:
                if not (lo - 0.15 <= la <= hi + 0.15):
                    self.warnings.append(
                        f"«{name}»: запаздывание {la:.2f} ms вне окна {lo:.1f}–{hi:.1f} ms (ограничение диапазона DSP)."
                    )

        summary = {
            "coh_before": float(np.mean([p.mean_before for p in pairs])) if pairs else None,
            "coh_after": float(np.mean([p.mean_after for p in pairs])) if pairs else None,
            "lr_before": float(np.mean([abs(x[3]) for x in lr])) if lr else None,
            "lr_after": float(np.mean([abs(x[4]) for x in lr])) if lr else None,
        }
        names = [c.name for c in chs]
        scene = {}
        if "L" in sums and "R" in sums:
            from .scene import level_diffs, scene_metrics

            scene = scene_metrics(f, sums["L"][0], sums["R"][0], sums["L"][1], sums["R"][1])
            scene["levels_before"] = level_diffs(f, dict(zip(names, before)), [(a, b) for a, b, _ in self.mirror_pairs], chs)
            scene["levels_after"] = level_diffs(f, dict(zip(names, after)), [(a, b) for a, b, _ in self.mirror_pairs], chs)
        return Result(
            f, res_ch, pairs,
            dict(zip(names, before)), dict(zip(names, after)),
            sums, lr, rear, list(self.warnings), summary, sums_all, scene,
        )


def optimize(project: Project, responses: list, progress=None, gains: dict = None) -> Result:
    """gains — результат prepare_levels (уже применён к responses); попадает в Result и в задержки не влияет."""
    res = Optimizer(project, responses, progress).run()
    if gains:
        res.gains = gains
        res.warnings.extend(gains.get("warnings", []))
        for c, g in zip(res.channels, gains["channels"]):
            c.gain_db = float(g["gain_db"])
    return res


def prepare_levels(project: Project, responses: list, progress=None, mmm_grid=None):
    """Если включён расчёт gain: считает уровни (по MMM, иначе по замеру в точке) и масштабирует responses.

    Возвращает (responses, gains|None). Gain применяется ДО оптимизации, чтобы сложение полос на кроссоверах
    считалось при итоговых уровнях.
    """
    from .levels import band_level_db, channel_band, compute_gains, read_target, target_on_grid
    from .rew_io import load_measurement, to_grid_mag

    s = project.settings
    if not getattr(s, "auto_gain", False):
        return responses, None
    chs = [c for c in project.channels if c.enabled]
    target = read_target(s.target_file) if s.target_file else None
    grid = responses[0].f
    lvl, src, mmm_mag = [], [], []
    for k_ch, (c, r) in enumerate(zip(chs, responses)):
        if mmm_grid is not None and mmm_grid[k_ch] is not None:  # MMM уже обработан вызывающим (кроссоверы + EQ применены)
            gr = mmm_grid[k_ch]
            lvl.append(gr)
            mmm_mag.append(gr.mag)
            src.append("mmm")
        elif mmm_grid is not None:
            lvl.append(r)
            mmm_mag.append(None)
            src.append("fixed")
        elif c.mmm_file:
            try:
                gr = scale_level(to_grid_mag(load_measurement(c.mmm_file, c.mmm_index, need_phase=False), grid), c.level_offset_db())
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"Канал «{c.name}», замер MMM: {e}") from e
            if getattr(c, "bypass", False):  # MMM тоже снят без фильтров — накладываем фильтры канала
                gr = apply_virtual_filters(gr, c)
            lvl.append(gr)
            mmm_mag.append(gr.mag)
            src.append("mmm")
        else:
            lvl.append(r)
            mmm_mag.append(None)
            src.append("fixed")
    t_db0 = target_on_grid(grid, target)
    out, warns, quiet = compute_gains(chs, lvl, src, s, target)
    scaled = []
    g_rel = [float(g["gain_db"]) for g in out]
    for c, r, g, src_k, lv in zip(chs, responses, out, src, lvl):
        align = 0.0
        if src_k == "mmm":  # уровень задаёт MMM (усреднение по позициям): свип в точке подгоняем к его уровню в полосе
            lo, hi = channel_band(c)
            align = band_level_db(grid, lv.mag, t_db0, lo, hi) - band_level_db(grid, r.mag, t_db0, lo, hi)
            align = float(np.clip(align, -30.0, 30.0))
            g["sweep_align_db"] = round(align, 2)
        k = 10 ** ((g["gain_db"] + align) / 20.0)  # приращение относительно замера
        g["gain_db"] = round(g["gain_db"] + float(getattr(c, "base_gain_db", 0.0)), 3)  # абсолютное значение для DSP
        scaled.append(GridResponse(r.f, r.mag * k, r.phi, r.bulk_delay_s, r.phimin, getattr(r, "meta", None), getattr(r, "ext", None)))
    t_db = target_on_grid(grid, target)
    info = {"channels": out, "quietest": quiet, "warnings": warns,
            "target_db": None if target is None else _round_list(t_db),
            # служебное для второго прохода (в JSON не уходит)
            "_mmm": mmm_mag, "_g_rel": g_rel, "_t_db": t_db, "_raw": [g["level_db"] for g in out]}
    return scaled, info


def finalize_levels(project: Project, scaled: list, info: dict, result):
    """Второй проход gain: подгоняет gain так, чтобы СУММА фронтальных каналов лежала на целевой кривой.

    Уровень цели задаёт самый тихий фронтальный излучатель (наибольший gain = 0 dB), остальные подстраиваются.
    Возвращает (responses, info) с новыми gain либо None, если gain не изменились (повторная оптимизация не нужна).
    """
    from .levels import fit_sum_to_target

    s = project.settings
    chs = [c for c in project.channels if c.enabled]
    H = [result.resp_after[c.name] for c in chs]
    f = np.asarray(result.f)
    M = []
    for c, m_raw, g1 in zip(chs, info["_mmm"], info["_g_rel"]):
        M.append(None if m_raw is None else m_raw * 10 ** (g1 / 20.0))
    G, fit, warns = fit_sum_to_target(f, chs, H, M, info["_t_db"], s, info["_raw"], info["_g_rel"])
    g1 = np.asarray(info["_g_rel"], float)
    if np.max(np.abs(G - g1)) < 1e-6:
        info["fit"] = fit
        return None
    out = []
    new_scaled = []
    for c, r, g, gn, go in zip(chs, scaled, info["channels"], G, g1):
        d = dict(g)
        d["gain_db"] = round(float(gn) + float(getattr(c, "base_gain_db", 0.0)), 3)
        out.append(d)
        k = 10 ** ((gn - go) / 20.0)
        new_scaled.append(GridResponse(r.f, r.mag * k, r.phi, r.bulk_delay_s, r.phimin, getattr(r, "meta", None), getattr(r, "ext", None)))
    quiet = chs[int(np.argmax([gn if c.driver != "rear_fill" else -1e9 for c, gn in zip(chs, G)]))].name
    new = dict(info)
    new.update(channels=out, quietest=quiet, warnings=list(info["warnings"]) + warns, fit=fit,
               _g_rel=[float(x) for x in G], target_offset_db=fit["offset_db"])
    return new_scaled, new


def _round_list(a, nd=2):
    return [round(float(x), nd) for x in a]
