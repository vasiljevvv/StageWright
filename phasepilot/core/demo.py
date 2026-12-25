"""Синтетические замеры в формате экспорта REW (Freq / SPL / Phase) — для демо и тестов."""
from __future__ import annotations

import os

import numpy as np

from .dsp import filter_response
from .model import Channel, Project, preset_channels
from .rew_io import make_grid

C_SOUND = 343.0
LOOPBACK_MS = 0.6  # постоянная латентность интерфейса, как при loopback-референсе

# имя канала -> (расстояние до уха, м; уровень, dB; fs драйвера, Hz; инверсия проводки)
_GEOM = {
    "Твитер лев": (0.90, -3.0, 1500, False),
    "Мид лев": (1.00, 0.0, 150, False),
    "Вуфер лев": (1.05, 1.0, 45, False),
    "Твитер прав": (1.15, -3.0, 1500, False),
    "Мид прав": (1.30, 0.0, 150, False),
    "Вуфер прав": (1.35, 1.0, 45, True),   # намеренно перевёрнутая проводка
    "Rear fill лев": (1.60, -8.0, 120, False),
    "Rear fill прав": (1.90, -8.0, 120, False),
    "Саб лев": (2.30, 2.0, 28, False),
    "Саб прав": (2.40, 2.0, 28, False),
    "Саб": (2.35, 2.0, 28, False),
    "Мидбас лев": (1.02, 0.0, 60, False),
    "Мидбас прав": (1.32, 0.0, 60, False),
}


def _driver_hp(f, fs, q=0.7):
    s = 1j * f / fs
    return s * s / (s * s + s / q + 1.0)


def synth_channel(ch: Channel, f, dist_m, level_db, fs, invert, extra_delay_ms=0.0):
    h = np.ones_like(f, dtype=complex)
    h *= _driver_hp(f, fs)
    if ch.hp.active:
        h *= filter_response(f, ch.hp.kind, ch.hp.slope, ch.hp.freq, True)
    if ch.lp.active:
        h *= filter_response(f, ch.lp.kind, ch.lp.slope, ch.lp.freq, False)
    h *= 10 ** (level_db / 20.0)
    if invert:
        h *= -1
    t = dist_m / C_SOUND + (LOOPBACK_MS + extra_delay_ms) * 1e-3
    return h * np.exp(-2j * np.pi * f * t)


def write_rew_txt(path, f, h, title="Stagewright synthetic"):
    mag = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    ph = np.degrees(np.angle(h))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"* {title}\n* Freq(Hz)\tSPL(dB)\tPhase(degrees)\n")
        for a, b, c in zip(f, mag, ph):
            fh.write(f"{a:.4f}\t{b:.3f}\t{c:.3f}\n")


def make_demo_project(out_dir: str, preset: str = "3way_rear_sub1") -> Project:
    os.makedirs(out_dir, exist_ok=True)
    f = make_grid(2.0, 20000.0, 48)  # 1/48 окт от 2 Hz, как в реальном экспорте REW
    chans = preset_channels(preset)
    for ch in chans:
        dist, lvl, fs, inv = _GEOM[ch.name]
        h = synth_channel(ch, f, dist, lvl, fs, inv)
        path = os.path.join(out_dir, ch.name.replace(" ", "_") + ".txt")
        write_rew_txt(path, f, h, ch.name)
        ch.file = path
    return Project(name="Демо: 3-way + rear fill + саб", channels=chans)


# ---------------------------------------------------------------------------
# Демо версии 1.0: СЫРЫЕ замеры без фильтров (свип + MMM) и целевая кривая; желаемые акустические кроссоверы в xo_hp/xo_lp
# ---------------------------------------------------------------------------
def _peak_h(f, f0, q, g_db):
    a = 10 ** (g_db / 40.0)
    s = 1j * f / f0
    return (s * s + s * a / q + 1.0) / (s * s + s / (a * q) + 1.0)


def _lp2(f, f0, q=0.7):
    s = 1j * f / f0
    return 1.0 / (s * s + s / q + 1.0)


# kind -> (natural HP f/Q, natural LP f/Q, [(f0, Q, dB) особенности АЧХ])
_NAT = {
    "tweeter": (1800, 0.7, 24000, 0.7, [(5200, 3.0, -3.5), (9000, 2.0, 4.5), (14000, 3.0, -3.0)]),
    "midrange": (120, 0.7, 6500, 0.8, [(700, 2.0, 3.0), (1900, 3.0, -3.0), (4300, 4.0, 4.0)]),
    "midbass": (55, 0.7, 4200, 0.8, [(180, 1.5, 4.0), (900, 2.5, -3.0), (2500, 4.0, 3.5)]),
    "woofer": (42, 0.8, 1800, 0.8, [(95, 2.0, 5.0), (260, 2.0, -3.5), (800, 3.0, 3.0)]),
    "rear_fill": (110, 0.7, 9000, 0.7, [(300, 2.0, 3.0), (2500, 3.0, -3.0)]),
    "subwoofer": (26, 0.9, 170, 0.8, [(45, 3.0, 4.0), (80, 2.5, 3.5)]),
}


def make_demo_v1(out_dir: str, preset: str = "3way_rear_sub1", seed: int = 11, mmm_noise_db: float = 0.12,
                 sweep_noise_db: float = 0.0, sweep_noise_deg: float = 0.0, dist_scale: float = 1.0, dist_jitter_m: float = 0.0,
                 sub_modes: int = 0, f_lo: float = 2.0, f_hi: float = 20000.0, ppo: int = 48, gap_frac: float = 0.0) -> Project:
    """Демо 1.0: у каждого излучателя два файла — свип (комплексный, точка прослушивания) и MMM (амплитуда, усреднение по позициям)."""
    from .model import FilterSpec

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    f = make_grid(f_lo, f_hi, ppo)
    chans = preset_channels(preset)
    xrng = np.random.default_rng(seed + 777)  # расширенные вариации не трогают основной поток rng (старые сценарии не меняются)
    for ch in chans:
        dist, lvl, _fs, inv = _GEOM[ch.name]
        hpf, hpq, lpf, lpq, feats = _NAT["woofer" if ch.driver == "woofer" else ch.driver if ch.driver in _NAT else "midbass"]
        h = _driver_hp(f, hpf, hpq) * _lp2(f, lpf, lpq)
        for f0, q, g in feats:
            f0 = f0 * float(np.exp(rng.uniform(-0.06, 0.06)))
            h = h * _peak_h(f, f0, q, g + float(rng.uniform(-0.8, 0.8)))
        h = h * 10 ** ((lvl + float(rng.uniform(-2.0, 2.0))) / 20.0) * (-1 if inv else 1)
        if dist_scale != 1.0 or dist_jitter_m:  # размер салона и разброс положения излучателей
            dist = max(0.3, dist * dist_scale + float(xrng.uniform(-dist_jitter_m, dist_jitter_m)))
        if sub_modes and ch.driver == "subwoofer":  # моды салона: пики и провалы на НЧ
            for _ in range(sub_modes):
                fm = float(np.exp(xrng.uniform(np.log(30), np.log(90))))
                h = h * _peak_h(f, fm, float(xrng.uniform(3, 8)), float(xrng.uniform(-6.0, 8.0)))
        t = dist / C_SOUND + LOOPBACK_MS * 1e-3
        sweep = h * np.exp(-2j * np.pi * f * t)
        # в точке прослушивания добавляется интерференционный провал (отражение), которого нет в усреднённом MMM
        fnull = float(np.exp(rng.uniform(np.log(600), np.log(5000))))
        sweep = sweep * (1.0 - 0.55 * np.exp(-0.5 * (np.log2(f / fnull) / 0.05) ** 2))
        if sweep_noise_db > 0 or sweep_noise_deg > 0:  # шум комплексного свипа (для Monte-Carlo); при нуле поток rng не меняется
            nrng = np.random.default_rng(seed * 1000 + len(chans) + int(dist * 100))
            sweep = sweep * 10 ** (nrng.normal(0, sweep_noise_db, len(f)) / 20.0) * np.exp(1j * np.deg2rad(nrng.normal(0, sweep_noise_deg, len(f))))
        mmm_db = 20 * np.log10(np.abs(h)) + rng.normal(0.0, mmm_noise_db, len(f))
        base = ch.name.replace(" ", "_")
        ch.file = os.path.join(out_dir, base + "_sweep.txt")
        keep = np.ones(len(f), bool)
        if gap_frac > 0:  # короткие провалы в данных (несколько подряд идущих точек)
            n_gaps = max(1, int(len(f) * gap_frac / 3))
            for st_ in xrng.integers(5, len(f) - 5, n_gaps):
                keep[st_:st_ + 3] = False
        write_rew_txt(ch.file, f[keep], sweep[keep], ch.name)
        ch.mmm_file = os.path.join(out_dir, base + "_mmm.txt")
        with open(ch.mmm_file, "w", encoding="utf-8") as fh:
            fh.write(f"* {ch.name} MMM\n* Freq(Hz)\tSPL(dB)\tPhase(degrees)\n")
            for a, b in zip(f[keep], mmm_db[keep]):
                fh.write(f"{a:.4f}\t{b:.3f}\t0.0\n")
        ch.xo_hp, ch.xo_lp = ch.hp, ch.lp  # то, что пользователь хочет получить акустически
        ch.hp, ch.lp = FilterSpec(), FilterSpec()
        ch.bypass = True
    tgt = os.path.join(out_dir, "target_house.txt")
    tf = make_grid(20.0, 20000.0, 12)
    td = 4.0 * np.clip(np.log2(100.0 / tf) / 2.3, 0.0, 1.0) - 1.2 * np.clip(np.log2(tf / 2000.0), 0.0, 4.0)  # подъём к НЧ, плавный спад к ВЧ
    with open(tgt, "w", encoding="utf-8") as fh:
        fh.write("* House curve\n")
        for a, b in zip(tf, td):
            fh.write(f"{a:.3f}\t{b:.2f}\n")
    pr = Project(name="Демо 1.0: 3-way + rear fill + саб (сырые замеры)", channels=chans)
    pr.settings.target_file = tgt
    pr.settings.auto_gain = True
    return pr
