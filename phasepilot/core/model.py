"""Модель проекта: каналы, фильтры, настройки расчёта."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

SIDES = {"L": "Лево", "R": "Право", "C": "Центр / общий"}
DRIVERS = {
    "tweeter": "Твитер",
    "midrange": "Мидрейндж",
    "midbass": "Мидбас",
    "woofer": "Вуфер",
    "fullrange": "Широкополосный",
    "subwoofer": "Сабвуфер",
    "rear_fill": "Rear fill (тыл)",
}
FILTER_KINDS = {
    "none": "нет",
    "butterworth": "Баттерворт",
    "linkwitz_riley": "Линквиц-Райли",
    "bessel": "Бессель",
}
SLOPES = (6, 12, 18, 24, 30, 36, 42, 48)
ROT_MODES = {
    "a10d": "Awave A10D (по замерам: all-pass 2-го порядка, частота зависит от угла)",
    "allpass": "All-pass 1-го порядка на частоте среза канала (обобщённая)",
    "constant": "Постоянный сдвиг фазы на всех частотах (обобщённая)",
}


@dataclass
class FilterSpec:
    kind: str = "none"
    freq: float = 1000.0
    slope: int = 24

    @property
    def active(self) -> bool:
        return self.kind != "none" and self.freq > 0


@dataclass
class Channel:
    name: str = "Канал"
    side: str = "L"
    driver: str = "fullrange"
    file: str = ""
    meas_index: int = -1  # для .mdat: номер измерения внутри файла (-1 = обычный текстовый файл)
    enabled: bool = True
    mmm_file: str = ""  # замер по методу MMM (усреднение по позициям) — только для уровней/gain
    mmm_index: int = -1
    bypass: bool = False  # замер снят без фильтров DSP: hp/lp применяются программно (виртуально)
    hp: FilterSpec = field(default_factory=FilterSpec)
    lp: FilterSpec = field(default_factory=FilterSpec)
    # Настройки DSP, при которых снят замер
    base_delay_ms: float = 0.0
    base_pol: int = 0
    base_rot: float = 0.0
    base_gain_db: float = 0.0  # gain в DSP на момент замера (уже содержится в замере)
    # --- версия 1.0: желаемые АКУСТИЧЕСКИЕ кроссоверы (что должно получиться на выходе излучателя) ---
    xo_hp: "FilterSpec" = field(default_factory=lambda: FilterSpec())
    xo_lp: "FilterSpec" = field(default_factory=lambda: FilterSpec())
    rot_anchor_hz: float = 0.0  # 0 = авто
    # Сколько выходов DSP играет на этот излучатель при замере и в работе. Типичный случай — сабвуфер: замер с одного
    # канала (чтобы микрофон не клипнул), а в машине он подключён на два. Когерентный выигрыш = 20·log10(use/meas) дБ.
    meas_ch: int = 1
    use_ch: int = 1

    def level_offset_db(self) -> float:
        import math
        m, u = max(1, int(self.meas_ch)), max(1, int(self.use_ch))
        return 20.0 * math.log10(u / m)

    def anchor(self) -> float:
        if self.rot_anchor_hz > 0:
            return self.rot_anchor_hz
        if self.hp.active:
            return self.hp.freq
        if self.lp.active:
            return self.lp.freq
        return 1000.0

    def passband(self, lo: float = 20.0, hi: float = 20000.0):
        return (
            max(lo, self.hp.freq) if self.hp.active else lo,
            min(hi, self.lp.freq) if self.lp.active else hi,
        )


@dataclass
class Settings:
    delay_step_ms: float = 0.02
    delay_max_ms: float = 15.0
    rot_step_deg: float = 6.0
    rot_max_deg: float = 354.0  # 360° эквивалентно 0°
    rot_mode: str = "a10d"
    use_rotation: bool = True  # False: оптимизатор использует только задержку и полярность
    rot_params: object = None  # [F0, T, Q] — откалиброванная модель a10d (None = по умолчанию)
    scene_priority: float = 0.7  # 0..1
    lr_bias_ms: float = 0.0  # желаемая (R − L) разница прихода
    lr_band_lo: float = 80.0
    lr_band_hi: float = 1600.0
    rear_lag_min_ms: float = 1.5
    rear_lag_max_ms: float = 4.0
    rear_band_lo: float = 100.0
    rear_band_hi: float = 500.0
    auto_gain: bool = False  # рассчитывать gain каналов (по целевой кривой и самому тихому излучателю)
    target_file: str = ""  # целевая кривая (текст: частота, dB); пусто = плоская
    rear_offset_db: float = -6.0  # желаемый уровень rear fill относительно фронта
    gain_step_db: float = 0.5  # шаг регулировки gain в DSP
    gain_max_cut_db: float = 24.0
    grid_ppo: int = 96
    n_starts: int = 4  # число стартов поиска (первый — по приходам, остальные — случайные с фиксированным seed)
    search_seed: int = 0
    n_finalists: int = 2
    polish: bool = True
    # --- версия 1.0: профиль DSP и режимы автонастройки ---
    fs_hz: float = 48000.0
    peq_bands: int = 31  # число секций PEQ на канал (проверьте по вашему DSP)
    peq_f_min: float = 20.0
    peq_f_max: float = 20000.0
    peq_gain_min: float = -15.0
    peq_gain_max: float = 15.0
    peq_gain_step: float = 0.1
    peq_q_min: float = 0.3
    peq_q_max: float = 15.0
    peq_q_step: float = 0.01
    peq_q_type: str = "rbj"  # rbj | classic | symmetric
    peq_shelves: bool = True  # использовать LS/HS
    eq_tol_db: float = 1.5  # допуск совпадения канала с целевой формой (±dB) в рабочей полосе
    eq_refine: int = 0  # проходов уточнения EQ по реальной СУММЕ каналов (замкнутый контур); 0 — только по каналам
    clip_mode: str = "strict"  # strict: gain + ‖h‖₁ ≤ −margin (клип невозможен на любом сигнале); tone: по пику АЧХ (только синус)
    eq_power_budget_db: float = 1.0  # допустимый прирост мощности усилителя от EQ на программном сигнале (розовый шум, НЧ-огр.)
    eq_exc_budget_db: float = 1.5  # допустимый прирост «энергии хода» диффузора (вес 1/f⁴)
    eq_t60_max_s: float = 0.5  # макс. время затухания 60 dB для бустов (как в REW)
    clip_margin_db: float = 0.5  # запас до 0 dBFS: gain + пик фильтров канала ≤ −margin
    eq_mode: str = "parametric"  # "graphic31" — 31-полосный (1/3 окт., ISO) или "parametric" — свободные секции PEQ
    use_allpass: bool = False  # использовать all-pass (только если DSP его поддерживает)
    allpass_max: int = 1  # не более N all-pass на канал
    auto_xo: bool = True  # подбирать цифровые кроссоверы по желаемым акустическим
    auto_eq: bool = True  # подбирать PEQ по целевой кривой
    eq_max_boost_db: float = 6.0  # потолок суммарного буста PEQ (запас по мощности/искажениям)
    eq_smooth_oct: float = 6.0  # сглаживание АЧХ перед подгонкой: 1/N октавы
    xo_types: tuple = ("butterworth", "linkwitz_riley", "bessel")


@dataclass
class Project:
    name: str = "Новый проект"
    channels: list = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())

    @staticmethod
    def _build(cls, data: dict):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    @classmethod
    def from_dict(cls, d: dict) -> "Project":
        chans = []
        for cd in d.get("channels", []):
            cd = dict(cd)
            cd["hp"] = cls._build(FilterSpec, cd.get("hp", {}))
            cd["lp"] = cls._build(FilterSpec, cd.get("lp", {}))
            cd["xo_hp"] = cls._build(FilterSpec, cd.get("xo_hp", {}))
            cd["xo_lp"] = cls._build(FilterSpec, cd.get("xo_lp", {}))
            chans.append(cls._build(Channel, cd))
        return cls(
            name=d.get("name", "Проект"),
            channels=chans,
            settings=cls._build(Settings, d.get("settings", {})),
        )

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def preset_channels(key: str):
    """Шаблоны набора каналов (фильтры — типовые, пользователь правит под себя)."""

    def F(kind, f, s):
        return FilterSpec(kind, float(f), int(s))

    none = FilterSpec()
    out = []
    three_way = key in ("3way_rear_sub2", "3way_rear_sub1")
    if key in ("3way_rear_sub2", "3way_rear_sub1", "2way_rear_sub1"):
        for side, nm in (("L", "лев"), ("R", "прав")):
            if three_way:
                out.append(Channel(f"Твитер {nm}", side, "tweeter", hp=F("linkwitz_riley", 3000, 24)))
                out.append(Channel(f"Мид {nm}", side, "midrange", hp=F("linkwitz_riley", 300, 24), lp=F("linkwitz_riley", 3000, 24)))
                out.append(Channel(f"Вуфер {nm}", side, "woofer", hp=F("linkwitz_riley", 70, 24), lp=F("linkwitz_riley", 300, 24)))
            else:
                out.append(Channel(f"Твитер {nm}", side, "tweeter", hp=F("linkwitz_riley", 3000, 24)))
                out.append(Channel(f"Мидбас {nm}", side, "midbass", hp=F("linkwitz_riley", 70, 24), lp=F("linkwitz_riley", 3000, 24)))
        for side, nm in (("L", "лев"), ("R", "прав")):
            out.append(Channel(f"Rear fill {nm}", side, "rear_fill", hp=F("butterworth", 150, 12), lp=F("butterworth", 5000, 12)))
        if key == "3way_rear_sub2":
            out.append(Channel("Саб лев", "L", "subwoofer", lp=F("linkwitz_riley", 70, 24)))
            out.append(Channel("Саб прав", "R", "subwoofer", lp=F("linkwitz_riley", 70, 24)))
        else:
            out.append(Channel("Саб", "C", "subwoofer", lp=F("linkwitz_riley", 70, 24)))
    return out
