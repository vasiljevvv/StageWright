"""Перенос настроек в программу управления DSP — по принципу REW-EQ-CopyPaste-Assistant: скрипт «набирает» значения за пользователя.

Как это работает. DSP-программы (Awave DSP PC Tool и др.) не имеют импорта PEQ, поэтому значения вводятся в поля окна. Stagewright
формирует:
  1) текст в формате REW «Filter Settings» (Filter 1: ON PK Fc … Gain … Q …) — его читают сторонние помощники переноса;
  2) профиль переноса (JSON): какие поля и клавиши нажимать для каждой секции;
  3) скрипт PowerShell (Windows): по каждому каналу просит выбрать канал в DSP-программе и поставить курсор в поле первой секции,
     затем со счётчиком вводит секции клавишами (SendKeys). Esc прерывает. Работает без прав администратора и без доп. программ.
Только чистый Python (без numpy): модуль используется интерфейсом.

Важно: расположение полей в окне DSP-программы зависит от её версии. Встроенный профиль Awave — ШАБЛОН (calibrated=False): его нужно
один раз проверить на «пробном прогоне» в Блокноте и при необходимости поправить порядок клавиш (см. profile_to_json).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

TYPE_REW = {"peak": "PK", "lowshelf": "LS", "highshelf": "HS", "allpass": "AP"}


@dataclass
class TransferProfile:
    name: str = "Generic"
    window_title: str = ""  # часть заголовка окна DSP-программы; пусто — вводим в активное окно
    decimal: str = "."  # десятичный разделитель в полях программы
    type_names: dict = field(default_factory=lambda: dict(TYPE_REW))
    # шаги на каждую секцию: {"field": "type|freq|gain|q"}, {"keys": "{TAB}"}, {"wait": мс}, {"mouse": [dx, dy, "click"]}
    per_band: list = field(default_factory=lambda: [
        {"field": "freq"}, {"keys": "{TAB}"}, {"field": "gain"}, {"keys": "{TAB}"}, {"field": "q"}, {"keys": "{TAB}"}])
    before_channel: list = field(default_factory=list)
    after_channel: list = field(default_factory=list)
    select_all_before_typing: bool = True  # перед вводом значения выделить содержимое поля (Ctrl+A)
    delay_ms: int = 80  # пауза между действиями
    start_delay_s: int = 4  # обратный отсчёт после «OK» перед началом ввода
    calibrated: bool = False
    note: str = ""


def builtin_profiles() -> dict:
    gen = TransferProfile(
        name="Пробный прогон (Блокнот)", window_title="", delay_ms=40, start_delay_s=4, calibrated=True,
        per_band=[{"keys": "Band "}, {"field": "type"}, {"keys": " Fc "}, {"field": "freq"}, {"keys": " Hz Gain "}, {"field": "gain"},
                  {"keys": " dB Q "}, {"field": "q"}, {"keys": "{ENTER}"}],
        select_all_before_typing=False,
        note="Откройте Блокнот, поставьте курсор в пустой документ — программа напечатает секции текстом. Так проверяют порядок и скорость ввода.")
    awave = TransferProfile(
        name="Awave DSP PC Tool (шаблон)", window_title="DSP PC Tool", delay_ms=90, start_delay_s=5, calibrated=False,
        per_band=[{"field": "freq"}, {"keys": "{TAB}"}, {"field": "gain"}, {"keys": "{TAB}"}, {"field": "q"}, {"keys": "{TAB}"}],
        note="ШАБЛОН: порядок полей и клавиш не проверен на вашей версии DSP PC Tool. Сначала сделайте пробный прогон в Блокноте, затем "
             "на одном канале сверьте, что значения попали в нужные поля; при расхождении поправьте профиль (JSON) — шаги per_band.")
    return {"generic": gen, "awave": awave}


def profile_to_json(p: TransferProfile) -> str:
    return json.dumps(asdict(p), ensure_ascii=False, indent=2)


def profile_from_json(text: str) -> TransferProfile:
    d = json.loads(text)
    base = TransferProfile()
    for k, v in d.items():
        if hasattr(base, k):
            setattr(base, k, v)
    for st in base.per_band + base.before_channel + base.after_channel:
        if not isinstance(st, dict) or not ({"field", "keys", "wait", "mouse"} & set(st)):
            raise ValueError(f"Неверный шаг профиля: {st!r}")
    return base


# ---------------------------------------------------------------- форматирование значений
def fmt_value(field_name: str, v: float, decimal: str = ".") -> str:
    """Freq — целые Гц, gain — 0.1 dB, Q — 0.01. Без знака «+» (в SendKeys он служебный)."""
    if field_name == "freq":
        s = f"{int(round(v))}"
    elif field_name == "gain":
        s = f"{v:.1f}"
        if s in ("-0.0",):
            s = "0.0"
    elif field_name == "q":
        s = f"{v:.2f}"
    else:
        s = str(v)
    return s.replace(".", decimal)


_SENDKEYS_SPECIAL = set("+^%~(){}[]")


def sendkeys_escape(text: str) -> str:
    """Экранирует служебные символы SendKeys: + ^ % ~ ( ) { } [ ]."""
    return "".join("{" + ch + "}" if ch in _SENDKEYS_SPECIAL else ch for ch in text)


def _valid_keys(s: str) -> bool:
    return not re.search(r"[\r\n]", s)


# ---------------------------------------------------------------- шаги
def band_steps(p: TransferProfile, band: dict) -> list:
    """Список шагов ввода одной секции: ('keys', '{TAB}') | ('text', '1954') | ('wait', мс) | ('mouse', dx, dy, 'click')."""
    out = []
    for st in p.per_band:
        if "field" in st:
            f = st["field"]
            if f == "type":
                txt = p.type_names.get(band["kind"], band["kind"])
            else:
                key = {"freq": "freq", "gain": "gain_db", "q": "q"}[f]
                txt = fmt_value(f, float(band[key]), p.decimal)
            if p.select_all_before_typing and f != "type":
                out.append(("keys", "^a"))
            out.append(("text", sendkeys_escape(txt)))
        elif "keys" in st:
            out.append(("keys", st["keys"] if st["keys"].startswith(("{", "^", "%", "+")) or "{" in st["keys"] else sendkeys_escape(st["keys"])))
        elif "wait" in st:
            out.append(("wait", int(st["wait"])))
        elif "mouse" in st:
            dx, dy = st["mouse"][0], st["mouse"][1]
            out.append(("mouse", int(dx), int(dy), "click" if len(st["mouse"]) > 2 else "move"))
    return out


def channel_steps(p: TransferProfile, bands: list) -> list:
    steps = []
    for st in p.before_channel:
        steps += band_steps(TransferProfile(per_band=[st], type_names=p.type_names, decimal=p.decimal,
                                            select_all_before_typing=False), {"kind": "peak", "freq": 0, "gain_db": 0, "q": 1})
    for b in bands:
        steps += band_steps(p, b)
    for st in p.after_channel:
        steps += band_steps(TransferProfile(per_band=[st], select_all_before_typing=False), {"kind": "peak", "freq": 0, "gain_db": 0, "q": 1})
    return steps


# ---------------------------------------------------------------- текст REW
def rew_filter_text(channel_name: str, bands: list, version: str = "Stagewright") -> str:
    """Блок в формате REW «Filter Settings» (удобно вставлять в сторонние помощники переноса)."""
    lines = ["Filter Settings file", "", f"Room EQ V5.31 ({version})", f"Notes: {channel_name}", "Equaliser: Generic", ""]
    for i, b in enumerate(bands, 1):
        lines.append(f"Filter {i:>2}: ON  {TYPE_REW.get(b['kind'], 'PK'):<3}  Fc {int(round(b['freq'])):>7} Hz  Gain {b['gain_db']:>6.1f} dB  Q {b['q']:>6.2f}")
    for i in range(len(bands) + 1, 32):
        lines.append(f"Filter {i:>2}: None")
    return "\r\n".join(lines) + "\r\n"


# ---------------------------------------------------------------- PowerShell
def _ps_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def powershell_script(p: TransferProfile, channels: list) -> str:
    """channels: [{'name': ..., 'bands': [...]}]. Возвращает текст .ps1 (сохранять в UTF-8 с BOM)."""
    data = []
    for ch in channels:
        steps = channel_steps(p, ch["bands"])
        data.append({"name": ch["name"], "n": len(ch["bands"]), "steps": [list(s) for s in steps]})
    js = json.dumps(data, ensure_ascii=False)
    return f"""# Stagewright: перенос секций PEQ в программу управления DSP (профиль: {p.name})
# Esc — прервать. Запуск: powershell -ExecutionPolicy Bypass -File <этот файл>
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName Microsoft.VisualBasic
Add-Type @"
using System; using System.Runtime.InteropServices;
public class PPWin {{
  [DllImport("user32.dll")] public static extern short GetAsyncKeyState(int k);
  [DllImport("user32.dll")] public static extern bool GetCursorPos(out POINT p);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint dx, uint dy, uint d, UIntPtr e);
  public struct POINT {{ public int X; public int Y; }}
}}
"@
$delay = {int(p.delay_ms)}
$startDelay = {int(p.start_delay_s)}
$windowTitle = {_ps_str(p.window_title)}
$channels = ConvertFrom-Json {_ps_str(js)}
function Test-Abort {{ return ([PPWin]::GetAsyncKeyState(0x1B) -band 0x8000) -ne 0 }}
$ok = $true
foreach ($ch in $channels) {{
  $msg = "Канал: " + $ch.name + " (секций: " + $ch.n + ")`n`n1. В программе DSP выберите этот канал.`n2. Поставьте курсор в поле ПЕРВОЙ секции.`n3. Нажмите OK — ввод начнётся через $startDelay с. Esc — прервать."
  $r = [System.Windows.Forms.MessageBox]::Show($msg, "Stagewright", "OKCancel", "Information")
  if ($r -ne "OK") {{ $ok = $false; break }}
  for ($i = $startDelay; $i -gt 0; $i--) {{ Start-Sleep -Seconds 1 }}
  if ($windowTitle -ne "") {{ try {{ [Microsoft.VisualBasic.Interaction]::AppActivate($windowTitle) }} catch {{ }} }}
  $origin = New-Object PPWin+POINT
  [void][PPWin]::GetCursorPos([ref]$origin)
  foreach ($s in $ch.steps) {{
    if (Test-Abort) {{ $ok = $false; break }}
    switch ($s[0]) {{
      "keys"  {{ [System.Windows.Forms.SendKeys]::SendWait($s[1]) }}
      "text"  {{ [System.Windows.Forms.SendKeys]::SendWait($s[1]) }}
      "wait"  {{ Start-Sleep -Milliseconds ([int]$s[1]) }}
      "mouse" {{ [void][PPWin]::SetCursorPos($origin.X + [int]$s[1], $origin.Y + [int]$s[2]); if ($s[3] -eq "click") {{ [PPWin]::mouse_event(2,0,0,0,[UIntPtr]::Zero); [PPWin]::mouse_event(4,0,0,0,[UIntPtr]::Zero) }} }}
    }}
    Start-Sleep -Milliseconds $delay
  }}
  if (-not $ok) {{ break }}
}}
if ($ok) {{ [System.Windows.Forms.MessageBox]::Show("Готово. Проверьте значения в программе DSP.", "Stagewright") | Out-Null }}
else {{ [System.Windows.Forms.MessageBox]::Show("Перенос прерван.", "Stagewright") | Out-Null }}
"""
