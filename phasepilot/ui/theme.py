"""Оформление Stagewright: две палитры (светлая «Лист» и тёмная «Ночь»), шрифты и таблица стилей Qt.

Замысел: рабочее место настройщика — тихий нейтральный фон, один цвет действия (хвойно-бирюзовый, как экран осциллографа),
каналы различаются по стороне (левый — кобальт, правый — кирпичный), предупреждения — янтарные.
Цвет всегда сопровождается словом или формой, поэтому интерфейс читается и без различения оттенков.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

PALETTES = {
    "light": dict(
        bg="#E9ECF1", surface="#FFFFFF", raised="#F3F5F8", ink="#141A22", muted="#5B6673", line="#CDD4DD",
        accent="#1F5FD6", accent_hover="#1749A8", accent_soft="#DCE8FB", on_accent="#FFFFFF",
        ok="#0E8A55", ok_soft="#D7F2E4", warn="#9A5B00", warn_soft="#FBEBCB", err="#C02A3D", err_soft="#FADCE0",
        side_l="#1F5FD6", side_r="#C8472A", side_c="#5B6673", before="#8A95A3", rear="#C9780F",
        panel="#FFFFFF", glow="#1F5FD6",
        drv_tweeter="#D61F7A", drv_midrange="#B77700", drv_midbass="#C8530E", drv_woofer="#0B87A3",
        drv_fullrange="#5B6673", drv_sub="#7A3FE0", drv_rear="#3E9A1B",
    ),
    # «Студия»: графит, одна яркая синяя акцентная линия и насыщенные цвета состояний/типов излучателей
    "dark": dict(
        bg="#0F1013", surface="#1D2026", raised="#272B33", ink="#F3F5F9", muted="#9EA7B6", line="#343A45",
        accent="#5B9BFF", accent_hover="#86B6FF", accent_soft="#162B4D", on_accent="#06101F",
        ok="#3DE394", ok_soft="#10382A", warn="#FFB629", warn_soft="#3F2D07", err="#FF5C70", err_soft="#44151C",
        side_l="#5B9BFF", side_r="#FF8060", side_c="#9EA7B6", before="#7C8696", rear="#7BE35A",
        panel="#171A1F", glow="#5B9BFF",
        drv_tweeter="#FF5FA8", drv_midrange="#FFC53D", drv_midbass="#FF8A3D", drv_woofer="#38D6EE",
        drv_fullrange="#C3CBD9", drv_sub="#B08AFF", drv_rear="#7BE35A",
    ),
}

_current = {"name": "dark", "body": "Segoe UI", "display": "Segoe UI"}


def colors(name: str | None = None) -> dict:
    return PALETTES[name or _current["name"]]


def current() -> str:
    return _current["name"]


def pick_fonts() -> tuple[str, str]:
    have = set(QFontDatabase.families())
    body = next((f for f in ("Segoe UI Variable Text", "Segoe UI", "Noto Sans", "Ubuntu", "DejaVu Sans") if f in have), "")
    display = next((f for f in ("Bahnschrift", "Segoe UI Semibold", "Noto Sans", "DejaVu Sans") if f in have), body)
    return body or QFont().family(), display or QFont().family()


def display_font(size_pt: float, weight=QFont.DemiBold) -> QFont:
    f = QFont(_current["display"])
    f.setPointSizeF(size_pt)
    f.setWeight(weight)
    return f


def _palette(p: dict) -> QPalette:
    pal = QPalette()
    c = QColor
    pal.setColor(QPalette.Window, c(p["bg"]))
    pal.setColor(QPalette.WindowText, c(p["ink"]))
    pal.setColor(QPalette.Base, c(p["surface"]))
    pal.setColor(QPalette.AlternateBase, c(p["raised"]))
    pal.setColor(QPalette.Text, c(p["ink"]))
    pal.setColor(QPalette.Button, c(p["surface"]))
    pal.setColor(QPalette.ButtonText, c(p["ink"]))
    pal.setColor(QPalette.Highlight, c(p["accent"]))
    pal.setColor(QPalette.HighlightedText, c(p["on_accent"]))
    pal.setColor(QPalette.ToolTipBase, c(p["ink"]))
    pal.setColor(QPalette.ToolTipText, c(p["surface"]))
    pal.setColor(QPalette.PlaceholderText, c(p["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.Text, c(p["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, c(p["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, c(p["muted"]))
    return pal


def stylesheet(p: dict, body: str, display: str) -> str:
    return f"""
* {{ font-family: "{body}"; }}
QMainWindow, QDialog {{ background: {p['bg']}; }}
QWidget#workspace {{ background: {p['panel']}; border: 1px solid {p['line']}; border-radius: 12px; }}
QWidget#header {{ background: {p['bg']}; border-bottom: 1px solid {p['line']}; }}
QWidget#rail {{ background: {p['bg']}; }}
QWidget#footer {{ background: {p['panel']}; border-top: 1px solid {p['line']}; border-bottom-left-radius: 12px; border-bottom-right-radius: 12px; }}
QLabel {{ background: transparent; color: {p['ink']}; }}
QLabel[role="title"] {{ font-family: "{display}"; font-size: 20pt; font-weight: 600; }}
QLabel[role="lead"] {{ color: {p['muted']}; font-size: 10.5pt; }}
QLabel[role="h3"] {{ font-family: "{display}"; font-size: 11.5pt; font-weight: 600; }}
QLabel[role="muted"] {{ color: {p['muted']}; }}
QLabel[role="brandname"] {{ font-family: "{display}"; font-size: 15.5pt; font-weight: 700; color: {p['ink']}; letter-spacing: 0.3px; }}
QLabel[role="brand"] {{ font-family: "{display}"; font-size: 15pt; font-weight: 700; color: {p['accent']}; }}
QLabel[role="kpi"] {{ font-family: "{display}"; font-size: 26pt; font-weight: 700; }}
QLabel[role="kpi"][status="ok"] {{ color: {p['ok']}; }}
QLabel[role="kpi"][status="warn"] {{ color: {p['warn']}; }}
QLabel[role="kpi"][status="err"] {{ color: {p['err']}; }}
QLabel[role="kpiname"] {{ color: {p['muted']}; }}
QLabel[role="hint"] {{ color: {p['muted']}; }}
QFrame[role="rule"] {{ background: {p['line']}; max-height: 1px; min-height: 1px; border: none; }}
QFrame[role="vrule"] {{ background: {p['line']}; max-width: 1px; min-width: 1px; border: none; }}

QLabel[chip="ok"] {{ background: {p['ok_soft']}; color: {p['ok']}; border: 1px solid {p['ok']}; border-radius: 10px; padding: 2px 10px; font-weight: 600; }}
QLabel[chip="warn"] {{ background: {p['warn_soft']}; color: {p['warn']}; border: 1px solid {p['warn']}; border-radius: 10px; padding: 2px 10px; font-weight: 600; }}
QLabel[chip="err"] {{ background: {p['err_soft']}; color: {p['err']}; border: 1px solid {p['err']}; border-radius: 10px; padding: 2px 10px; font-weight: 600; }}
QLabel[chip="idle"] {{ background: {p['raised']}; color: {p['muted']}; border-radius: 9px; padding: 2px 9px; }}
QLabel[chip="side_L"] {{ background: {p['side_l']}; color: {p['on_accent']}; border-radius: 4px; padding: 1px 6px; font-weight: 600; }}
QLabel[chip="side_R"] {{ background: {p['side_r']}; color: {p['on_accent']}; border-radius: 4px; padding: 1px 6px; font-weight: 600; }}
QLabel[chip="side_C"] {{ background: {p['side_c']}; color: {p['on_accent']}; border-radius: 4px; padding: 1px 6px; font-weight: 600; }}

QFrame[role="banner"][kind="ok"] {{ background: {p['ok_soft']}; border: 1px solid {p['ok']}; border-radius: 8px; }}
QFrame[role="banner"][kind="warn"] {{ background: {p['warn_soft']}; border: 1px solid {p['warn']}; border-radius: 8px; }}
QFrame[role="banner"][kind="err"] {{ background: {p['err_soft']}; border: 1px solid {p['err']}; border-radius: 8px; }}
QFrame[role="banner"][kind="info"] {{ background: {p['accent_soft']}; border: 1px solid {p['accent']}; border-radius: 8px; }}
QFrame[role="banner"] QLabel {{ background: transparent; }}

QFrame[role="slot"] {{ background: {p['raised']}; border: 1px dashed {p['line']}; border-radius: 8px; }}
QFrame[role="slot"][filled="true"] {{ background: {p['surface']}; border: 1px solid {p['line']}; }}
QFrame[role="slot"][drag="true"] {{ border: 1px solid {p['accent']}; background: {p['accent_soft']}; }}
QPushButton[kind="tile"] {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 12px; padding: 10px 14px; text-align: left; color: {p['ink']}; }}
QPushButton[kind="tile"]:hover {{ border-color: {p['accent']}; background: {p['accent_soft']}; }}
QFrame[role="tile"] {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 12px; }}
QFrame[role="card"] {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 12px; }}
QFrame[role="card"][status="ok"] {{ border-color: {p['ok']}; }}
QFrame[role="card"][status="warn"] {{ border-color: {p['warn']}; }}
QFrame[role="card"][status="err"] {{ border-color: {p['err']}; }}
QFrame[role="tile"]:hover {{ border-color: {p['accent']}; }}

QPushButton {{ background: {p['surface']}; color: {p['ink']}; border: 1px solid {p['line']}; border-radius: 7px; padding: 6px 14px; }}
QPushButton:hover {{ border-color: {p['accent']}; color: {p['accent']}; }}
QPushButton:pressed {{ background: {p['accent_soft']}; }}
QPushButton:disabled {{ color: {p['muted']}; background: {p['raised']}; border-color: {p['line']}; }}
QPushButton:focus {{ border: 2px solid {p['accent']}; padding: 5px 13px; }}
QPushButton[kind="primary"] {{ background: {p['accent']}; color: {p['on_accent']}; border: 1px solid {p['accent']}; font-weight: 600; padding: 8px 20px; }}
QPushButton[kind="primary"]:hover {{ background: {p['accent_hover']}; border-color: {p['accent_hover']}; color: {p['on_accent']}; }}
QPushButton[kind="primary"]:disabled {{ background: {p['raised']}; color: {p['muted']}; border-color: {p['line']}; }}
QPushButton[kind="flat"] {{ background: transparent; border: none; color: {p['muted']}; padding: 6px 10px; border-radius: 7px; }}
QPushButton[kind="flat"]:hover {{ background: {p['raised']}; }}
QPushButton[kind="flat"]:hover {{ color: {p['accent']}; }}
QPushButton[kind="link"] {{ background: transparent; border: none; color: {p['accent']}; padding: 2px 4px; text-align: left; }}
QPushButton[kind="link"]:hover {{ text-decoration: underline; }}
QPushButton[seg="true"] {{ border-radius: 0; padding: 6px 16px; margin-left: -1px; }}
QPushButton[seg="true"]:checked {{ background: {p['accent']}; color: {p['on_accent']}; border-color: {p['accent']}; }}
QPushButton[seg="first"] {{ border-top-left-radius: 7px; border-bottom-left-radius: 7px; border-top-right-radius: 0; border-bottom-right-radius: 0; padding: 6px 16px; }}
QPushButton[seg="last"] {{ border-top-right-radius: 7px; border-bottom-right-radius: 7px; border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 6px 16px; margin-left: -1px; }}
QPushButton[seg="first"]:checked, QPushButton[seg="last"]:checked {{ background: {p['accent']}; color: {p['on_accent']}; border-color: {p['accent']}; }}
QToolButton[role="fold"] {{ background: transparent; border: none; color: {p['ink']}; font-weight: 600; padding: 4px 2px; }}
QToolButton[role="fold"]:hover {{ color: {p['accent']}; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {p['surface']}; color: {p['ink']}; border: 1px solid {p['line']}; border-radius: 7px; padding: 5px 8px; selection-background-color: {p['accent']}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 2px solid {p['accent']}; padding: 4px 7px; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ background: {p['raised']}; color: {p['muted']}; }}
QComboBox QAbstractItemView {{ background: {p['surface']}; color: {p['ink']}; selection-background-color: {p['accent_soft']}; selection-color: {p['ink']}; border: 1px solid {p['line']}; }}
QCheckBox, QRadioButton {{ spacing: 8px; color: {p['ink']}; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; border: 2px solid {p['muted']}; background: {p['surface']}; }}
QCheckBox::indicator {{ border-radius: 5px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {p['accent']}; }}
QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; image: url({check_icon(p['on_accent'])}); }}
QRadioButton::indicator:checked {{ background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {p['accent']}, stop:0.5 {p['accent']}, stop:0.6 {p['surface']}, stop:1 {p['surface']}); border-color: {p['accent']}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QSlider::groove:horizontal {{ height: 4px; background: {p['line']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p['surface']}; border: 2px solid {p['accent']}; width: 14px; height: 14px; margin: -7px 0; border-radius: 9px; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 8px 10px; border-radius: 8px; color: {p['ink']}; }}
QListWidget::item:hover {{ background: {p['raised']}; }}
QListWidget::item:selected {{ background: {p['accent_soft']}; color: {p['ink']}; border: 1px solid {p['accent']}; }}

QTableWidget {{ background: {p['surface']}; alternate-background-color: {p['raised']}; border: 1px solid {p['line']}; border-radius: 8px; gridline-color: {p['line']}; selection-background-color: {p['accent_soft']}; selection-color: {p['ink']}; }}
QHeaderView::section {{ background: {p['raised']}; color: {p['ink']}; border: none; border-bottom: 1px solid {p['line']}; padding: 6px 8px; font-weight: 600; }}
QPlainTextEdit {{ background: {p['surface']}; color: {p['ink']}; border: 1px solid {p['line']}; border-radius: 8px; padding: 6px; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {p['line']}; }}
QTabBar::tab {{ background: transparent; color: {p['muted']}; padding: 8px 16px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p['ink']}; border-bottom: 2px solid {p['accent']}; font-weight: 600; }}
QTabBar::tab:hover {{ color: {p['accent']}; }}

QProgressBar {{ background: {p['raised']}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 4px; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p['line']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {p['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p['line']}; border-radius: 4px; min-width: 30px; }}
QStatusBar {{ background: {p['bg']}; color: {p['muted']}; }}
QToolTip {{ background: {p['ink']}; color: {p['surface']}; border: none; padding: 4px 8px; }}
"""


def check_icon(color: str) -> str:
    """Галочка для QCheckBox (stylesheet принимает только файл): SVG во временной папке, путь с прямыми слэшами."""
    import os
    import tempfile

    path = os.path.join(tempfile.gettempdir(), f"stagewright_check_{color.lstrip('#')}.svg")
    try:
        if not os.path.isfile(path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    except OSError:
        return ""
    return path.replace("\\", "/")


def apply(app: QApplication, name: str = "light") -> None:
    """Применяет тему ко всему приложению (можно вызывать повторно для переключения)."""
    from . import charts

    body, display = pick_fonts()
    _current.update(name=name, body=body, display=display)
    p = PALETTES[name]
    app.setStyle("Fusion")
    app.setPalette(_palette(p))
    f = QFont(body)
    f.setPointSizeF(10.0)
    app.setFont(f)
    app.setStyleSheet(stylesheet(p, body, display))
    charts.C_BEFORE, charts.C_AFTER, charts.C_REAR = p["before"], p["accent"], p["rear"]
