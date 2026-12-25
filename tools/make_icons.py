"""Генерация файлов бренда из кода phasepilot/ui/brand.py: assets/stagewright.ico, PNG и SVG-логотипы.
Запуск: QT_QPA_PLATFORM=offscreen python tools/make_icons.py   (нужны PySide6 и Pillow)."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, QSize, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QPainterPath  # noqa: E402
from PySide6.QtSvg import QSvgGenerator  # noqa: E402

from phasepilot.ui import brand  # noqa: E402

app = QGuiApplication.instance() or QGuiApplication([])
OUT = os.path.join(ROOT, "assets")
os.makedirs(OUT, exist_ok=True)


def render(size, tile=True):
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    brand.draw_mark(p, QRectF(0, 0, size, size), tile=tile)
    p.end()
    return img


def png_bytes(img):
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(ba)


# PNG и ICO
from PIL import Image  # noqa: E402
import io  # noqa: E402

sizes = (16, 24, 32, 48, 64, 128, 256)
imgs = []
for s in sizes:
    im = Image.open(io.BytesIO(png_bytes(render(s)))).convert("RGBA")
    imgs.append(im)
imgs[-1].save(os.path.join(OUT, "stagewright.ico"), sizes=[(s, s) for s in sizes], append_images=imgs[:-1])
render(512).save(os.path.join(OUT, "stagewright-512.png"))
render(1024, tile=False).save(os.path.join(OUT, "logo-mark-transparent.png"))


# SVG: знак
def svg(path, w, h, draw):
    g = QSvgGenerator()
    g.setFileName(path)
    g.setSize(QSize(w, h))
    g.setViewBox(QRectF(0, 0, w, h))
    g.setTitle("Stagewright")
    p = QPainter(g)
    draw(p)
    p.end()


svg(os.path.join(OUT, "logo-mark.svg"), 256, 256, lambda p: brand.draw_mark(p, QRectF(0, 0, 256, 256)))

# SVG: знак + название (текст → контуры, чтобы не зависеть от шрифта)
fam = next((f for f in ("Poppins", "Montserrat", "Noto Sans", "DejaVu Sans") if f in QFontDatabase.families()), "DejaVu Sans")


def lockup(p, dark_text="#F4F8FF"):
    brand.draw_mark(p, QRectF(0, 0, 160, 160))
    f = QFont(fam)
    f.setPixelSize(96)
    f.setWeight(QFont.Bold)
    f.setLetterSpacing(QFont.AbsoluteSpacing, -1.5)
    path = QPainterPath()
    path.addText(196, 112, f, brand.NAME)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(dark_text))
    p.drawPath(path)
    f2 = QFont(fam)
    f2.setPixelSize(22)
    p2 = QPainterPath()
    p2.addText(200, 146, f2, brand.TAGLINE)
    p.setBrush(QColor("#9EA7B6"))
    p.drawPath(p2)


svg(os.path.join(OUT, "logo.svg"), 960, 160, lambda p: lockup(p))
img = QImage(960, 160, QImage.Format_ARGB32)
img.fill(QColor("#0F1013"))
pp = QPainter(img)
lockup(pp)
pp.end()
img.save(os.path.join(OUT, "logo-dark.png"))
print("готово:", sorted(os.listdir(OUT)), "шрифт логотипа:", fam)
