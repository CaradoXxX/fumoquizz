# editor_panel.py
"""Нижняя панель ролика: скринкаст редактора с файлом catlights.py."""
from __future__ import annotations

import re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL_W, PANEL_H = 1080, 740
FONT_DIR = Path("C:/Windows/Fonts")

CODE = r'''# catlights.py  —  ASCII Christmas cat
# 1080x1180 scene, 14 seconds, 60 fps
from __future__ import annotations
import math
import random
import numpy as np
from ascii import AsciiCanvas, heidi

SECONDS = 14.0
FPS = 60
GLOW = 0.8
W, H = 1080, 1180
SEED = 20251224

CELL = (7, 13)
FONT = "hershey-plain"
DIGITS = "01"

cat = Cat(x=0.47, y=0.45, scale=1.0, seed=SEED)
tree = Tree(x=0.81, y=0.62, height=0.68)
window = Window(x=0.18, y=0.44, panes=4)
garland = Garland(on=cat.chest, bulbs=12, twinkle=2.4)

def build_scene(t: float) -> AsciiCanvas:
    """Собираем кадр из глифов: сначала контур, потом заливка."""
    canvas = AsciiCanvas(W, H, cell=CELL, digits=DIGITS)
    canvas.dark(vignette=0.42)

    with canvas.reveal(0.45, 2.15, sweep="up", glow=GLOW):
        cat.outline(width=1.2)

    with canvas.reveal(1.15, 3.40, sweep="up", dissolve=0.5):
        cat.fill(density=0.90, fur_noise=0.10)

    with canvas.reveal(3.30, 5.00, dissolve=0.9):
        window.draw(moon=True, lights=3)

    with canvas.reveal(3.50, 5.60, dissolve=1.1):
        tree.draw(star=True, ornaments=8, lights=64)

    with canvas.reveal(4.20, 5.30):
        canvas.floor(bands=4)

    if t > 1.80:
        tree.ball(swing=math.sin(t * 1.6) * 5.0)

    cat.bow(color="#c8202f")
    garland.on(cat.chest)
    garland.twinkle(t, speed=3.0)

    if t > 6.55:
        cat.open_eyes(color="#59e06e", blink=3.6)

    if 7.20 < t < 8.60:
        cat.raise_paw(to=tree.ball, glow=1.0)

    if 8.55 < t < 10.05:
        canvas.text("mew!", at=(0.66, 0.36), hue="#ff9ec4", rotate=8)

    if t > 9.35:
        canvas.hearts(count=5, rise=0.06, hue="#ff86a8")

    if t > 10.80:
        canvas.title("Merry", "Christmas", y=0.13, glow=1.2)

    return canvas

def frame(i: int) -> np.ndarray:
    t = i / FPS
    scene = build_scene(t)
    scene.stats(frame=i, glyphs=scene.glyphs, strokes=scene.strokes)
    return scene.render()

if __name__ == "__main__":
    heidi.run(frame, seconds=SECONDS, fps=FPS,
              size=(W, H), editor=True, seed=SEED)
'''

KEYWORDS = {
    "from", "import", "if", "else", "for", "while", "return", "def", "class",
    "with", "in", "as", "and", "or", "not", "True", "False", "None", "pass",
}
BUILTINS = {"math", "random", "np", "str", "float", "int", "print", "len"}


def _tokenize(line: str):
    """Простенький токенайзер для подсветки синтаксиса."""
    if not line:
        return [("", "plain")]
    if line.lstrip().startswith("#"):
        return [(line, "comment")]
    parts = re.split(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|#.*|\b\d+(?:\.\d+)?\b|\b\w+\b|\s+|.)', line)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("#"):
            out.append((p, "comment"))
        elif p.startswith(('"', "'")):
            out.append((p, "string"))
        elif re.fullmatch(r"\d+(?:\.\d+)?", p):
            out.append((p, "number"))
        elif p in KEYWORDS:
            out.append((p, "keyword"))
        elif p in BUILTINS:
            out.append((p, "builtin"))
        elif p and p[0].isalpha():
            out.append((p, "plain"))
        else:
            out.append((p, "punct"))
    return out


COLORS = {
    "plain": (212, 212, 212),
    "comment": (106, 153, 85),
    "string": (206, 145, 120),
    "number": (181, 206, 168),
    "keyword": (197, 134, 192),
    "builtin": (86, 156, 214),
    "punct": (180, 180, 180),
}


class EditorPanel:
    def __init__(self, width: int = PANEL_W, height: int = PANEL_H):
        self.w = width
        self.h = height
        self.font = ImageFont.truetype(str(FONT_DIR / "consola.ttf"), 22)
        self.font_bold = ImageFont.truetype(str(FONT_DIR / "consolab.ttf"), 22)
        self.font_small = ImageFont.truetype(str(FONT_DIR / "consola.ttf"), 17)
        self.line_h = 32
        self.gutter = 86
        self.code_x = 96
        self.code_top = 36
        self.code = CODE.splitlines()
        self.code_img = self._render_code()

    # ------------------------------------------------------------------
    def _render_code(self) -> Image.Image:
        n = len(self.code)
        im = Image.new("RGB", (self.w, n * self.line_h + 60), (13, 17, 23))
        dr = ImageDraw.Draw(im)
        for i, line in enumerate(self.code):
            y = 18 + i * self.line_h
            # номер строки
            num = str(i + 1).rjust(3)
            dr.text((24, y), num, font=self.font_small, fill=(90, 98, 110))
            x = self.code_x
            for token, kind in _tokenize(line):
                font = self.font_bold if kind == "keyword" else self.font
                dr.text((x, y), token, font=font, fill=COLORS[kind])
                x += dr.textlength(token, font=font)
        return im

    # ------------------------------------------------------------------
    def _panel_base(self) -> Image.Image:
        im = Image.new("RGB", (self.w, self.h), (13, 17, 23))
        dr = ImageDraw.Draw(im)
        # верхняя техническая полоса
        dr.rectangle((0, 0, self.w, 32), fill=(5, 6, 8))
        # строка вкладки
        dr.rectangle((0, 32, self.w, 78), fill=(21, 26, 33))
        dr.rectangle((0, 75, self.w, 78), fill=(48, 54, 61))
        dr.rectangle((0, 32, 300, 78), fill=(13, 17, 23))
        dr.rectangle((0, 32, 300, 34), fill=(88, 166, 255))
        dr.ellipse((22, 49, 30, 57), fill=(63, 185, 80))
        dr.text((40, 42), "catlights.py", font=self.font, fill=(230, 237, 243))
        dr.ellipse((862, 50, 870, 58), fill=(63, 185, 80))
        dr.text((880, 42), "running  ·  60 fps", font=self.font,
                fill=(63, 185, 80))
        return im

    # ------------------------------------------------------------------
    def render(self, t: float, frame_idx: int, glyphs: int) -> np.ndarray:
        im = self._panel_base()
        dr = ImageDraw.Draw(im)

        # техническая строка
        dr.text((24, 7), "@heidi.ascii", font=self.font_small, fill=(110, 190, 135))
        stat = f"frame {frame_idx}   glyphs+strokes {glyphs}   t {t:05.2f}s"
        dr.text((300, 7), stat, font=self.font_small, fill=(150, 156, 166))

        # прокрутка кода
        scroll = int(t * 22.0)
        area_top = 80
        area_h = self.h - area_top
        crop = self.code_img.crop((0, scroll, self.w, min(self.code_img.height, scroll + area_h)))
        im.paste(crop, (0, area_top))

        # курсор
        li = 19 + (frame_idx // 15) % 3
        cy = area_top + 18 + li * self.line_h - scroll
        if 80 < cy < self.h - 30 and (frame_idx // 15) % 2 == 0:
            dr.rectangle((self.code_x + 478, cy, self.code_x + 488, cy + 24),
                         fill=(220, 220, 220))

        # нижний статус-бар
        dr.rectangle((0, self.h - 26, self.w, self.h), fill=(21, 26, 33))
        dr.line((0, self.h - 26, self.w, self.h - 26), fill=(48, 54, 61), width=1)
        dr.text((24, self.h - 22), "Ln 42, Col 18", font=self.font_small, fill=(150, 156, 166))
        dr.text((210, self.h - 22), "UTF-8", font=self.font_small, fill=(150, 156, 166))
        dr.text((300, self.h - 22), "Python 3.13.3", font=self.font_small, fill=(150, 156, 166))
        dr.text((470, self.h - 22), "ASCII 1080×1180", font=self.font_small, fill=(150, 156, 166))
        dr.text((900, self.h - 22), "◐ 60 fps", font=self.font_small, fill=(63, 185, 80))

        arr = np.asarray(im, dtype=np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
