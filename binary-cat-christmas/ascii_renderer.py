# ascii_renderer.py
"""Превращает буферы яркости/цвета в плотную сетку символов 0 и 1.

Сетка повторяет референс: при ширине 1080 около 154 колонок и 90 строк,
то есть ячейка ~7x13 px. Глифы рисуются один раз в атлас, а кадр собирается
векторно через fancy indexing — это в десятки раз быстрее посимвольного putText.
"""
from __future__ import annotations

import cv2
import numpy as np

SCENE_W, SCENE_H = 1080, 1180


class GlyphRenderer:
    def __init__(self, cols: int = 154, rows: int = 90,
                 cell_w: int = 7, cell_h: int = 13, seed: int = 42):
        self.cols = cols
        self.rows = rows
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.atlas = self._build_atlas()
        rng = np.random.default_rng(seed)
        self.base_char = rng.integers(0, 2, size=(rows, cols), dtype=np.int8)
        self.flip_phase = rng.integers(0, 97, size=(rows, cols))
        self.flip_period = rng.integers(11, 31, size=(rows, cols))
        self.cell_noise = rng.normal(0.0, 0.035, size=(rows, cols)).astype(np.float32)
        self.tex = rng.random((rows, cols)).astype(np.float32)

    # Жирные растровые цифры: в референсе глифы почти смыкаются и дают
    # плотную «меховую» заливку, тонкий Hershey для этого слишком редкий.
    _GLYPHS = (
        (
            "..###..",
            ".#####.",
            "##...##",
            "##...##",
            "##...##",
            "##...##",
            "##...##",
            "##...##",
            "##...##",
            "##...##",
            "##...##",
            ".#####.",
            "..###..",
        ),
        (
            "...##..",
            "..###..",
            ".####..",
            "...##..",
            "...##..",
            "...##..",
            "...##..",
            "...##..",
            "...##..",
            "...##..",
            "...##..",
            ".######",
            "..####.",
        ),
    )

    def _build_atlas(self) -> np.ndarray:
        cw, ch = self.cell_w, self.cell_h
        glyphs = []
        for rows in self._GLYPHS:
            g = np.array([[255.0 if c == "#" else 0.0 for c in line]
                          for line in rows], dtype=np.float32)
            # Приводим маску к точному размеру ячейки (на случай иных cols).
            if g.shape != (ch, cw):
                g = cv2.resize(g, (cw, ch), interpolation=cv2.INTER_NEAREST)
            glyphs.append(g / 255.0)
        return np.stack(glyphs, axis=0)  # (2, ch, cw)

    # ------------------------------------------------------------------
    def render(self, lum: np.ndarray, col: np.ndarray, frame_idx: int,
               fps: int = 30) -> np.ndarray:
        """lum: (H,W) 0..1; col: (H,W,3) RGB 0..1. Возвращает BGR uint8 1080x1180."""
        L = cv2.resize(lum, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        C = cv2.resize(col, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        L = np.clip(L, 0.0, 1.0)

        # Плотность глифа: яркие клетки почти непрозрачны, тёмные дают фактуру.
        alpha = 0.055 + 0.945 * np.power(L, 0.86)
        alpha = np.clip(alpha + self.cell_noise, 0.02, 1.0)

        # Мерцание: часть цифр переключается 0 <-> 1.
        flip = ((frame_idx // self.flip_period + self.flip_phase) % 7 == 0).astype(np.int8)
        chars = np.bitwise_xor(self.base_char, flip).astype(np.int64)

        tiles = self.atlas[chars]                      # (rows, cols, ch, cw)
        a = alpha[:, :, None, None] * tiles            # (rows, cols, ch, cw)
        rgb = a[..., None] * C[:, :, None, None, :]    # (rows, cols, ch, cw, 3)

        rgb = rgb.transpose(0, 2, 1, 3, 4).reshape(
            self.rows * self.cell_h, self.cols * self.cell_w, 3
        )
        rgb = np.clip(rgb, 0.0, 1.0)

        # Мягкое свечение вокруг глифов
        glow = cv2.GaussianBlur(rgb, (0, 0), 4.0)
        rgb = np.clip(rgb + glow * 0.42, 0.0, 1.0)

        # Финальная сетка 1078x1170 → сцена 1080x1180
        canvas = np.zeros((SCENE_H, SCENE_W, 3), dtype=np.uint8)
        ox = (SCENE_W - self.cols * self.cell_w) // 2
        oy = (SCENE_H - self.rows * self.cell_h) // 2
        bgr = (rgb[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)
        canvas[oy:oy + self.rows * self.cell_h, ox:ox + self.cols * self.cell_w] = bgr
        return canvas

    def glyph_count(self, lum: np.ndarray) -> int:
        L = cv2.resize(lum, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        return int(np.count_nonzero(L > 0.10))
