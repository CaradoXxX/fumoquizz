# scene.py
"""Отрисовка сцены 1080x1180: ASCII-кот, окно, ёлка, гирлянда, сердечки, текст.

Сцена рисуется в два буфера:
    lum  — яркость (0..1) для будущих глифов;
    col  — цвет (RGB, 0..1) для будущих глифов.
Затем ascii_renderer превращает эти буферы в сетку символов 0/1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np

SCENE_W, SCENE_H = 1080, 1180

RGB = Tuple[float, float, float]

# Палитра
BLACK = (0.0, 0.0, 0.0)
FUR = (0.96, 0.93, 0.85)
FUR_SHADE = (0.62, 0.58, 0.52)
WARM_WHITE = (1.0, 0.95, 0.82)
GOLD = (1.0, 0.78, 0.36)
RED = (0.86, 0.12, 0.18)
DARK_RED = (0.42, 0.05, 0.09)
PINK = (1.0, 0.52, 0.66)
GREEN_EYE = (0.30, 0.92, 0.42)
TREE_GREEN = (0.18, 0.50, 0.30)
TREE_LIGHT = (0.35, 0.78, 0.46)
WINDOW_FRAME = (0.46, 0.40, 0.31)
NIGHT = (0.07, 0.10, 0.18)
BULB_COLORS = [
    (1.0, 0.25, 0.22),
    (1.0, 0.78, 0.30),
    (0.35, 0.95, 0.50),
    (0.40, 0.62, 1.0),
    (1.0, 0.45, 0.75),
]


def _smooth(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _ease_out(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return 1.0 - (1.0 - x) ** 3


def _mask(w: int, h: int) -> np.ndarray:
    return np.zeros((h, w), dtype=np.uint8)


def _ellipse(w: int, h: int, cx: float, cy: float, rx: float, ry: float,
             angle: float = 0.0) -> np.ndarray:
    m = _mask(w, h)
    cv2.ellipse(m, (int(round(cx)), int(round(cy))),
                (max(1, int(round(rx))), max(1, int(round(ry)))),
                angle, 0, 360, 255, -1, lineType=cv2.LINE_AA)
    return m


def _poly(w: int, h: int, pts: List[Tuple[float, float]]) -> np.ndarray:
    m = _mask(w, h)
    arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
    cv2.fillPoly(m, [arr], 255, lineType=cv2.LINE_AA)
    return m


def _line(w: int, h: int, p1: Tuple[float, float], p2: Tuple[float, float],
          thickness: int = 3, dashed: bool = False) -> np.ndarray:
    m = _mask(w, h)
    if not dashed:
        cv2.line(m, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 255,
                 thickness, lineType=cv2.LINE_AA)
        return m
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return m
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    dash, gap = 10.0, 8.0
    pos = 0.0
    while pos < length:
        a = (x1 + ux * pos, y1 + uy * pos)
        b = (x1 + ux * min(length, pos + dash), y1 + uy * min(length, pos + dash))
        cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 255,
                 thickness, lineType=cv2.LINE_AA)
        pos += dash + gap
    return m


def _tapered_tube(points: List[Tuple[float, float]], widths: List[float],
                  W: int = SCENE_W, H: int = SCENE_H) -> np.ndarray:
    m = _mask(W, H)
    for (x, y), r in zip(points, widths):
        cv2.circle(m, (int(round(x)), int(round(y))), max(1, int(round(r))), 255, -1,
                   lineType=cv2.LINE_AA)
    return m


def _bezier(p0, p1, p2, p3, n=80):
    out = []
    for i in range(n + 1):
        u = i / n
        v = 1.0 - u
        x = v ** 3 * p0[0] + 3 * v * v * u * p1[0] + 3 * v * u * u * p2[0] + u ** 3 * p3[0]
        y = v ** 3 * p0[1] + 3 * v * v * u * p1[1] + 3 * v * u * u * p2[1] + u ** 3 * p3[1]
        out.append((x, y))
    return out


def _star_mask(cx: float, cy: float, r: float, inner: float = 0.42,
               W: int = SCENE_W, H: int = SCENE_H) -> np.ndarray:
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * inner
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    return _poly(W, H, pts)


def _heart_mask(cx: float, cy: float, size: float,
                W: int = SCENE_W, H: int = SCENE_H) -> np.ndarray:
    """Сердечко из двух кругов и треугольника (в координатах сцены)."""
    m = _mask(W, H)
    r = size * 0.30
    cv2.circle(m, (int(cx - r), int(cy - r * 0.4)), int(r), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(m, (int(cx + r), int(cy - r * 0.4)), int(r), 255, -1, lineType=cv2.LINE_AA)
    cv2.fillPoly(m, [np.array([[int(cx - 2 * r), int(cy - r * 0.1)],
                               [int(cx + 2 * r), int(cy - r * 0.1)],
                               [int(cx), int(cy + 2 * r)]], dtype=np.int32)],
                 255, lineType=cv2.LINE_AA)
    return m


def _scaled(mask_u8: np.ndarray) -> np.ndarray:
    return mask_u8.astype(np.float32) / 255.0


@dataclass
class SceneMasks:
    cat: np.ndarray
    outline: np.ndarray
    head: np.ndarray
    body: np.ndarray
    ears: np.ndarray
    inner_ears: np.ndarray
    tail: np.ndarray
    paws: np.ndarray
    bow: np.ndarray
    window: np.ndarray
    window_frame: np.ndarray
    tree: np.ndarray
    star: np.ndarray
    trunk: np.ndarray
    floor: np.ndarray
    ball: np.ndarray
    ball_string: np.ndarray
    eye_closed_l: np.ndarray
    eye_closed_r: np.ndarray
    eye_open_l: np.ndarray
    eye_open_r: np.ndarray
    iris_l: np.ndarray
    iris_r: np.ndarray
    pupil_l: np.ndarray
    pupil_r: np.ndarray
    glint_l: np.ndarray
    glint_r: np.ndarray
    muzzle: np.ndarray
    nose: np.ndarray
    mouth: np.ndarray
    whiskers: np.ndarray
    garland_string: np.ndarray
    bulbs: List[Tuple[float, float, int]]
    ornaments: List[Tuple[float, float, float, RGB]]
    tree_lights: List[Tuple[float, float]]
    bokeh: List[Tuple[float, float, float, RGB, float, float, float]]
    hearts: List[Tuple[float, float, float, float]]
    mew: np.ndarray
    title_merry: np.ndarray
    title_christmas: np.ndarray
    vignette: np.ndarray


def _rescale_masks(m, W: int, H: int):
    """Уменьшает все маски сцены, сохраняя композицию."""
    sx, sy = W / SCENE_W, H / SCENE_H
    out = {}
    for name in m.__dataclass_fields__:
        v = getattr(m, name)
        if isinstance(v, np.ndarray):
            out[name] = cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)
        elif name == "ornaments":
            out[name] = [(x * sx, y * sy, r * sx, c) for (x, y, r, c) in v]
        elif name == "bulbs":
            out[name] = [(x * sx, y * sy, i) for (x, y, i) in v]
        elif name == "tree_lights":
            out[name] = [(x * sx, y * sy) for (x, y) in v]
        elif name == "bokeh":
            out[name] = [(x * sx, y * sy, r * sx, c, b, p, sp) for (x, y, r, c, b, p, sp) in v]
        elif name == "hearts":
            out[name] = [(x * sx, y * sy, d, sc * sx) for (x, y, d, sc) in v]
        else:
            out[name] = v
    return SceneMasks(**out)


def build_masks(seed: int = 42) -> SceneMasks:
    w, h = SCENE_W, SCENE_H
    rng = np.random.default_rng(seed)

    # ---------- Кот ----------
    cx, cy = 505.0, 535.0
    rx, ry = 224.0, 176.0

    head = _scaled(_ellipse(w, h, cx, cy, rx, ry))
    # Пушистые края головы: короткие треугольные шерстинки по контуру
    tufts = _mask(w, h)
    for i in range(52):
        a = 2 * math.pi * i / 52 + rng.uniform(-0.05, 0.05)
        px = cx + math.cos(a) * rx
        py = cy + math.sin(a) * ry
        nx, ny = math.cos(a) / rx, math.sin(a) / ry
        nl = math.hypot(nx, ny) + 1e-6
        nx, ny = nx / nl, ny / nl
        length = rng.uniform(8.0, 22.0)
        half = rng.uniform(7.0, 13.0)
        bx, by = -ny, nx
        pts = [(px + bx * half, py + by * half),
               (px - bx * half, py - by * half),
               (px + nx * length, py + ny * length)]
        cv2.fillPoly(tufts, [np.array([[int(x), int(y)] for x, y in pts], dtype=np.int32)], 255,
                     lineType=cv2.LINE_AA)
    head = np.clip(head + _scaled(tufts), 0.0, 1.0)
    head = cv2.GaussianBlur(head, (0, 0), 1.1)
    head = np.clip((head - 0.18) / 0.82, 0.0, 1.0)

    # Уши
    ear_l = _poly(w, h, [(300, 400), (348, 258), (472, 360)])
    ear_r = _poly(w, h, [(710, 400), (662, 258), (538, 360)])
    ears = np.clip(_scaled(ear_l) + _scaled(ear_r), 0.0, 1.0)
    ears = cv2.GaussianBlur(ears, (0, 0), 1.0)

    inner_l = _poly(w, h, [(340, 386), (356, 300), (438, 372)])
    inner_r = _poly(w, h, [(670, 386), (654, 300), (572, 372)])
    inner_ears = np.clip(_scaled(inner_l) + _scaled(inner_r), 0.0, 1.0)

    # Тело: трапеция с округлым низом
    body_pts = [(355, 660), (655, 660), (712, 940), (680, 1010),
                (330, 1010), (298, 940)]
    body = _poly(w, h, body_pts)
    body = np.clip(_scaled(body) + _scaled(_ellipse(w, h, 505, 960, 205, 90)), 0.0, 1.0)

    # Лапы
    paws = np.clip(
        _scaled(_ellipse(w, h, 420, 1008, 74, 46))
        + _scaled(_ellipse(w, h, 592, 1008, 74, 46)),
        0.0, 1.0,
    )

    # Хвост
    curve = _bezier((686, 950), (840, 1010), (952, 960), (918, 858), n=60)
    widths = [26.0 * (1.0 - 0.55 * i / len(curve)) for i in range(len(curve))]
    tail = _scaled(_tapered_tube(curve, widths))

    cat = np.clip(head + ears + body + paws + tail, 0.0, 1.0)
    # Контур кота
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    outline = cv2.morphologyEx((cat * 255).astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
    outline = np.clip(_scaled(outline) * cat, 0.0, 1.0)

    # Морда, нос, рот
    muzzle = _scaled(_ellipse(w, h, cx, 606, 94, 56))
    nose = _poly(w, h, [(cx - 13, 584), (cx + 13, 584), (cx, 604)])
    mouth = _scaled(_line(w, h, (cx, 604), (cx, 622), 4))
    mouth = np.clip(mouth + _scaled(_line(w, h, (cx, 622), (cx - 26, 640), 3))
                    + _scaled(_line(w, h, (cx, 622), (cx + 26, 640), 3)), 0.0, 1.0)

    # Усы
    whiskers = _mask(w, h)
    for side in (-1, 1):
        base_x = cx + side * 78
        for j, yy in enumerate((572, 602, 632)):
            x2 = cx + side * (238 - j * 10)
            cv2.line(whiskers, (int(base_x), int(yy)), (int(x2), int(yy - 8 + j * 8)),
                     255, 3, lineType=cv2.LINE_AA)
    whiskers = _scaled(whiskers)

    # Бант
    bow = _mask(w, h)
    cv2.ellipse(bow, (int(cx - 52), 668), (56, 36), 18, 0, 360, 255, -1, lineType=cv2.LINE_AA)
    cv2.ellipse(bow, (int(cx + 52), 668), (56, 36), -18, 0, 360, 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(bow, (int(cx), 668), 20, 255, -1, lineType=cv2.LINE_AA)
    cv2.fillPoly(bow, [np.array([[int(cx - 18), 680], [int(cx - 52), 742],
                                 [int(cx - 6), 700]], dtype=np.int32)], 255, lineType=cv2.LINE_AA)
    cv2.fillPoly(bow, [np.array([[int(cx + 18), 680], [int(cx + 52), 742],
                                 [int(cx + 6), 700]], dtype=np.int32)], 255, lineType=cv2.LINE_AA)
    bow = _scaled(bow)

    # Глаза
    eye_y = 520
    eye_dx = 92
    eye_closed_l = _scaled(_ellipse(w, h, cx - eye_dx, eye_y, 44, 8))
    eye_closed_r = _scaled(_ellipse(w, h, cx + eye_dx, eye_y, 44, 8))
    iris_l = _scaled(_ellipse(w, h, cx - eye_dx, eye_y, 50, 46))
    iris_r = _scaled(_ellipse(w, h, cx + eye_dx, eye_y, 50, 46))
    pupil_l = _scaled(_ellipse(w, h, cx - eye_dx, eye_y, 17, 32))
    pupil_r = _scaled(_ellipse(w, h, cx + eye_dx, eye_y, 17, 32))
    glint_l = _scaled(_ellipse(w, h, cx - eye_dx - 16, eye_y - 16, 9, 9))
    glint_r = _scaled(_ellipse(w, h, cx + eye_dx - 16, eye_y - 16, 9, 9))
    eye_open_l = np.clip(iris_l + pupil_l + glint_l, 0.0, 1.0)
    eye_open_r = np.clip(iris_r + pupil_r + glint_r, 0.0, 1.0)

    # ---------- Окно ----------
    wx0, wy0, wx1, wy1 = 52, 330, 336, 792
    window = _mask(w, h)
    cv2.rectangle(window, (wx0 + 10, wy0 + 10), (wx1 - 10, wy1 - 10), 255, -1,
                  lineType=cv2.LINE_AA)
    window_frame = _mask(w, h)
    cv2.rectangle(window_frame, (wx0, wy0), (wx1, wy1), 255, 24, lineType=cv2.LINE_AA)
    cv2.line(window_frame, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), 255, 12,
             lineType=cv2.LINE_AA)
    cv2.line(window_frame, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), 255, 12,
             lineType=cv2.LINE_AA)
    window = _scaled(window)
    window_frame = _scaled(window_frame)

    # ---------- Ёлка ----------
    tree = _mask(w, h)
    tiers = [
        [(875, 218), (762, 500), (988, 500)],
        [(875, 360), (738, 660), (1012, 660)],
        [(875, 520), (716, 820), (1034, 820)],
        [(875, 680), (700, 980), (1050, 980)],
    ]
    for pts in tiers:
        cv2.fillPoly(tree, [np.array(pts, dtype=np.int32)], 255, lineType=cv2.LINE_AA)
    tree_f = _scaled(tree)
    trunk = _scaled(_poly(w, h, [(846, 960), (904, 960), (904, 1030), (846, 1030)]))
    star = _scaled(_star_mask(875, 206, 46))
    tree_light_mask = _mask(w, h)

    # ---------- Пол ----------
    floor = _mask(w, h)
    cv2.ellipse(floor, (540, 1104), (470, 66), 0, 0, 360, 120, -1, lineType=cv2.LINE_AA)
    for yy in (1018, 1048, 1078, 1108):
        cv2.line(floor, (70, yy), (1010, yy), 90, 3, lineType=cv2.LINE_AA)
    floor = _scaled(floor)

    # ---------- Висящий шар ----------
    ball = _scaled(_ellipse(w, h, 788, 812, 54, 54))
    ball_string = _scaled(_line(w, h, (788, 238), (788, 760), 2))

    # ---------- Гирлянда ----------
    garland_curve = _bezier((368, 730), (430, 900), (590, 920), (650, 730), n=70)
    gmask = _mask(w, h)
    for x, y in garland_curve:
        cv2.circle(gmask, (int(x), int(y)), 3, 200, -1, lineType=cv2.LINE_AA)
    bulbs = []
    for i in range(12):
        u = (i + 0.5) / 12
        idx = min(len(garland_curve) - 1, int(u * (len(garland_curve) - 1)))
        bx, by = garland_curve[idx]
        bulbs.append((bx, by + 12, i))
    garland_string = _scaled(gmask)

    # ---------- Украшения ёлки ----------
    ornaments = [
        (806, 470, 16, RED),
        (944, 540, 14, GOLD),
        (786, 640, 15, RED),
        (966, 710, 13, RED),
        (840, 790, 17, GOLD),
        (952, 860, 15, RED),
        (790, 880, 12, GOLD),
        (904, 930, 14, RED),
    ]
    tree_lights = []
    # точки внутри ёлки
    while len(tree_lights) < 64:
        x = rng.uniform(730, 1020)
        y = rng.uniform(250, 960)
        if tree_f[int(y), int(x)] > 0.5:
            tree_lights.append((x, y))

    # ---------- Боке ----------
    bokeh = [
        (938, 208, 112, (1.0, 0.80, 0.42), 0.95, 0.0, 1.6),
        (92, 210, 34, (1.0, 0.70, 0.45), 0.22, 1.2, 2.1),
        (180, 164, 20, (1.0, 0.75, 0.40), 0.20, 2.4, 1.7),
        (284, 250, 26, (1.0, 0.65, 0.35), 0.18, 0.7, 2.6),
        (1048, 330, 40, (1.0, 0.78, 0.46), 0.22, 3.1, 1.9),
        (1008, 520, 34, (1.0, 0.55, 0.38), 0.18, 1.9, 2.3),
        (60, 620, 30, (1.0, 0.62, 0.40), 0.16, 0.4, 2.0),
        (112, 900, 42, (1.0, 0.66, 0.42), 0.14, 2.8, 1.5),
        (980, 980, 36, (1.0, 0.72, 0.46), 0.14, 1.5, 2.2),
        (240, 1000, 26, (1.0, 0.60, 0.40), 0.12, 3.4, 1.8),
        (420, 120, 18, (1.0, 0.85, 0.55), 0.12, 2.1, 2.5),
        (640, 150, 22, (1.0, 0.80, 0.50), 0.10, 0.9, 1.6),
        (760, 110, 14, (1.0, 0.90, 0.60), 0.10, 3.8, 2.0),
        (330, 300, 16, (1.0, 0.70, 0.50), 0.10, 1.1, 2.4),
        (440, 220, 12, (1.0, 0.88, 0.62), 0.08, 4.2, 1.7),
        (150, 760, 18, (1.0, 0.55, 0.45), 0.10, 2.6, 2.1),
    ]

    # ---------- Сердечки ----------
    hearts = [
        (430, 330, 0.0, 1.0),
        (520, 318, 0.35, 1.15),
        (600, 340, 0.7, 0.9),
        (472, 292, 1.1, 0.8),
        (552, 276, 1.5, 0.7),
    ]

    # ---------- Тексты (маски) ----------
    mew_canvas = np.zeros((220, 420), dtype=np.uint8)
    cv2.putText(mew_canvas, "mew!", (12, 150), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
                2.8, 255, 8, lineType=cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((210, 110), 8, 1.0)
    mew_canvas = cv2.warpAffine(mew_canvas, M, (420, 220), flags=cv2.INTER_LINEAR)
    mew = np.zeros((h, w), dtype=np.float32)
    mew[360:580, 640:1060] = _scaled(mew_canvas)[:220, :420]

    title_merry = _mask(w, h)
    title_christmas = _mask(w, h)
    (mw, _), _ = cv2.getTextSize("Merry", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4.6, 12)
    cv2.putText(title_merry, "Merry", (int(540 - mw / 2), 140), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
                4.6, 255, 12, lineType=cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize("Christmas", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4.6, 12)
    cv2.putText(title_christmas, "Christmas", (int(540 - tw / 2), 270),
                cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4.6, 255, 12, lineType=cv2.LINE_AA)
    title_merry = _scaled(title_merry)
    title_christmas = _scaled(title_christmas)

    # Виньетка
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2) / (w / 2)
    ny = (yy - h / 2) / (h / 2)
    vig = 1.0 - 0.42 * np.clip((nx ** 2) * 0.55 + (ny ** 2) * 0.45, 0.0, 1.0)
    vignette = vig.astype(np.float32)

    return SceneMasks(
        cat=cat, outline=outline, head=head, body=body, ears=ears,
        inner_ears=inner_ears, tail=tail, paws=paws, bow=bow,
        window=window, window_frame=window_frame, tree=tree_f, star=star, trunk=trunk, floor=floor,
        ball=ball, ball_string=ball_string,
        eye_closed_l=eye_closed_l, eye_closed_r=eye_closed_r,
        eye_open_l=eye_open_l, eye_open_r=eye_open_r,
        iris_l=iris_l, iris_r=iris_r, pupil_l=pupil_l, pupil_r=pupil_r,
        glint_l=glint_l, glint_r=glint_r,
        muzzle=muzzle, nose=nose, mouth=mouth, whiskers=whiskers,
        garland_string=garland_string, bulbs=bulbs,
        ornaments=ornaments, tree_lights=tree_lights, bokeh=bokeh,
        hearts=hearts, mew=mew,
        title_merry=title_merry, title_christmas=title_christmas,
        vignette=vignette,
    )


@dataclass
class Frame:
    lum: np.ndarray
    col: np.ndarray


class ScenePainter:
    def __init__(self, seed: int = 42, render_scale: float = 1.0):
        self.scale = float(render_scale)
        self.W = max(2, int(round(SCENE_W * self.scale)))
        self.H = max(2, int(round(SCENE_H * self.scale)))
        self.sx = self.W / SCENE_W
        self.sy = self.H / SCENE_H
        self.m = build_masks(seed=seed)
        if abs(self.scale - 1.0) > 1e-4:
            self.m = _rescale_masks(self.m, self.W, self.H)
        self.rng = np.random.default_rng(seed + 7)
        self.noise = self.rng.random((self.H, self.W), dtype=np.float32)
        self.fur = cv2.GaussianBlur(self.rng.random((self.H, self.W), dtype=np.float32), (0, 0), 2.0)
        self.lum = np.zeros((self.H, self.W), dtype=np.float32)
        self.col = np.zeros((self.H, self.W, 3), dtype=np.float32)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.yn = yy / self.H
        self.xn = xx / self.W
        # Боке статично по геометрии: готовим размытые патчи один раз.
        self.bokeh_patches = []
        for (bx, by, br, rgb, base_i, phase, speed) in self.m.bokeh:
            rr = int(br + 34)
            x0 = max(0, int(bx) - rr)
            x1 = min(self.W, int(bx) + rr + 1)
            y0 = max(0, int(by) - rr)
            y1 = min(self.H, int(by) + rr + 1)
            patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            cv2.circle(patch, (int(bx) - x0, int(by) - y0), int(br), 1.0, -1,
                       lineType=cv2.LINE_AA)
            patch = cv2.GaussianBlur(patch, (0, 0), 10.0)
            self.bokeh_patches.append((x0, x1, y0, y1, patch, rgb, base_i, phase, speed))

    # ------------------------------------------------------------------
    def _reset(self) -> None:
        self.lum.fill(0.0)
        self.col.fill(0.0)

    def _paint(self, mask: np.ndarray, rgb: RGB, level: float,
               glow: float = 0.0, glow_gain: float = 0.0) -> None:
        m = np.clip(mask, 0.0, 1.0)
        ys, xs = np.nonzero(m > 0.002)
        if ys.size == 0:
            return
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        rgbv = np.array(rgb, dtype=np.float32)
        sl = (slice(y0, y1), slice(x0, x1))
        if glow_gain > 0.0 and glow > 0.0:
            pad = int(glow * 3.0) + 3
            gy0, gy1 = max(0, y0 - pad), min(self.H, y1 + pad)
            gx0, gx1 = max(0, x0 - pad), min(self.W, x1 + pad)
            g = cv2.GaussianBlur(self._sub(m, gy0, gy1, gx0, gx1), (0, 0), glow)
            self.lum[gy0:gy1, gx0:gx1] += g * glow_gain
            self.col[gy0:gy1, gx0:gx1] += g[..., None] * rgbv * glow_gain
        ms = m[sl]
        lum_s = self.lum[sl]
        lum_s *= (1.0 - ms)
        lum_s += ms * level
        col_s = self.col[sl]
        col_s *= (1.0 - ms[..., None])
        col_s += ms[..., None] * rgbv

    @staticmethod
    def _sub(m: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Маска с полями вокруг bbox, чтобы blur не обрезался на краю ROI."""
        pad = 0
        return m[max(0, y0 - pad):y1, max(0, x0 - pad):x1]

    def _add(self, mask: np.ndarray, rgb: RGB, strength: float) -> None:
        m = np.clip(mask, 0.0, 1.0)
        self.lum += m * strength
        self.col += m[..., None] * np.array(rgb, dtype=np.float32) * strength

    def _dissolve(self, mask: np.ndarray, r: float, soft: float = 0.5) -> np.ndarray:
        if r <= 0.0:
            return mask * 0.0
        if r >= 1.0:
            return mask
        vis = (self.noise < r).astype(np.float32)
        vis = cv2.GaussianBlur(vis, (0, 0), soft)
        return mask * vis

    def _sweep(self, mask: np.ndarray, r: float, soft: float = 1.4) -> np.ndarray:
        """Появление снизу вверх: r=0 — ничего, r=1 — всё."""
        if r <= 0.0:
            return mask * 0.0
        if r >= 1.0:
            return mask
        thr = (1.0 - self.yn) + (self.noise - 0.5) * 0.10
        vis = (thr < r).astype(np.float32)
        vis = cv2.GaussianBlur(vis, (0, 0), soft)
        return mask * vis

    # ------------------------------------------------------------------
    def render(self, t: float) -> Frame:
        self._reset()
        m = self.m

        # 0. Боке на фоне (проявляется к 3 сек)
        bokeh_r = _smooth((t - 1.2) / 2.4)
        if bokeh_r > 0:
            for (x0, x1, y0, y1, patch, rgb, base_i, phase, speed) in self.bokeh_patches:
                tw = 0.65 + 0.35 * math.sin(t * speed + phase)
                v = base_i * tw * bokeh_r * 0.92
                reg = self.lum[y0:y1, x0:x1]
                np.maximum(reg, patch * v, out=reg)
                self.col[y0:y1, x0:x1] += patch[..., None] * np.array(rgb, dtype=np.float32) * v

        # 1. Окно
        wr_r = _smooth((t - 3.30) / 1.70)
        wr = self._dissolve(m.window, wr_r, soft=0.9)
        if wr_r > 0:
            self._paint(wr, NIGHT, 0.45)
            wf = self._dissolve(m.window_frame, wr_r, soft=0.9)
            self._paint(wf, (0.72, 0.62, 0.46), 1.05, glow=6.0, glow_gain=0.24)
            # луна и огоньки в окне
            moon = _scaled(_ellipse(self.W, self.H, 126 * self.sx, 444 * self.sy, 46 * self.sx, 46 * self.sx)) * wr
            self._paint(moon, (1.0, 0.90, 0.66), 1.20, glow=18.0, glow_gain=0.40)
            for (mx, my, mr, mc) in ((268, 650, 16, (1.0, 0.72, 0.48)),
                                     (126, 720, 12, (0.75, 0.85, 1.0)),
                                     (268, 404, 9, (0.85, 0.9, 1.0))):
                dot = _scaled(_ellipse(self.W, self.H, mx * self.sx, my * self.sy, mr * self.sx, mr * self.sx)) * wr
                self._paint(dot, mc, 0.7, glow=7.0, glow_gain=0.15)

        # 2. Ёлка
        tr_r = _smooth((t - 3.50) / 2.10)
        tr = self._dissolve(m.tree, tr_r, soft=1.1)
        if tr_r > 0:
            self._paint(tr, TREE_GREEN, 0.60)
            edge = cv2.morphologyEx((tr * 255).astype(np.uint8), cv2.MORPH_GRADIENT,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            self._paint(_scaled(edge), TREE_LIGHT, 0.95)
            self._paint(m.star * tr_r, GOLD, 1.25, glow=18.0, glow_gain=0.60)
            for i, (ox, oy, orr, oc) in enumerate(m.ornaments):
                om = _scaled(_ellipse(self.W, self.H, ox, oy, orr * 1.6, orr * 1.6)) * tr
                self._paint(om, oc, 1.05, glow=9.0, glow_gain=0.28)
            for i, (lx, ly) in enumerate(m.tree_lights):
                tw = 0.55 + 0.45 * math.sin(t * 2.2 + i * 1.7)
                lm = _scaled(_ellipse(self.W, self.H, lx, ly, 6 * self.sx, 6 * self.sx)) * tr
                self._paint(lm, GOLD, 0.80 + 0.20 * tw, glow=5.0, glow_gain=0.14)
            self._paint(m.trunk * tr, (0.38, 0.24, 0.14), 0.45)

        # 3. Пол
        fr_r = _smooth((t - 4.20) / 1.10)
        fr = self._dissolve(m.floor, fr_r, soft=1.0)
        if fr_r > 0:
            self._paint(fr, (0.60, 0.46, 0.32), 0.42)

        # 4. Шар на нити
        br = _smooth((t - 1.80) / 0.80)
        sway = math.sin(t * 1.6) * 5.0
        if br > 0:
            string = np.roll(m.ball_string, int(sway * self.sx), axis=1)
            self._paint(self._dissolve(string, br), (0.55, 0.48, 0.36), 0.35)
            bm = np.roll(m.ball, int(sway * self.sx), axis=1)
            bm = self._dissolve(bm, br)
            self._paint(bm, RED, 0.88, glow=10.0, glow_gain=0.22)
            cap = _scaled(_ellipse(self.W, self.H, (788 + sway) * self.sx, 762 * self.sy, 14 * self.sx, 9 * self.sy)) * br
            self._paint(cap, GOLD, 0.95)
            hi = _scaled(_ellipse(self.W, self.H, (770 + sway) * self.sx, 792 * self.sy, 13 * self.sx, 18 * self.sy)) * br
            self._paint(hi, (1.0, 0.75, 0.70), 0.85)

        # 5. Кот: контур снизу вверх, затем заливка
        outline_r = _smooth((t - 0.45) / 1.70)
        if outline_r > 0:
            om = self._sweep(m.outline, outline_r, soft=1.2)
            self._paint(om, WARM_WHITE, 1.0, glow=3.0, glow_gain=0.18)
            # яркий фронт сборки
            if outline_r < 1.0:
                front = np.clip(1.0 - np.abs((1.0 - self.yn) - outline_r) * 22.0, 0.0, 1.0)
                self._add(front * m.outline, (1.0, 0.95, 0.75), 0.12)

        fill_r = _smooth((t - 1.15) / 2.25)
        if fill_r > 0:
            cm = self._sweep(m.cat, fill_r, soft=1.5)
            tex = 0.90 + 0.10 * self.fur
            self._paint(cm, FUR, 0.90)
            self.lum *= np.where(cm > 0.3, tex, 1.0)
            if fill_r < 1.0:
                front = np.clip(1.0 - np.abs((1.0 - self.yn) - fill_r) * 18.0, 0.0, 1.0)
                self._add(front * m.cat, (1.0, 0.93, 0.70), 0.10)

        cat_detail = _smooth((fill_r - 0.35) / 0.55)
        if cat_detail > 0:
            self._paint(m.inner_ears * cat_detail, (0.95, 0.58, 0.62), 0.45)
            self._paint(m.muzzle * cat_detail, (1.0, 0.97, 0.90), 1.0)
            self._paint(m.nose * cat_detail, (0.22, 0.10, 0.10), 0.75)
            self._paint(m.mouth * cat_detail, (0.30, 0.18, 0.16), 0.55)
            self._paint(m.whiskers * cat_detail, (0.82, 0.78, 0.66), 0.55)

            # Бант
            self._paint(m.bow * cat_detail, RED, 0.92, glow=6.0, glow_gain=0.10)
            # Гирлянда
            g = m.garland_string * cat_detail
            self._paint(g, (0.62, 0.56, 0.42), 0.38)
            for i, (bx, by, idx) in enumerate(m.bulbs):
                appear = _smooth((t - 3.25 - i * 0.045) / 0.25)
                if appear <= 0:
                    continue
                tw = 0.55 + 0.45 * math.sin(t * 3.0 + i * 1.3)
                bm = _scaled(_ellipse(self.W, self.H, bx, by, 13 * self.sx, 13 * self.sx)) * appear
                self._paint(bm, BULB_COLORS[idx % len(BULB_COLORS)],
                            1.0, glow=9.0, glow_gain=0.30)

            # Глаза
            eye_open = 0.0
            if 6.55 <= t < 8.35 or t >= 9.75:
                eye_open = _smooth((t - (6.55 if t < 9.0 else 9.75)) / 0.18)
                # редкое моргание
                if 7.0 < t < 8.2:
                    blink = math.exp(-((t - 7.75) ** 2) / 0.0025)
                    eye_open *= max(0.0, 1.0 - blink)
            if eye_open < 1.0:
                self._paint(m.eye_closed_l * cat_detail, (0.10, 0.07, 0.06), 0.35)
                self._paint(m.eye_closed_r * cat_detail, (0.10, 0.07, 0.06), 0.35)
            if eye_open > 0.02:
                self._paint(m.iris_l * cat_detail * eye_open, GREEN_EYE, 0.85,
                            glow=5.0, glow_gain=0.12)
                self._paint(m.iris_r * cat_detail * eye_open, GREEN_EYE, 0.85,
                            glow=5.0, glow_gain=0.12)
                self._paint(m.pupil_l * cat_detail * eye_open, (0.02, 0.03, 0.02), 0.10)
                self._paint(m.pupil_r * cat_detail * eye_open, (0.02, 0.03, 0.02), 0.10)
                self._paint(m.glint_l * cat_detail * eye_open, (1.0, 1.0, 0.95), 1.0)
                self._paint(m.glint_r * cat_detail * eye_open, (1.0, 1.0, 0.95), 1.0)

        # 6. Поднятая лапа к шару
        if 7.20 < t < 8.60:
            pr = _smooth((t - 7.20) / 0.35) * (1.0 - _smooth((t - 8.20) / 0.40))
            if pr > 0:
                sx, sy = self.sx, self.sy
                pts = [(x * sx, y * sy) for (x, y) in _bezier((652, 880), (690, 840), (730, 800), (758, 792), n=40)]
                arm = _tapered_tube(
                    pts,
                    [34.0 * sx * (1.0 - 0.45 * i / 40) for i in range(41)],
                    W=self.W, H=self.H,
                )
                paw = _scaled(_ellipse(self.W, self.H, 762 * self.sx, 792 * self.sy, 46 * self.sx, 40 * self.sy, 20))
                self._paint(_scaled(arm) * pr, FUR, 0.9)
                self._paint(paw * pr, FUR, 0.92)
                for k in range(3):
                    toe = _scaled(_ellipse(self.W, self.H, (792 + k * 12) * self.sx, (770 + k * 14) * self.sy, 8 * self.sx, 8 * self.sx))
                    self._paint(toe * pr, FUR_SHADE, 0.55)
                # контактное свечение у шара
                contact = math.exp(-((t - 7.95) ** 2) / 0.02) * pr
                if contact > 0.05:
                    spark = _scaled(_star_mask(800 * self.sx, 796 * self.sy, 46 * self.sx, W=self.W, H=self.H)) * contact
                    self._paint(spark, (1.0, 0.92, 0.65), 1.0, glow=16.0, glow_gain=0.55)

        # 7. mew!
        if 8.55 < t < 10.05:
            mr = _smooth((t - 8.55) / 0.25) * (1.0 - _smooth((t - 9.70) / 0.35))
            if mr > 0:
                mm = np.roll(m.mew, int(6 * self.sx * math.sin(t * 3.0)), axis=1) * mr
                self._paint(mm, (1.0, 0.78, 0.86), 0.95, glow=8.0, glow_gain=0.22)

        # 8. Сердечки
        for i, (hx, hy, delay, scale) in enumerate(m.hearts):
            start = 9.35 + delay
            if t < start:
                continue
            life = min(1.0, (t - start) / 0.45)
            fade = 1.0 - _smooth((t - 12.6 - delay) / 1.2)
            if life <= 0 or fade <= 0:
                continue
            yy = hy - (t - start) * 26.0
            xx = hx + 14.0 * math.sin(t * 1.7 + i)
            hm = _heart_mask(xx, yy, 64 * scale, W=self.W, H=self.H) * life * fade
            self._paint(hm, PINK, 1.0, glow=9.0, glow_gain=0.28)

        # 9. Merry Christmas
        title_r = _smooth((t - 10.80) / 1.55)
        if title_r > 0:
            # текст проявляется слева направо с растворением
            for mask, yy_off in ((m.title_merry, 0.0), (m.title_christmas, 0.0)):
                tm = self._dissolve(mask, title_r * 0.85 + 0.15, soft=0.8)
                tm = np.clip(tm * (0.7 + 0.3 * title_r), 0.0, 1.0)
                pulse = 0.80 + 0.20 * math.sin(t * 2.4)
                self._paint(tm, (1.0, 0.94, 0.80), 1.0 * pulse,
                            glow=10.0, glow_gain=0.30 * pulse)

        # 10. Едва заметная цифровая пыль в фоне
        self.lum += self.noise * 0.045
        self.col += self.noise[..., None] * np.array((0.55, 0.58, 0.70), dtype=np.float32) * 0.045

        # 11. Виньетка и мягкое свечение
        self.lum *= m.vignette
        self.lum = np.clip(self.lum, 0.0, 1.0)
        self.col = np.clip(self.col, 0.0, 1.0)
        return Frame(lum=self.lum.copy(), col=self.col.copy())

    # ------------------------------------------------------------------
    def glyph_count(self, frame: Frame, cols: int = 154, rows: int = 90) -> int:
        small = cv2.resize(frame.lum, (cols, rows), interpolation=cv2.INTER_AREA)
        return int(np.count_nonzero(small > 0.10))
