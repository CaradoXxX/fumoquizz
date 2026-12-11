# geometry.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class SceneMasks:
    """Набор бинарных масок (0..255) для послойного ASCII/бинарного рендера."""
    cat_body: np.ndarray
    cat_head: np.ndarray
    cat_bow: np.ndarray
    eyes_region: np.ndarray
    tree_and_ornaments: np.ndarray
    all_foreground: np.ndarray


def _cubic_bezier_points(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 80,
) -> np.ndarray:
    """Генерирует точки кубической кривой Безье."""
    t = np.linspace(0.0, 1.0, steps)[:, None]
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    c = np.array(p2, dtype=np.float32)
    d = np.array(p3, dtype=np.float32)
    pts = ((1 - t) ** 3) * a + 3 * ((1 - t) ** 2) * t * b + 3 * (1 - t) * (t ** 2) * c + (t ** 3) * d
    return np.round(pts).astype(np.int32)


def _draw_tapered_tube(
    canvas: np.ndarray,
    centerline: np.ndarray,
    r_start: float,
    r_end: float,
    value: int = 255,
) -> None:
    """Рисует плавно сужающуюся/расширяющуюся трубку вдоль ломаной centerline."""
    n = len(centerline)
    if n < 2:
        return
    radii = np.linspace(r_start, r_end, n)
    for i in range(n - 1):
        p_a = tuple(centerline[i])
        p_b = tuple(centerline[i + 1])
        rad = max(1, int(round(radii[i])))
        cv2.line(canvas, p_a, p_b, value, thickness=rad * 2)
        cv2.circle(canvas, p_a, rad, value, -1)
    cv2.circle(canvas, tuple(centerline[-1]), max(1, int(round(radii[-1]))), value, -1)


def build_cat_head_and_ears(width: int, height: int) -> np.ndarray:
    """Строит маску головы и ушей кота."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cx = int(width * 0.50)
    cy = int(height * 0.39)
    rx = int(width * 0.22)
    ry = int(height * 0.105)

    # Основная форма головы
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    # Небольшое сужение к «щёчкам» снизу
    cheek_y = cy + int(ry * 0.55)
    cv2.ellipse(mask, (cx, cheek_y), (int(rx * 0.92), int(ry * 0.55)), 0, 0, 360, 255, -1)

    # Левое и правое ухо
    left_ear = np.array([
        [cx - int(rx * 0.82), cy - int(ry * 0.45)],
        [cx - int(rx * 0.68), cy - int(ry * 1.48)],
        [cx - int(rx * 0.18), cy - int(ry * 0.85)],
    ], dtype=np.int32)

    right_ear = np.array([
        [cx + int(rx * 0.82), cy - int(ry * 0.45)],
        [cx + int(rx * 0.68), cy - int(ry * 1.48)],
        [cx + int(rx * 0.18), cy - int(ry * 0.85)],
    ], dtype=np.int32)

    cv2.fillPoly(mask, [left_ear], 255)
    cv2.fillPoly(mask, [right_ear], 255)

    # Слегка сглаживаем углы для более органичного силуэта
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    _, mask = cv2.threshold(mask, 120, 255, cv2.THRESH_BINARY)
    return mask


def build_cat_body_and_tail(width: int, height: int) -> np.ndarray:
    """Строит маску туловища, лап и изогнутого хвоста кота."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cx = int(width * 0.50)
    body_cy = int(height * 0.58)
    body_rx = int(width * 0.24)
    body_ry = int(height * 0.145)

    # Туловище
    cv2.ellipse(mask, (cx, body_cy), (body_rx, body_ry), 0, 0, 360, 255, -1)

    # Передние лапки внизу
    paw_y = body_cy + int(body_ry * 0.78)
    cv2.ellipse(mask, (cx - int(body_rx * 0.42), paw_y), (int(width * 0.055), int(height * 0.022)), 0, 0, 360, 255, -1)
    cv2.ellipse(mask, (cx + int(body_rx * 0.42), paw_y), (int(width * 0.055), int(height * 0.022)), 0, 0, 360, 255, -1)

    # Хвост (плавная дуга справа от туловища)
    p0 = (cx + int(body_rx * 0.85), body_cy + int(body_ry * 0.65))
    p1 = (cx + int(body_rx * 1.65), body_cy + int(body_ry * 0.75))
    p2 = (cx + int(body_rx * 1.85), body_cy - int(body_ry * 0.35))
    p3 = (cx + int(body_rx * 1.45), body_cy - int(body_ry * 0.75))
    tail_curve = _cubic_bezier_points(p0, p1, p2, p3, steps=90)
    _draw_tapered_tube(mask, tail_curve, r_start=width * 0.036, r_end=width * 0.018, value=255)

    mask = cv2.GaussianBlur(mask, (13, 13), 0)
    _, mask = cv2.threshold(mask, 120, 255, cv2.THRESH_BINARY)
    return mask


def build_cat_bow(width: int, height: int) -> np.ndarray:
    """Строит маску праздничного бантика на шее кота."""
    mask = np.zeros((height, width), dtype=np.uint8)
    bx = int(width * 0.50)
    by = int(height * 0.485)
    wing_w = int(width * 0.068)
    wing_h = int(height * 0.026)

    # Левое и правое крыло бантика
    left_wing = np.array([
        [bx, by],
        [bx - wing_w, by - wing_h],
        [bx - int(wing_w * 0.82), by + wing_h],
    ], dtype=np.int32)
    right_wing = np.array([
        [bx, by],
        [bx + wing_w, by - wing_h],
        [bx + int(wing_w * 0.82), by + wing_h],
    ], dtype=np.int32)

    cv2.fillPoly(mask, [left_wing], 255)
    cv2.fillPoly(mask, [right_wing], 255)
    cv2.circle(mask, (bx, by), max(6, int(width * 0.014)), 255, -1)
    return mask


def build_eyes_region(width: int, height: int) -> np.ndarray:
    """Строит маску области глаз (чтобы вырезать их из основной заливки и анимировать)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cx = int(width * 0.50)
    ey = int(height * 0.388)
    dx = int(width * 0.082)
    eye_r = max(14, int(width * 0.032))

    cv2.circle(mask, (cx - dx, ey), eye_r, 255, -1)
    cv2.circle(mask, (cx + dx, ey), eye_r, 255, -1)
    return mask


def build_holiday_tree_and_ornaments(width: int, height: int) -> np.ndarray:
    """Строит фоновую ёлку и новогодние шары/гирлянду (как акцентный слой)."""
    mask = np.zeros((height, width), dtype=np.uint8)

    # Стилизованная ёлка в правой части кадра
    tx = int(width * 0.78)
    top_y = int(height * 0.16)
    base_y = int(height * 0.56)

    tiers = 4
    for i in range(tiers):
        t0 = i / tiers
        t1 = (i + 1.15) / tiers
        y_top = int(top_y + (base_y - top_y) * t0 * 0.82)
        y_bot = int(top_y + (base_y - top_y) * min(1.0, t1))
        half_w = int(width * (0.04 + 0.14 * t1))
        poly = np.array([
            [tx, y_top],
            [tx - half_w, y_bot],
            [tx + half_w, y_bot],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [poly], 255)

    # Ствол ёлки
    trunk_w = int(width * 0.035)
    cv2.rectangle(mask, (tx - trunk_w // 2, base_y), (tx + trunk_w // 2, base_y + int(height * 0.04)), 255, -1)

    # Несколько подвесных новогодних шаров
    ornaments: List[Tuple[int, int, int]] = [
        (int(width * 0.74), int(height * 0.34), int(width * 0.022)),
        (int(width * 0.83), int(height * 0.42), int(width * 0.025)),
        (int(width * 0.72), int(height * 0.48), int(width * 0.020)),
        (int(width * 0.20), int(height * 0.52), int(width * 0.022)),
    ]
    for ox, oy, rad in ornaments:
        cv2.line(mask, (ox, max(0, oy - rad * 3)), (ox, oy - rad), 255, 2)
        cv2.circle(mask, (ox, oy), rad, 255, -1)

    return mask


def build_all_masks(width: int = 1080, height: int = 1920) -> SceneMasks:
    """Собирает все маски сцены и возвращает согласованный набор."""
    head = build_cat_head_and_ears(width, height)
    body = build_cat_body_and_tail(width, height)
    bow = build_cat_bow(width, height)
    eyes = build_eyes_region(width, height)
    tree = build_holiday_tree_and_ornaments(width, height)

    # Внутри глаз основной силуэт кота вырезаем, чтобы глаза могли моргать и двигаться
    cat_combined = cv2.bitwise_or(head, body)
    cat_combined = cv2.subtract(cat_combined, eyes)
    head_clean = cv2.subtract(head, eyes)
    body_clean = cv2.subtract(body, eyes)

    all_fg = cv2.bitwise_or(cat_combined, bow)
    all_fg = cv2.bitwise_or(all_fg, tree)

    return SceneMasks(
        cat_body=body_clean,
        cat_head=head_clean,
        cat_bow=bow,
        eyes_region=eyes,
        tree_and_ornaments=tree,
        all_foreground=all_fg,
    )


def get_eye_centers(width: int = 1080, height: int = 1920) -> Dict[str, Tuple[int, int]]:
    """Возвращает координаты центров левого и правого глаза."""
    cx = int(width * 0.50)
    ey = int(height * 0.388)
    dx = int(width * 0.082)
    return {
        "left": (cx - dx, ey),
        "right": (cx + dx, ey),
    }
