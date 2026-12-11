# noise_and_fx.py
from __future__ import annotations

from typing import List, Tuple
import cv2
import numpy as np


def fluff_noise(length: int, seed: int = 42, amp: float = 1.0, smooth_kernel: int = 5) -> np.ndarray:
    """Генерирует сглаженный 'пушистый' 1D-сигнал для органичного дрожания и сборки."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal(length + smooth_kernel * 2).astype(np.float32)
    kernel = np.ones(smooth_kernel, dtype=np.float32) / float(smooth_kernel)
    smoothed = np.convolve(raw, kernel, mode="same")[smooth_kernel : smooth_kernel + length]
    std = float(np.std(smoothed)) + 1e-6
    normalized = (smoothed - float(np.mean(smoothed))) / std
    return (normalized * amp).astype(np.float32)


def generate_matrix_rain_columns(
    cols: int,
    rows: int,
    t: float,
    seed: int = 101,
) -> np.ndarray:
    """
    Возвращает массив яркости (0.0..1.0) для фонового потока 0 и 1.
    Каждый столбец падает со своей скоростью и фазой.
    """
    rng = np.random.default_rng(seed)
    col_speeds = rng.uniform(4.5, 11.5, size=cols).astype(np.float32)
    col_offsets = rng.uniform(0.0, float(rows), size=cols).astype(np.float32)
    col_trail = rng.uniform(5.0, 14.0, size=cols).astype(np.float32)

    row_idx = np.arange(rows, dtype=np.float32)[:, None]
    head_pos = (col_offsets[None, :] + t * col_speeds[None, :]) % float(rows)
    dist = (head_pos - row_idx) % float(rows)

    rain = np.exp(-dist / np.maximum(1.0, col_trail[None, :]))
    rain = np.where(dist <= col_trail[None, :], rain, 0.0)

    # Лёгкое мерцание отдельных ячеек
    twinkle = 0.75 + 0.25 * np.sin(t * 9.0 + row_idx * 0.7 + np.arange(cols)[None, :] * 1.3)
    return np.clip(rain * twinkle, 0.0, 1.0).astype(np.float32)


def build_assembly_field(
    width: int,
    height: int,
    cell_w: int,
    cell_h: int,
    seed: int = 7,
) -> np.ndarray:
    """
    Формирует карту порогов (0.05..0.95) для сборки силуэта из 0 и 1.
    Сборка идёт снизу вверх с волнами и органическим шумом.
    """
    cols = width // cell_w
    rows = height // cell_h
    rng = np.random.default_rng(seed)

    y_norm = np.linspace(1.0, 0.0, rows, dtype=np.float32)[:, None]
    x_wave = 0.08 * np.sin(np.linspace(0.0, np.pi * 3.0, cols, dtype=np.float32))[None, :]
    jitter = rng.uniform(-0.14, 0.14, size=(rows, cols)).astype(np.float32)

    field = y_norm * 0.78 + x_wave + jitter + 0.10
    field = cv2.GaussianBlur(field, (5, 5), 0)
    return np.clip(field, 0.04, 0.96).astype(np.float32)


def draw_bokeh_and_lights(
    canvas: np.ndarray,
    t: float,
    seed: int = 2026,
) -> np.ndarray:
    """Добавляет мягкие новогодние огоньки и боке на тёмный фон (BGR)."""
    h, w, _ = canvas.shape
    rng = np.random.default_rng(seed)
    fx_layer = np.zeros_like(canvas, dtype=np.float32)

    # Цвета огоньков в формате BGR: тёплое золото, красный, изумруд, мягкий циан
    palette: List[Tuple[float, float, float]] = [
        (90.0, 215.0, 255.0),
        (75.0, 75.0, 255.0),
        (130.0, 245.0, 130.0),
        (240.0, 210.0, 110.0),
    ]

    num_lights = 36
    for i in range(num_lights):
        base_x = float(rng.uniform(0.06, 0.94)) * w
        base_y = float(rng.uniform(0.08, 0.85)) * h
        phase = float(rng.uniform(0.0, np.pi * 2.0))
        freq = float(rng.uniform(0.8, 2.2))
        radius = int(rng.uniform(14, 38))

        drift_x = float(np.sin(t * 0.7 + phase)) * 18.0
        drift_y = float(np.cos(t * 0.55 + phase * 1.3)) * 14.0
        pulse = 0.35 + 0.65 * (0.5 + 0.5 * float(np.sin(t * freq + phase)))

        cx = int(np.clip(base_x + drift_x, 0, w - 1))
        cy = int(np.clip(base_y + drift_y, 0, h - 1))
        bgr = palette[i % len(palette)]

        orb = np.zeros_like(fx_layer)
        cv2.circle(orb, (cx, cy), radius, bgr, -1)
        orb = cv2.GaussianBlur(orb, (0, 0), sigmaX=radius * 0.65, sigmaY=radius * 0.65)
        fx_layer += orb * (pulse * 0.28)

    out = canvas.astype(np.float32) + fx_layer
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_animated_eyes(
    canvas: np.ndarray,
    left_center: Tuple[int, int],
    right_center: Tuple[int, int],
    t: float,
    active_since: float,
) -> None:
    """Рисует ожившие глаза кота: плавное раскрытие, взгляд и моргание."""
    if t < active_since:
        return

    dt = t - active_since
    open_progress = float(np.clip(dt / 0.45, 0.0, 1.0))
    # Плавный ease-out
    open_progress = 1.0 - (1.0 - open_progress) ** 3

    # Периодическое моргание раз в ~2.8 сек
    cycle = (dt % 2.8)
    blink_factor = 1.0
    if cycle < 0.18:
        # Закрытие и быстрое открытие
        blink_factor = abs((cycle / 0.09) - 1.0)

    effective_open = max(0.04, open_progress * blink_factor)

    # Лёгкий живой взгляд по сторонам
    look_x = int(round(float(np.sin(dt * 1.7)) * 9.0))
    look_y = int(round(float(np.cos(dt * 1.1)) * 4.0))

    iris_rx = 26
    iris_ry = max(2, int(round(26 * effective_open)))
    pupil_rx = 9
    pupil_ry = max(1, int(round(13 * effective_open)))

    for base_x, base_y in (left_center, right_center):
        ex = base_x + look_x
        ey = base_y + look_y

        # Тёмная подложка под глазом, чтобы символы фона не мешали
        cv2.ellipse(canvas, (base_x, base_y), (32, max(4, int(round(32 * effective_open)))), 0, 0, 360, (8, 12, 10), -1)

        # Радужка (свежий зелёно-изумрудный акцент в BGR)
        cv2.ellipse(canvas, (ex, ey), (iris_rx, iris_ry), 0, 0, 360, (130, 255, 165), 2, cv2.LINE_AA)
        cv2.ellipse(canvas, (ex, ey), (max(1, iris_rx - 2), max(1, iris_ry - 2)), 0, 0, 360, (45, 95, 55), -1)

        # Зрачок и блик
        if effective_open > 0.15:
            cv2.ellipse(canvas, (ex, ey), (pupil_rx, pupil_ry), 0, 0, 360, (245, 255, 250), -1, cv2.LINE_AA)
            hx = ex - 7
            hy = ey - max(2, int(round(7 * effective_open)))
            cv2.circle(canvas, (hx, hy), 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_magical_merry_christmas(
    canvas: np.ndarray,
    t: float,
    start_time: float,
    duration: float = 1.4,
) -> np.ndarray:
    """
    Магическое проявление надписи 'Merry Christmas' в нижней части экрана:
    мягкое свечение, двоение/мерцание на старте и искорки вокруг букв.
    """
    if t < start_time:
        return canvas

    p = float(np.clip((t - start_time) / duration, 0.0, 1.0))
    smooth_p = p * p * (3.0 - 2.0 * p)

    h, w, _ = canvas.shape
    text = "Merry Christmas"
    font = cv2.FONT_HERSHEY_DUPLEX
    # Масштабируем надпись под ширину кадра, чтобы работало на любом разрешении
    unit = w / 1080.0
    scale = 1.72 * unit
    thickness = max(1, int(round(3 * unit)))

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    tx = (w - tw) // 2
    ty = int(h * 0.81)

    # putText/circle в OpenCV 5 рисуют только по CV_8U, поэтому слои держим
    # 8-битными, а в float переводим уже перед смешиванием.
    layer = np.zeros_like(canvas)
    glow = np.zeros_like(canvas)

    # Лёгкий магический сдвиг слоёв в начале проявления
    spread = int(round((1.0 - smooth_p) * 18.0 * unit))
    shimmer = 0.82 + 0.18 * float(np.sin(t * 7.5))

    # Тёплое золотое свечение
    cv2.putText(glow, text, (tx, ty), font, scale, (75, 210, 255), thickness + max(2, int(round(10 * unit))), cv2.LINE_AA)
    if spread > 0:
        halo = thickness + max(1, int(round(4 * unit)))
        cv2.putText(glow, text, (tx - spread, ty), font, scale, (220, 190, 90), halo, cv2.LINE_AA)
        cv2.putText(glow, text, (tx + spread, ty), font, scale, (90, 110, 255), halo, cv2.LINE_AA)

    glow = cv2.GaussianBlur(glow.astype(np.float32), (0, 0), sigmaX=18.0 * unit, sigmaY=18.0 * unit)

    # Основной текст (тёплый белый с кремовым оттенком)
    cv2.putText(layer, text, (tx, ty), font, scale, (240, 250, 255), thickness, cv2.LINE_AA)

    # Магические искорки вокруг надписи
    rng = np.random.default_rng(777)
    num_sparks = int(28 * smooth_p)
    for i in range(num_sparks):
        sx = int(rng.integers(max(20, tx - 30), min(w - 20, tx + tw + 30)))
        sy = int(rng.integers(max(20, ty - th - 35), min(h - 20, ty + baseline + 25)))
        spark_phase = float(np.sin(t * 10.0 + i * 1.7))
        if spark_phase > 0.15:
            r = max(1, int(round((2 + 4 * spark_phase) * unit)))
            cv2.circle(layer, (sx, sy), r, (140, 240, 255), -1, cv2.LINE_AA)

    combined_fx = (glow * 0.95 + layer.astype(np.float32) * shimmer) * smooth_p
    result = canvas.astype(np.float32) + combined_fx
    return np.clip(result, 0, 255).astype(np.uint8)
