# audio_synth.py
from __future__ import annotations

import struct
import wave
from typing import List, Tuple
import numpy as np

# Частоты нот для "We wish you a merry Christmas" (C major, G4..F5)
NOTE_FREQS = {
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "C5": 523.25,
    "D5": 587.33,
    "E5": 659.25,
    "F5": 698.46,
    "G5": 783.99,
    "REST": 0.0,
}

MELODY_PATTERN: List[Tuple[str, float]] = [
    ("C5", 1.0), ("F5", 1.0), ("F5", 0.5), ("F5", 0.5),
    ("E5", 0.5), ("D5", 0.5), ("D5", 1.0), ("D5", 1.0),
    ("G4", 1.0), ("E5", 1.0), ("E5", 0.5), ("F5", 0.5),
    ("E5", 0.5), ("D5", 0.5), ("C5", 1.0), ("A4", 1.0),
    ("G4", 0.5), ("A4", 0.5), ("A4", 1.0), ("D5", 1.0),
    ("D5", 0.5), ("E5", 0.5), ("D5", 0.5), ("C5", 0.5),
    ("B4", 1.0), ("G4", 1.0), ("E5", 1.0), ("E5", 1.0),
    ("F5", 1.0), ("D5", 1.0), ("C5", 2.0),
]


def _bell_tone(freq: float, duration: float, sample_rate: int = 44100,
               amp: float = 0.22) -> np.ndarray:
    n = max(1, int(round(duration * sample_rate)))
    if freq <= 0.0:
        return np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = (0.72 * np.sin(2 * np.pi * freq * t)
           + 0.20 * np.sin(2 * np.pi * freq * 2 * t)
           + 0.08 * np.sin(2 * np.pi * freq * 3 * t))
    env = np.exp(-3.2 * t / max(0.1, duration))
    attack = min(n, int(0.012 * sample_rate))
    if attack > 0:
        env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    release = min(n, int(0.025 * sample_rate))
    if release > 0:
        env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
    return (sig * env * amp).astype(np.float32)


def synthesize_melody(total_duration: float = 8.0, tempo_bpm: float = 132.0,
                      sample_rate: int = 44100, amp: float = 0.20) -> np.ndarray:
    total = int(round(total_duration * sample_rate))
    out = np.zeros(total, dtype=np.float32)
    beat = 60.0 / tempo_bpm
    cursor = 0
    idx = 0
    while cursor < total:
        note, beats = MELODY_PATTERN[idx % len(MELODY_PATTERN)]
        dur = beats * beat
        tone = _bell_tone(NOTE_FREQS.get(note, 0.0), dur, sample_rate=sample_rate, amp=amp)
        end = min(total, cursor + len(tone))
        out[cursor:end] += tone[: end - cursor]
        cursor = end
        idx += 1
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def synthesize_meow(sample_rate: int = 44100, duration: float = 0.52,
                    amp: float = 0.34) -> np.ndarray:
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    p = t / max(1e-5, duration)
    f0 = 420.0 + 360.0 * np.sin(np.pi * np.clip(p * 1.15, 0.0, 1.0)) - 140.0 * (p ** 2)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)
    voice = (0.55 * np.sin(phase) + 0.28 * np.sin(2 * phase)
             + 0.14 * np.sin(3 * phase) + 0.06 * np.sin(4 * phase))
    rng = np.random.default_rng(909)
    breath = rng.standard_normal(n).astype(np.float32) * 0.05
    env = np.sin(np.pi * np.clip(p, 0.0, 1.0)) ** 0.75
    raw = (voice + breath) * env
    kernel = np.ones(9, dtype=np.float32) / 9.0
    smooth = np.convolve(raw, kernel, mode="same")
    peak = float(np.max(np.abs(smooth))) + 1e-6
    return np.clip((smooth / peak) * amp, -1.0, 1.0).astype(np.float32)


def _place(mix: np.ndarray, sound: np.ndarray, at: float, sr: int, gain: float = 1.0) -> None:
    i = int(round(at * sr))
    if i >= len(mix):
        return
    end = min(len(mix), i + len(sound))
    mix[i:end] += sound[: end - i] * gain


def build_audio_track(output_wav: str = "holiday_cat_audio.wav",
                      total_duration: float = 14.0,
                      meow_time: float = 8.72,
                      sample_rate: int = 44100) -> str:
    """14-секундная дорожка: тихое цифровое вступление, мелодия с 3.25 с, «мяу», финальный перезвон."""
    total = int(round(total_duration * sample_rate))
    mix = np.zeros(total, dtype=np.float32)
    rng = np.random.default_rng(7)

    # 1. Вступление: редкие цифровые блипы, пока собирается контур
    tcur = 0.28
    notes = [1046.5, 1174.7, 1318.5, 1568.0, 1760.0, 2093.0]
    while tcur < 3.05:
        f = float(rng.choice(notes))
        tone = _bell_tone(f, 0.085, sample_rate=sample_rate, amp=float(rng.uniform(0.025, 0.055)))
        _place(mix, tone, tcur, sample_rate)
        if rng.random() < 0.25:
            click = (rng.standard_normal(120).astype(np.float32)
                     * np.linspace(1.0, 0.0, 120, dtype=np.float32) * 0.02)
            _place(mix, click, tcur + 0.01, sample_rate)
        tcur += float(rng.uniform(0.10, 0.30))

    # 2. Мелодия начинается вместе с оживлением кота
    melody_start = 3.25
    melody = synthesize_melody(total_duration=max(0.5, total_duration - melody_start),
                               tempo_bpm=134.0, sample_rate=sample_rate, amp=0.19)
    _place(mix, melody, melody_start, sample_rate)

    # 3. «Мяу» на появлении mew!
    meow = synthesize_meow(sample_rate=sample_rate, duration=0.52, amp=0.30)
    _place(mix, meow, meow_time, sample_rate)

    # 4. Мягкое мерцание на сердечках
    for i, f in enumerate((1318.5, 1568.0, 2093.0)):
        tone = _bell_tone(f, 0.7, sample_rate=sample_rate, amp=0.055)
        _place(mix, tone, 9.35 + i * 0.16, sample_rate)

    # 5. Перезвон при появлении Merry Christmas
    for i, f in enumerate((523.25, 659.25, 783.99, 1046.5)):
        tone = _bell_tone(f, 1.5, sample_rate=sample_rate, amp=0.11)
        _place(mix, tone, 10.85 + i * 0.11, sample_rate)

    # 6. Финальный аккорд
    for f in (523.25, 659.25, 783.99):
        tone = _bell_tone(f, 2.4, sample_rate=sample_rate, amp=0.06)
        _place(mix, tone, 12.55, sample_rate)

    # Огибающие
    fade_in = int(0.10 * sample_rate)
    mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    fade_start = int(13.05 * sample_rate)
    if fade_start < total:
        mix[fade_start:] *= np.linspace(1.0, 0.0, total - fade_start, dtype=np.float32)

    peak = float(np.max(np.abs(mix))) + 1e-6
    if peak > 0.88:
        mix *= 0.88 / peak

    pcm16 = np.int16(np.clip(mix, -1.0, 1.0) * 32767.0)
    with wave.open(output_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm16)}h", *pcm16))
    return output_wav
