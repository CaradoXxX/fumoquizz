# main.py
"""Сборка ролика: ASCII-сцена 1080x1180 + панель редактора + звук."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from ascii_renderer import GlyphRenderer
from audio_synth import build_audio_track
from editor_panel import EditorPanel
from scene import SCENE_H, SCENE_W, ScenePainter

EDITOR_H = 740


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ASCII-кот из 0 и 1: рождественский ролик 9:16")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--duration", type=float, default=14.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scale", type=float, default=1.0,
                   help="Масштаб вывода (0.667 = 720x1280 для превью)")
    p.add_argument("--render-scale", type=float, default=0.55,
                   help="Внутреннее разрешение сцены (0.55 быстрее в ~3 раза)")
    p.add_argument("--crf", type=int, default=19, help="Качество H.264 (меньше = лучше)")
    p.add_argument("--output", type=str, default="final_merry_christmas_cat.mp4")
    p.add_argument("--no-editor", action="store_true", help="Без панели редактора снизу")
    p.add_argument("--still", type=float, default=None,
                   help="Отрисовать один кадр в момент t и выйти")
    p.add_argument("--still-out", type=str, default="still.png")
    p.add_argument("--keep-temp", action="store_true")
    return p.parse_args()


def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def make_frame(painter: ScenePainter, renderer: GlyphRenderer,
               editor: EditorPanel | None, t: float, idx: int, fps: int,
               with_editor: bool) -> tuple[np.ndarray, int]:
    scene = painter.render(t)
    scene_bgr = renderer.render(scene.lum, scene.col, idx, fps=fps)
    glyphs = renderer.glyph_count(scene.lum)

    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    frame[:SCENE_H, :SCENE_W] = scene_bgr
    if with_editor and editor is not None:
        frame[SCENE_H:SCENE_H + EDITOR_H] = editor.render(t, idx, glyphs)
    return frame, glyphs


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    painter = ScenePainter(seed=args.seed, render_scale=args.render_scale)
    renderer = GlyphRenderer(seed=args.seed)
    editor = EditorPanel() if not args.no_editor else None

    if args.still is not None:
        frame, glyphs = make_frame(painter, renderer, editor, args.still,
                                    int(round(args.still * args.fps)), args.fps,
                                    not args.no_editor)
        cv2.imwrite(args.still_out, frame)
        print(f"Кадр t={args.still:.2f}s сохранён: {args.still_out} (глифов: {glyphs})")
        return

    total_frames = max(1, int(round(args.duration * args.fps)))
    out_w = int(round(1080 * args.scale / 2) * 2)
    out_h = int(round(1920 * args.scale / 2) * 2)

    temp_dir = Path("_build_tmp")
    temp_dir.mkdir(exist_ok=True)
    wav_path = str(temp_dir / "holiday_audio.wav")
    silent_mp4 = str(temp_dir / "silent_cat.mp4")

    build_audio_track(output_wav=wav_path, total_duration=args.duration,
                      meow_time=min(args.duration - 0.5, 8.72),
                      sample_rate=44100)

    exe = ffmpeg_exe()
    use_pipe = exe is not None
    proc = None
    writer = None

    if use_pipe:
        cmd = [
            exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}", "-r", str(args.fps), "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-shortest", args.output,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        writer = cv2.VideoWriter(silent_mp4, cv2.VideoWriter_fourcc(*"mp4v"),
                                 float(args.fps), (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError("Не удалось открыть VideoWriter")

    start = time.perf_counter()
    try:
        for idx in range(total_frames):
            t = idx / float(args.fps)
            frame, glyphs = make_frame(painter, renderer, editor, t, idx,
                                       args.fps, not args.no_editor)
            if args.scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            if use_pipe:
                assert proc is not None and proc.stdin is not None
                proc.stdin.write(frame.tobytes())
            else:
                assert writer is not None
                writer.write(frame)
            if idx % 30 == 0 or idx == total_frames - 1:
                done = idx + 1
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (total_frames - done)
                print(f"  кадр {done}/{total_frames}  t={t:5.2f}s  глифов {glyphs}  "
                      f"осталось ~{eta:4.0f}s", flush=True)
    finally:
        if use_pipe and proc is not None:
            assert proc.stdin is not None
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            proc.wait()
            if proc.returncode != 0:
                print("ffmpeg stderr:", stderr[-2000:])
        if writer is not None:
            writer.release()

    if not use_pipe:
        # Без ffmpeg: беззвучное видео + отдельный WAV
        shutil.copyfile(silent_mp4, args.output)
        print("ffmpeg не найден: сохранено видео без звука.")
        print(f"Аудио: {wav_path}")
    elif not args.keep_temp:
        for p in (wav_path,):
            Path(p).unlink(missing_ok=True)
        try:
            temp_dir.rmdir()
        except OSError:
            pass

    elapsed = time.perf_counter() - t0
    print(f"Готово за {elapsed:.1f} c: {args.output} ({out_w}x{out_h}, {args.fps} fps)")

    cap = cv2.VideoCapture(args.output)
    if cap.isOpened():
        print(f"Проверка: кадров {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}, "
              f"{cap.get(cv2.CAP_PROP_FPS):.1f} fps, "
              f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        cap.release()


if __name__ == "__main__":
    main()
