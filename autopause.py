"""Автовыбор режима паузы по двум кадрам: в её начале и в конце.

  кадры почти одинаковы                  -> вырезка (скачка не будет видно)
  сменилась сцена                        -> вырезка (склейка выглядит естественно)
  движение не объясняется сдвигом        -> ускорение (настоящие кадры, без артефактов)
  движение малое                         -> по движению
  движение среднее                       -> RIFE / оптический поток
  движение большое                       -> ускорение
Пороги подобраны на тестовых картинках; подправьте под свой материал.
"""
from __future__ import annotations

import subprocess

import numpy as np

from Render import _ffmpeg_executable

W, H = 320, 180
SAME_MEAN, SAME_BLOCK = 2.5, 8.0      # средняя разность яркости: кадр и худший квадрат 20x20
SCENE_HIST, SCENE_MEAN = 0.6, 30.0    # сходство гистограмм и разность при смене сцены
RESIDUAL = 22.0                       # ошибка после совмещения по оптическому потоку
SMALL_MOVE = 0.02                     # смещение в долях ширины кадра
LARGE_MOVE_GPU, LARGE_MOVE_CPU = 0.10, 0.05


def frame(media: str, at: float) -> np.ndarray:
    for t in (at, max(0.0, at - 0.2), 0.0):
        raw = subprocess.run(
            [_ffmpeg_executable(), "-loglevel", "error", "-ss", f"{t:.4f}", "-i", str(media),
             "-frames:v", "1", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        if len(raw) == W * H:
            return np.frombuffer(raw, np.uint8).reshape(H, W)
    raise RuntimeError(f"Не удалось прочитать кадр: {media}")


def _blocks(diff: np.ndarray) -> np.ndarray:
    return diff.reshape(H // 20, 20, W // 20, 20).mean(axis=(1, 3))


def choose(a: np.ndarray, b: np.ndarray, gpu: bool) -> str:
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    if diff.mean() < SAME_MEAN and _blocks(diff).max() < SAME_BLOCK:
        return "cut"
    ha, hb = (np.histogram(x, 32, (0, 256))[0].astype(float) for x in (a, b))
    if diff.mean() > SCENE_MEAN and np.corrcoef(ha, hb)[0, 1] < SCENE_HIST:
        return "cut"
    try:
        import cv2
    except ImportError:
        return "accelerate"
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)
    grid = np.dstack(np.meshgrid(np.arange(W), np.arange(H))).astype(np.float32)
    back = cv2.remap(b, grid + flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    error = np.abs(a.astype(np.float32) - back.astype(np.float32))
    if _blocks(error).max() > RESIDUAL:
        return "accelerate"
    magnitude = np.linalg.norm(flow, axis=2)
    moving = magnitude[diff > 6]             # только там, где картинка изменилась
    move = float(np.percentile(moving, 90)) / W if moving.size else 0.0
    if move <= SMALL_MOVE:
        return "motion"
    return "rife" if move <= (LARGE_MOVE_GPU if gpu else LARGE_MOVE_CPU) else "accelerate"
