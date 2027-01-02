"""Переход на месте сжатой паузы: по движению (minterpolate) или RIFE.

RIFE нужна видеокарта; без неё используется оптический поток OpenCV на CPU.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from PySide6.QtWidgets import QApplication

from models import MODELS_DIR
from Render import _ffmpeg_executable

FPS = 25
EXE = "rife-ncnn-vulkan" + (".exe" if os.name == "nt" else "")
RIFE_URL = ("https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/"
            f"rife-ncnn-vulkan-20221029-{'windows' if os.name == 'nt' else 'ubuntu'}.zip")
NOWINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(cmd, cancelled):
    """Запуск без заморозки окна и с возможностью отмены."""
    import tempfile
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log, creationflags=NOWINDOW)
        while proc.poll() is None:
            QApplication.processEvents()
            if cancelled():
                proc.kill(); proc.wait()
                raise RuntimeError("Отменено")
            try:
                proc.wait(0.05)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            log.seek(0)
            raise RuntimeError(log.read().decode("utf-8", "replace")[-500:] or f"Код {proc.returncode}")


def ensure_rife(cancelled) -> Path:
    """Папка models/rife с программой и моделью; нет — берём из PATH или качаем."""
    target = MODELS_DIR / "rife"
    ok = lambda d: (d / EXE).is_file() and (d / "rife-v4.6" / "flownet.bin").is_file()
    if ok(target):
        return target
    MODELS_DIR.mkdir(exist_ok=True)
    found = shutil.which(EXE)
    if found and ok(Path(found).parent):
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(Path(found).parent, target)
        if ok(target):                      # старое удаляем только после проверки копии
            shutil.rmtree(Path(found).parent / "rife-v4.6", ignore_errors=True)
            Path(found).unlink(missing_ok=True)
            return target
    archive = MODELS_DIR / "rife.zip.part"

    def progress(*_):
        QApplication.processEvents()
        if cancelled():
            raise RuntimeError("Отменено")
    try:
        urllib.request.urlretrieve(RIFE_URL, archive, progress)
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                parts = Path(info.filename).parts[1:]
                wanted = parts and (parts[0] == "rife-v4.6" or parts[0] == EXE or parts[0].endswith(".dll"))
                if wanted and not info.is_dir():
                    out = target.joinpath(*parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(info))
    finally:
        archive.unlink(missing_ok=True)
    if not ok(target):
        raise RuntimeError("Не удалось получить RIFE")
    (target / EXE).chmod(0o755)
    return target


def has_gpu() -> bool:
    """Есть ли видеокарта (встроенная или дискретная) с поддержкой Vulkan."""
    class Info(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                    ("app", ctypes.c_void_p), ("layers", ctypes.c_uint32), ("layerNames", ctypes.c_void_p),
                    ("exts", ctypes.c_uint32), ("extNames", ctypes.c_void_p)]
    try:
        vk = ctypes.CDLL("vulkan-1.dll" if os.name == "nt" else "libvulkan.so.1")
        instance, count = ctypes.c_void_p(), ctypes.c_uint32()
        if vk.vkCreateInstance(ctypes.byref(Info(sType=1)), None, ctypes.byref(instance)):
            return False
        try:
            vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
            devices = (ctypes.c_void_p * count.value)()
            vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices)
            for device in devices:
                props = (ctypes.c_uint32 * 1024)()
                vk.vkGetPhysicalDeviceProperties(ctypes.c_void_p(device), props)
                if props[4] in (1, 2):       # deviceType: 4 — это программный (CPU)
                    return True
            return False
        finally:
            vk.vkDestroyInstance(instance, None)
    except (OSError, AttributeError):
        return False


def _flow_frames(ends, steps, out: Path, cancelled) -> None:
    """Альтернатива для CPU: кадры сдвигаются вдоль оптического потока (OpenCV DIS)."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Установите: pip install opencv-python-headless") from exc
    # imdecode/tofile: cv2.imread на Windows не понимает кириллицу в пути
    a, b = (cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in ends)
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ab, ba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    height, width = ga.shape
    grid = np.dstack(np.meshgrid(np.arange(width), np.arange(height))).astype(np.float32)
    for i, s in enumerate(steps):
        QApplication.processEvents()
        if cancelled():
            raise RuntimeError("Отменено")
        wa = cv2.remap(a, grid - s * ab, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, grid - (1 - s) * ba, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.imencode(".png", cv2.addWeighted(wa, 1 - s, wb, s, 0))[1].tofile(str(out / f"{i}.png"))


def make(folder, method: str, a: tuple, b: tuple, target: float, size: tuple, cancelled) -> str:
    """Клип перехода длиной target секунд. a, b = (файл, секунда) крайних кадров."""
    if method == "rife" and not has_gpu():
        method = "flow"                      # без видеокарты архив RIFE даже не качаем
    frames = max(2, round(target * FPS))
    width, height = size
    stamps = [(p, round(t, 4), Path(p).stat().st_mtime_ns) for p, t in (a, b)]
    key = hashlib.sha1(f"{method}|{stamps}|{frames}|{size}".encode()).hexdigest()[:20]
    Path(folder).mkdir(parents=True, exist_ok=True)
    output = Path(folder).resolve() / f"smooth_{key}.mp4"
    if output.exists():
        return str(output)
    ff = _ffmpeg_executable()
    work = output.with_suffix(".d")
    out = work / "out"
    out.mkdir(parents=True, exist_ok=True)
    try:
        ends = []
        for i, (media, t) in enumerate((a, b)):
            png = work / f"end{i}.png"
            for at in (t, max(0.0, t - 0.2), 0.0):        # у самого конца кадра может не быть
                _run([ff, "-y", "-loglevel", "error", "-ss", f"{at:.4f}", "-i", str(media),
                      "-frames:v", "1", "-vf", f"scale={width}:{height}", str(png)], cancelled)
                if png.is_file():
                    break
            ends.append(png)
        steps = [(i + 1) / (frames + 1) for i in range(frames)]
        if method == "rife":
            try:
                rife = ensure_rife(cancelled)
                for i, t in enumerate(steps):
                    _run([str(rife / EXE), "-m", str(rife / "rife-v4.6"), "-0", str(ends[0]),
                          "-1", str(ends[1]), "-s", f"{t:.5f}", "-o", str(out / f"{i}.png")], cancelled)
            except Exception:
                if cancelled():
                    raise
                _flow_frames(ends, steps, out, cancelled)     # RIFE не запустился
        elif method == "flow":
            _flow_frames(ends, steps, out, cancelled)
        else:   # A A B B с шагом 1 с: переход лежит между 1-й и 2-й секундой
            for n, src in enumerate((ends[0], ends[0], ends[1], ends[1])):
                shutil.copyfile(src, work / f"m{n}.png")
            _run([ff, "-y", "-loglevel", "error", "-framerate", "1", "-i", str(work / "m%d.png"), "-vf",
                  f"format=yuv444p,minterpolate=fps={frames + 1}:mi_mode=mci:scd=none,"
                  f"trim=start_frame={frames + 2}:end_frame={2 * frames + 2},setpts=N/TB",
                  "-fps_mode", "passthrough", "-start_number", "0", str(out / "%d.png")], cancelled)
        part = output.with_suffix(".part.mp4")
        _run([ff, "-y", "-loglevel", "error", "-framerate", str(FPS),
              "-start_number", "0", "-i", str(out / "%d.png"), "-c:v", "libx264", "-preset", "veryfast",
              "-crf", "18", "-pix_fmt", "yuv420p", str(part)], cancelled)
        part.replace(output)
        return str(output)
    finally:
        shutil.rmtree(work, ignore_errors=True)
