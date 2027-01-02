"""Укладка замены во фрагменте другой длины. Без зависимости от Qt.

Выбор хранится в meta["fit"] = {"short": режим, "long": режим} и применяется
заново при любых границах фрагмента. Паузы и замирания не впечатываются в
материал замены: дополненные файлы строятся в кэше и пересчитываются.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from Render import _ffmpeg_executable, _ffprobe

TOL = 0.02                      # с: такая разница длин не считается разницей
MODES = ("start", "center", "end", "stretch")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def plan(slot: float, video_len: float | None, audio_len: float | None,
         has_video: bool, has_audio: bool, image: bool = False,
         same_source: bool = False, fit: dict | None = None) -> dict:
    """Что получится из фрагмента длиной slot.

    video_len/audio_len — длина замены канала или None, если канал прежний.
    Возвращает case (None | "short" | "long"), total, stretch_allowed и для
    каждого канала lead — сдвиг его начала от начала результата.
    """
    fit = fit or {}
    replaced = [v for v in (video_len, audio_len) if v is not None]
    video_taken = video_len is not None or image
    full = same_source or ((video_taken or not has_video) and
                           (audio_len is not None or not has_audio))
    longest = max(replaced, default=slot)
    case = None
    if full and replaced:
        total = longest
    elif longest > slot + TOL:
        case, total = "long", longest
    elif replaced and longest < slot - TOL:
        case, total = "short", slot
    else:
        total = slot
    stretch_allowed = bool(case and audio_len is not None and has_video and not video_taken)
    mode = fit.get(case, "start") if case else "start"
    if mode not in MODES or (mode == "stretch" and not stretch_allowed):
        mode = "start"
    if mode == "stretch":
        total = audio_len

    def lead(length: float) -> float:
        gap = total - length
        if gap <= TOL or mode == "stretch":
            return 0.0
        return {"start": 0.0, "center": gap / 2.0, "end": gap}[mode]

    lengths = {"video": video_len if video_len is not None else (total if image else slot),
               "audio": audio_len if audio_len is not None else slot}
    return {"case": case, "total": total, "mode": mode, "stretch_allowed": stretch_allowed,
            "channels": {name: {"length": length, "lead": lead(length),
                                "pad": mode != "stretch" and total - length > TOL}
                         for name, length in lengths.items()}}


def job(kind: str, segments: list, lead: float, total: float, fmt: dict) -> dict:
    """segments — [(файл, начало, конец)] в секундах, по порядку."""
    return {"kind": kind, "segments": [[str(p), round(a, 6), round(b, 6)] for p, a, b in segments],
            "lead": round(lead, 6), "total": round(total, 6),
            "fmt": {k: fmt[k] for k in ("fps", "width", "height")} if kind == "video" else {}}


def output_path(folder: Path, spec: dict) -> str:
    stamps = []
    for path, _a, _b in spec["segments"]:
        if Path(path).is_file():
            stat = Path(path).stat()
            stamps.append([stat.st_size, stat.st_mtime_ns])
    name = hashlib.sha1(json.dumps([spec, stamps], sort_keys=True).encode()).hexdigest()[:24]
    return str(Path(folder) / f"fit_{name}{'.mkv' if spec['kind'] == 'video' else '.wav'}")


def build(output: str, spec: dict) -> str:
    """Склеить куски и дополнить тишиной (звук) или замиранием (видео)."""
    video = spec["kind"] == "video"
    lead, total, fmt = spec["lead"], spec["total"], spec["fmt"]
    cmd = [_ffmpeg_executable(), "-y", "-hide_banner", "-loglevel", "error"]
    graph, names = [], []
    inputs = 0
    for i, (path, a, b) in enumerate(spec["segments"]):
        image = Path(path).suffix.lower() in IMAGE_EXT
        info = {"has_video": True, "has_audio": False} if image else _ffprobe(path)
        length = max(0.001, b - a)
        if video:
            size = (f"scale={fmt['width']}:{fmt['height']}:force_original_aspect_ratio=decrease,"
                    f"pad={fmt['width']}:{fmt['height']}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p")
            if info["has_video"]:
                if image:
                    cmd += ["-loop", "1", "-t", f"{length:.6f}"]
                    a = 0.0
                cmd += ["-i", path]
                graph.append(f"[{inputs}:v:0]trim=start={a:.6f}:end={a + length:.6f},setpts=PTS-STARTPTS,"
                             f"fps={fmt['fps']:.6f},{size}[p{i}]")
                inputs += 1
            else:
                graph.append(f"color=c=black:s={fmt['width']}x{fmt['height']}:r={fmt['fps']:.6f}:"
                             f"d={length:.6f},setsar=1,format=yuv420p[p{i}]")
        else:
            norm = "aformat=sample_rates=48000:channel_layouts=stereo"
            if info["has_audio"]:
                cmd += ["-i", path]
                graph.append(f"[{inputs}:a:0]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS,"
                             f"{norm},apad=whole_dur={length:.6f},atrim=duration={length:.6f}[p{i}]")
                inputs += 1
            else:
                graph.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={length:.6f}[p{i}]")
        names.append(f"[p{i}]")
    joined = "".join(names) + f"concat=n={len(names)}:v={int(video)}:a={int(not video)}"
    if video:
        joined += (f",tpad=start_duration={lead:.6f}:start_mode=clone:stop_mode=clone:"
                   f"stop_duration={total:.6f},trim=duration={total:.6f},setpts=PTS-STARTPTS[out]")
        codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-an"]
    else:
        delay = int(round(lead * 1000))
        joined += (f",adelay={delay}:all=1,apad=whole_dur={total:.6f},"
                   f"atrim=duration={total:.6f}[out]")
        codec = ["-c:a", "pcm_s16le"]
    graph.append(joined)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".part" + target.suffix)
    result = subprocess.run(cmd + ["-filter_complex", ";".join(graph), "-map", "[out]"] + codec + [str(tmp)],
                            capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Не удалось подготовить замену: "
                           + result.stderr.decode("utf-8", "replace")[-2000:])
    os.replace(tmp, target)
    return str(target)
