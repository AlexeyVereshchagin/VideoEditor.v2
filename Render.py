"""Экспорт монтажной последовательности через FFmpeg.

Входом служат исходный путь и плоский список фрагментов визуального таймлайна.
Каждый сегмент может ссылаться на собственный source, иметь ускорение, mute,
подмену видео/изображением или отдельную подмену звуковой дорожки.
Исходные файлы никогда не перезаписываются.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable, Iterable

Progress = Callable[[float, str], None]
Cancel = Callable[[], bool]

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus"}


def _ffmpeg_executable() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg не найден. Установите FFmpeg или пакет imageio-ffmpeg.") from exc


def _ffprobe(path: str | Path) -> dict:
    """Получить сведения о потокаx. Использует ffprobe, затем PyAV как fallback."""
    probe = shutil.which("ffprobe")
    raw = None
    if probe:
        cmd = [probe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if p.returncode == 0:
            raw = json.loads(p.stdout)
        else:
            raise RuntimeError(f"ffprobe не смог открыть {path}: {p.stderr[-1000:]}")
    if raw is not None:
        streams = raw.get("streams", [])
        video = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
        duration = float(raw.get("format", {}).get("duration") or 0.0)
        fps = 25.0
        if video:
            txt = video.get("avg_frame_rate") or video.get("r_frame_rate") or "25/1"
            try:
                a, b = txt.split("/"); fps = float(a) / max(1.0, float(b))
            except Exception:
                pass
        return {"has_video": video is not None, "has_audio": audio is not None,
                "duration": duration, "fps": max(1.0, min(120.0, fps)),
                "width": int(video.get("width") or 1280) if video else 1280,
                "height": int(video.get("height") or 720) if video else 720}

    try:
        import av  # type: ignore
        with av.open(str(path)) as container:
            video = next((s for s in container.streams if s.type == "video"), None)
            audio = next((s for s in container.streams if s.type == "audio"), None)
            duration = float(container.duration or 0) / 1_000_000.0
            if duration <= 0:
                durations = []
                for stream in container.streams:
                    if stream.duration is not None and stream.time_base is not None:
                        durations.append(float(stream.duration * stream.time_base))
                duration = max(durations, default=0.0)
            fps = float(video.average_rate) if video and video.average_rate else 25.0
            return {"has_video": video is not None, "has_audio": audio is not None,
                    "duration": duration, "fps": max(1.0, min(120.0, fps)),
                    "width": int(video.codec_context.width) if video else 1280,
                    "height": int(video.codec_context.height) if video else 720}
    except Exception as exc:
        raise RuntimeError(f"Не удалось прочитать медиапотоки {path}. Установите ffprobe или PyAV: {exc}") from exc


def _atempo(speed: float) -> str:
    """Разложить коэффициент atempo на поддерживаемые звенья 0.5..2."""
    v = max(0.01, float(speed))
    factors = []
    while v > 2.0:
        factors.append(2.0); v /= 2.0
    while v < 0.5:
        factors.append(0.5); v /= 0.5
    factors.append(v)
    return ",".join(f"atempo={x:.8f}" for x in factors)


def _normalise_kind(path: str, kind: str | None) -> str:
    kind = (kind or "auto").lower()
    if kind != "auto":
        return kind
    ext = Path(path).suffix.lower()
    if ext in _IMAGE_EXT:
        return "image"
    if ext in _AUDIO_EXT:
        return "audio"
    return "video"


# Всё описание монтажа передаётся в командной строке, а Windows ограничивает её
# 32 767 символами (WinError 206 «слишком длинное имя файла»). Поэтому длинный
# монтаж собирается частями, а части склеиваются без повторного кодирования видео.
BATCH = 25


def render_project(source_path: str | Path, output_path: str | Path,
                   segments: Iterable[dict], progress: Progress | None = None,
                   cancel: Cancel | None = None) -> dict:
    segments = [dict(x) for x in segments]
    used = [x for x in segments if not x.get("cut") and float(x["end"]) > float(x["start"])]
    if len(used) <= BATCH:
        return _render(source_path, output_path, segments, progress, cancel)
    report = progress or (lambda f, t: None)
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    # Общий формат для всех частей — по первому куску с картинкой.
    fmt = None
    if not any(x.get("drop_video") for x in used):
        for x in used:
            path = x.get("replacement_path") or x.get("source") or source_path
            info = _ffprobe(path)
            if not info["has_video"]:
                info = _ffprobe(x.get("source") or source_path)
            if info["has_video"]:
                fmt = info
                break
    fmt = fmt or {"has_video": False}

    with tempfile.TemporaryDirectory(dir=output.parent, prefix="parts_") as folder:
        names, total = [], 0.0
        count = (len(used) + BATCH - 1) // BATCH
        for n in range(count):
            def part_progress(f, text, n=n):
                report(0.95 * (n + f) / count, f"Часть {n + 1}/{count}: {text}")
            name = f"{n:05d}.mkv"
            done = _render(source_path, Path(folder) / name, used[n * BATCH:(n + 1) * BATCH],
                           part_progress, cancel, fmt)
            names.append(name)
            total += done["result_duration_ms"]
        listing = Path(folder) / "list.txt"
        listing.write_text("".join(f"file {x}\n" for x in names), encoding="ascii")
        report(0.96, "Склейка частей")
        tmp = output.with_name(output.stem + ".rendering" + output.suffix)
        cmd = [_ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
               "-i", str(listing)]
        ext = output.suffix.lower()
        if fmt["has_video"]:
            cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
        elif ext == ".flac":
            cmd += ["-c:a", "flac"]
        elif ext == ".wav":
            cmd += ["-c:a", "pcm_s16le"]
        else:
            cmd += ["-b:a", "192k"]
        if ext in {".mp4", ".mov"}:
            cmd += ["-movflags", "+faststart"]
        result = subprocess.run(cmd + [str(tmp)], capture_output=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("Не удалось склеить части: " + result.stderr.decode("utf-8", "replace")[-2000:])
        os.replace(tmp, output)
    report(1.0, "Готово")
    source_ms = sum(max(0.0, float(x.get("end", 0)) - float(x.get("start", 0))) for x in segments) * 1000.0
    return {"output": str(output), "source_duration_ms": source_ms, "result_duration_ms": total,
            "segments": len(used), "cut_duration_ms": max(0.0, source_ms - total),
            "has_video": fmt["has_video"]}


def _render(source_path: str | Path, output_path: str | Path,
            segments: Iterable[dict], progress: Progress | None = None,
            cancel: Cancel | None = None, part: dict | None = None) -> dict:
    """Собрать результат.

    Поля segment:
      source/start/end — источник и границы в секундах;
      cut — вырезать этот интервал;
      speed — множитель скорости исходного звука/видео;
      target_duration — длительность сегмента в результате;
      audio_muted — заглушить исходную аудиодорожку;
      replacement_path/replacement_kind — подмена видеоряда (video|image);
      audio_replacement_path — независимая подмена звука.
    """
    main_source = str(Path(source_path).resolve())
    output = Path(output_path).resolve()
    progress = progress or (lambda f, t: None)
    cancel = cancel or (lambda: False)
    ffmpeg = _ffmpeg_executable()

    raw_segments = list(segments)
    visual_duration = sum(max(0.0, float(x.get("end", 0)) - float(x.get("start", 0)))
                          for x in raw_segments)
    rows = []
    for raw in raw_segments:
        s, e = float(raw["start"]), float(raw["end"])
        if e <= s or raw.get("cut"):
            continue
        speed = max(0.01, min(1000.0, float(raw.get("speed", 1.0))))
        target = float(raw.get("target_duration", (e - s) / speed))
        target = max(0.01, target)
        row = dict(raw, start=s, end=e, speed=speed, target_duration=target)
        row["source"] = str(Path(row.get("source") or main_source).resolve())
        rows.append(row)
    if not rows:
        raise RuntimeError("После удаления интервалов не осталось материала для сохранения")
    if cancel():
        raise RuntimeError("Экспорт отменён")

    # Список входов: индекс исходника у каждого монтажного сегмента независим.
    input_paths: list[str] = []
    input_infos: list[dict] = []
    input_lookup: dict[str, int] = {}
    cmd = [ffmpeg, "-y", "-hide_banner", "-nostats", "-progress", "pipe:1"]

    def add_input(path: str, image_duration: float | None = None, fps: float = 25.0) -> int:
        path = str(Path(path).resolve())
        if image_duration is None and path in input_lookup:
            return input_lookup[path]
        if image_duration is not None:
            cmd.extend(["-loop", "1", "-framerate", f"{fps:.6f}", "-t", f"{image_duration:.6f}", "-i", path])
            info = {"has_video": True, "has_audio": False, "duration": image_duration,
                    "fps": fps, "width": 1280, "height": 720}
            idx = len(input_infos)
            input_paths.append(path); input_infos.append(info)
            return idx
        idx = len(input_infos)
        if part is not None and path in seek:
            cmd.extend(["-ss", f"{seek[path][0]:.6f}", "-t", f"{seek[path][1]:.6f}"])
        cmd.extend(["-i", path])
        input_paths.append(path)
        input_infos.append(_ffprobe(path))
        input_lookup[path] = idx
        return idx

    seek: dict[str, tuple[float, float]] = {}
    if part is not None:
        other = {str(Path(r[k]).resolve()) for r in rows
                 for k in ("replacement_path", "audio_replacement_path") if r.get(k)}
        for path in {r["source"] for r in rows} - other:
            low = max(0.0, min(r["start"] for r in rows if r["source"] == path) - 1.0)
            high = max(r["end"] for r in rows if r["source"] == path) + 1.0
            seek[path] = (low, high - low)

    for row in rows:
        row["_src_idx"] = add_input(row["source"])

    for row in rows:
        source_info = input_infos[row["_src_idx"]]
        replacement_path = row.get("replacement_path")
        if replacement_path:
            rp = str(Path(replacement_path).resolve())
            kind = _normalise_kind(rp, row.get("replacement_kind"))
            row["replacement_kind"] = kind
            if kind == "image":
                row["_video_replacement_idx"] = add_input(
                    rp, image_duration=row["target_duration"], fps=source_info.get("fps", 25.0))
            elif kind == "video":
                row["_video_replacement_idx"] = add_input(rp)
            # Audio replacement is intentionally separate from video replacement.
        audio_replacement = row.get("audio_replacement_path")
        if audio_replacement:
            row["_audio_replacement_idx"] = add_input(str(Path(audio_replacement).resolve()))

    # Формат результата определяется всей последовательностью, а не только первым файлом.
    video_infos = []
    for row in rows:
        rep_idx = row.get("_video_replacement_idx")
        if rep_idx is not None and row.get("replacement_kind") in {"video", "image"}:
            candidate = input_infos[rep_idx]
            if candidate.get("has_video"):
                video_infos.append(candidate)
                continue
        candidate = input_infos[row["_src_idx"]]
        if candidate.get("has_video"):
            video_infos.append(candidate)
    output_has_video = bool(video_infos) and not any(bool(row.get("drop_video")) for row in rows)
    output_fps = float(video_infos[0].get("fps", 25.0)) if video_infos else 25.0
    output_width = int(video_infos[0].get("width", 1280)) if video_infos else 1280
    output_height = int(video_infos[0].get("height", 720)) if video_infos else 720

    if part is not None:
        output_has_video = part["has_video"]
        if output_has_video:
            output_fps, output_width, output_height = part["fps"], part["width"], part["height"]
    graph: list[str] = []
    concat_inputs: list[str] = []
    for i, row in enumerate(rows):
        if cancel():
            raise RuntimeError("Экспорт отменён")
        shift = seek.get(row["source"], (0.0, 0.0))[0]
        s, e, speed = row["start"] - shift, row["end"] - shift, row["speed"]
        target = row["target_duration"]
        src_idx = int(row["_src_idx"])
        src_info = input_infos[src_idx]
        rep_kind = row.get("replacement_kind")
        video_idx = row.get("_video_replacement_idx")
        audio_idx = row.get("_audio_replacement_idx")

        # Видеослой. Если часть монтажа только аудио, подставляется чёрный кадр.
        if output_has_video:
            use_replacement_video = (video_idx is not None and rep_kind in {"video", "image"}
                                     and input_infos[video_idx].get("has_video"))
            if use_replacement_video:
                vinfo = input_infos[video_idx]
                vbase = f"[{video_idx}:v:0]"
                if rep_kind == "image":
                    vf = (f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
                          f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2,"
                          f"fps={output_fps:.6f},trim=duration={target:.6f},setpts=PTS-STARTPTS")
                else:
                    vdur = float(vinfo.get("duration") or target)
                    vstart = max(0.0, float(row.get("replacement_start", 0.0) or 0.0))
                    vend = float(row.get("replacement_end") if row.get("replacement_end") is not None else vdur)
                    vend = min(vdur, vend)
                    vf = (f"trim=start={vstart:.6f}:end={vend:.6f},"
                          f"setpts=(PTS-STARTPTS)/{speed:.8f},fps={output_fps:.6f},"
                          f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
                          f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2,"
                          f"tpad=stop_mode=clone:stop_duration={target:.6f},"
                          f"trim=duration={target:.6f},setpts=PTS-STARTPTS")
            elif src_info.get("has_video"):
                vbase = f"[{src_idx}:v:0]"
                vf = (f"trim=start={s:.6f}:end={e:.6f},setpts=(PTS-STARTPTS)/{speed:.8f},"
                      f"fps={output_fps:.6f},scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
                      f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2,"
                      f"tpad=stop_mode=clone:stop_duration={target:.6f},"
                      f"trim=duration={target:.6f},setpts=PTS-STARTPTS")
            else:
                vf = (f"color=c=black:s={output_width}x{output_height}:r={output_fps:.6f}:d={target:.6f},"
                      f"format=yuv420p,setpts=PTS-STARTPTS")
                vbase = ""
            graph.append(f"{vbase}{vf}[v{i}]")
            concat_inputs.append(f"[v{i}]")

        # Аудиослой: отдельная замена звука имеет приоритет над исходной дорожкой.
        if audio_idx is not None and input_infos[audio_idx].get("has_audio"):
            abase = f"[{audio_idx}:a:0]"
            astart = max(0.0, float(row.get("audio_replacement_start", 0.0) or 0.0))
            ainfo = input_infos[audio_idx]
            aend = row.get("audio_replacement_end")
            if aend is None: aend = ainfo.get("duration") or target
            af = (f"atrim=start={astart:.6f}:end={float(aend):.6f},asetpts=PTS-STARTPTS,"
                  f"apad=pad_dur={target:.6f},atrim=duration={target:.6f}")
        elif row.get("audio_muted"):
            abase = ""
            af = f"anullsrc=r=48000:cl=stereo,atrim=duration={target:.6f},asetpts=PTS-STARTPTS"
        elif src_info.get("has_audio"):
            abase = f"[{src_idx}:a:0]"
            af = (f"atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS,"
                  f"{_atempo(speed)},apad=pad_dur={target:.6f},atrim=duration={target:.6f}")
        else:
            abase = ""
            af = f"anullsrc=r=48000:cl=stereo,atrim=duration={target:.6f},asetpts=PTS-STARTPTS"

        gain_db = float(row.get("audio_gain_db", 0.0) or 0.0)
        if abs(gain_db) > 0.001 and not row.get("audio_muted"):
            af += f",volume={gain_db:.4f}dB"
        af += ",aformat=sample_rates=48000:channel_layouts=stereo"
        graph.append(f"{abase}{af}[a{i}]")
        concat_inputs.append(f"[a{i}]")
        progress((i + 1) / (len(rows) + 1), f"Подготовка фрагмента {i + 1}/{len(rows)}")

    if output_has_video:
        graph.append("".join(concat_inputs) + f"concat=n={len(rows)}:v=1:a=1[vout][aout]")
        maps = ["-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "medium",
                "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"]
    else:
        graph.append("".join(concat_inputs) + f"concat=n={len(rows)}:v=0:a=1[aout]")
        maps = ["-map", "[aout]"]
        ext = output.suffix.lower()
        if ext in {".mp3", ".m4a", ".aac", ".ogg", ".mp4", ".mkv", ".mov"}:
            maps += ["-b:a", "192k"]
        elif ext == ".flac":
            maps += ["-c:a", "flac"]
        else:
            maps += ["-c:a", "pcm_s16le"]

    if part is not None:              # в частях звук без сжатия: стыки без щелчков
        if output_has_video:
            maps[maps.index("-c:a") + 1] = "pcm_s16le"
        else:
            maps = ["-map", "[aout]", "-c:a", "pcm_s16le"]
    cmd += ["-filter_complex", ";".join(graph)] + maps
    if output_has_video and output.suffix.lower() in {".mp4", ".mov"}:
        cmd += ["-movflags", "+faststart"]
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".rendering" + output.suffix)
    cmd += [str(tmp)]
    total_ms = sum(r["target_duration"] for r in rows) * 1000.0
    progress(0.05, "FFmpeg: сборка результата")

    with tempfile.TemporaryFile(mode="w+b") as error_log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=error_log,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        last_update = time.monotonic()
        out_time_us = 0
        try:
            assert proc.stdout is not None
            while proc.poll() is None:
                if cancel():
                    proc.terminate()
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired: proc.kill()
                    raise RuntimeError("Экспорт отменён пользователем")
                line = proc.stdout.readline()
                if line.startswith("out_time_ms="):
                    try: out_time_us = int(line.split("=", 1)[1])
                    except ValueError: pass
                if time.monotonic() - last_update > 0.2:
                    progress(min(0.98, 0.05 + 0.9 * out_time_us / max(1.0, total_ms * 1000.0)),
                             "FFmpeg: кодирование")
                    last_update = time.monotonic()
            proc.stdout.read()
            error_log.seek(0)
            stderr = error_log.read().decode("utf-8", errors="replace")
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg завершился с кодом {proc.returncode}: {stderr[-3000:]}")
            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError("FFmpeg не создал выходной файл")
            os.replace(tmp, output)
        finally:
            if proc.poll() is None:
                proc.kill()
            if proc.stdout is not None:
                try: proc.stdout.close()
                except Exception: pass
            if tmp.exists():
                try: tmp.unlink()
                except OSError: pass

    progress(1.0, "Готово")
    return {"output": str(output), "source_duration_ms": visual_duration * 1000.0,
            "result_duration_ms": total_ms, "segments": len(rows),
            "cut_duration_ms": max(0.0, visual_duration * 1000.0 - total_ms),
            "has_video": output_has_video}
