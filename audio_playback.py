"""Отдельный PCM-аудиодвижок VideoAnnotator.

Переносит принцип Cload/audio_engine.py: raw PCM + WSOLA + pull-independent
Qt audio sink. mpv используется только для изображения. Временная шкала и
план воспроизведения независимы от Qt, поэтому их можно тестировать отдельно.
"""
from __future__ import annotations

import bisect
import hashlib
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from settings import CACHE_DIR

SAMPLE_RATE = 48000
CHANNELS = 2
BYTES_PER_FRAME = CHANNELS * 2  # int16 stereo
BLOCK_FRAMES = 1024
WSOLA_FRAME_MS = 30
WSOLA_SEARCH_MS = 10
AUDIO_BUFFER_MS = 150
AUDIO_FEED_MS = 10


def media_position_reached_end(position: Optional[float], end: float,
                               tolerance: float = 0.0) -> bool:
    """Проверить реальную позицию медиаплеера относительно конца диапазона.

    Наличие одного элемента playlist не означает, что он дошёл до EOF:
    mpv может прислать pause=True при загрузке или буферизации.
    """
    if position is None:
        return False
    try:
        value = float(position)
        target = float(end)
        margin = max(0.0, float(tolerance))
        return bool(np.isfinite(value) and np.isfinite(target) and value >= target - margin)
    except (TypeError, ValueError, OverflowError):
        return False


class ArrayTimeline:
    """Читает непрерывный PCM-массив или memmap блоками; вне массива — тишина.

    Исходный int16 memmap не копируется целиком в RAM: нормализация и
    преобразование каналов выполняются только для запрошенного WSOLA-блока.
    """

    def __init__(self, pcm: np.ndarray):
        # np.asarray() от memmap каждый раз создаёт новый объект-обёртку, поэтому
        # "тот же это PCM или нет" определяется по исходному объекту.
        self.origin = pcm
        x = np.asarray(pcm)
        if x.ndim == 1:
            self._channels = 1
        elif x.ndim == 2:
            self._channels = int(x.shape[1])
        else:
            raise ValueError("PCM должен иметь форму (frames,) или (frames, channels)")
        if self._channels < 1:
            raise ValueError("PCM не содержит каналов")
        self.pcm = x
        self.length = len(x)
        self._int16 = x.dtype == np.dtype("int16") or x.dtype == np.dtype("<i2")
        self._scale = (1.0 / 32768.0) if self._int16 else 1.0

    def read(self, start: int, count: int) -> np.ndarray:
        count = max(0, int(count))
        out = np.zeros((count, CHANNELS), dtype=np.float32)
        lo = max(0, int(start))
        hi = min(self.length, int(start) + count)
        if hi <= lo:
            return out

        piece = np.asarray(self.pcm[lo:hi], dtype=np.float32)
        if piece.ndim == 1:
            piece = np.repeat(piece[:, None], CHANNELS, axis=1)
        elif piece.shape[1] == 1:
            piece = np.repeat(piece, CHANNELS, axis=1)
        elif piece.shape[1] > CHANNELS:
            piece = piece[:, :CHANNELS]
        if self._scale != 1.0:
            piece *= self._scale
        offset = lo - int(start)
        out[offset:offset + len(piece)] = piece
        return out


class WSOLARenderer:
    """WSOLA time-stretcher, перенесённый из Cload/audio_engine.py."""

    def __init__(self, timeline: ArrayTimeline, speed: float,
                 output_frames: Optional[int] = None):
        self.timeline = timeline
        self.speed = max(0.01, float(speed))
        self.out_length = (int(round(timeline.length / self.speed))
                           if output_frames is None else max(0, int(output_frames)))
        self.done = 0
        self._buf = np.zeros((0, CHANNELS), dtype=np.float32)
        self._hop = max(64, int(SAMPLE_RATE * WSOLA_FRAME_MS / 1000) // 2)
        self._search = max(16, int(SAMPLE_RATE * WSOLA_SEARCH_MS / 1000))
        n = 2 * self._hop
        self._win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)[:, None]
        self._k = 0
        self._prev = 0
        self._tail: Optional[np.ndarray] = None

    def _wsola_block(self) -> np.ndarray:
        hop, n = self._hop, 2 * self._hop
        nominal = int(round(self._k * hop * self.speed))
        if self._tail is None:
            pos = nominal
            frame = self.timeline.read(pos, n)
            block = frame[:hop].copy()
        else:
            template = self.timeline.read(self._prev + hop, hop).mean(axis=1)
            lo = max(0, nominal - self._search)
            area = self.timeline.read(lo, nominal + self._search - lo + hop).mean(axis=1)
            if len(area) >= hop:
                corr = np.correlate(area, template, mode="valid")
                energy = np.cumsum(np.concatenate(([0.0], np.square(area, dtype=np.float64))))
                norm = np.sqrt(np.maximum(energy[hop:] - energy[:-hop], 1.0))
                score = corr / np.maximum(norm, 1e-12)
                pos = lo + int(np.argmax(score)) if np.any(np.abs(corr) > 1e-12) else nominal
            else:
                pos = nominal
            frame = self.timeline.read(pos, n)
            block = self._tail + frame[:hop] * self._win[:hop]
        self._tail = frame[hop:] * self._win[hop:]
        self._prev = pos
        self._k += 1
        return block

    def render(self, frames: int) -> np.ndarray:
        frames = min(max(0, int(frames)), self.out_length - self.done)
        if frames <= 0:
            return np.zeros((0, CHANNELS), dtype=np.float32)
        if abs(self.speed - 1.0) < 1e-9:
            data = self.timeline.read(self.done, frames)
        else:
            parts = [self._buf]
            have = len(self._buf)
            # Не генерируем лишние WSOLA-кадры, если требуемый блок уже набран.
            while have < frames:
                block = self._wsola_block()
                parts.append(block)
                have += len(block)
            buf = np.concatenate(parts, axis=0)
            data = buf[:frames]
            self._buf = buf[frames:]
        self.done += frames
        return data


@dataclass
class AudioClipPlan:
    visual_start: float
    visual_end: float
    output_frames: int
    renderer: Optional[WSOLARenderer] = None
    gain: float = 1.0
    # Source timeline and slice metadata allow adjacent timeline fragments to
    # share one WSOLA renderer. This is important: restarting WSOLA at every
    # annotation marker creates a clearly audible timbre/phase discontinuity.
    source_timeline: Any = None
    source_key: Optional[str] = None
    source_start: int = 0
    source_end: int = 0
    speed_ratio: Optional[float] = None


@dataclass
class _CompositePart:
    timeline: Any
    start: int
    end: int
    gain: float
    source_key: Optional[str]

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


class CompositeTimeline:
    """Virtual PCM stream assembled from source slices without copying them.

    Compatible contiguous slices are merged, allowing a two-sample rounding
    tolerance at annotation boundaries. At actual cuts (different source,
    genuinely non-contiguous source ranges, mute gaps) a short 3 ms fade is
    applied. Ordinary annotation marks are not faded. The WSOLA renderer runs continuously
    across ordinary annotation boundaries instead of being reset at each one.
    """

    FADE_FRAMES = int(SAMPLE_RATE * 0.003)  # Cload PLAYBACK_FADE_MS = 3 ms

    def __init__(self, parts: list[_CompositePart], fade_start: bool = False,
                 fade_end: bool = False):
        merged: list[_CompositePart] = []
        for part in parts:
            if part.length <= 0:
                continue
            if merged:
                prev = merged[-1]
                same_pcm = (
                    part.timeline is prev.timeline
                    or (part.timeline is not None and prev.timeline is not None
                        and getattr(part.timeline, "origin", part.timeline)
                        is getattr(prev.timeline, "origin", prev.timeline))
                )
                # Метки разметки могут давать расхождение в 1–2 PCM-сэмпла
                # из-за независимого округления float-секунд в номера кадров.
                # Это всё ещё один непрерывный участок исходника, а не монтажный
                # стык. Объединяем его, чтобы WSOLA не перезапускался и fade не
                # создавал провал громкости на каждой обычной метке.
                source_gap = int(part.start) - int(prev.end)
                same_source = (
                    part.source_key is not None
                    and part.source_key == prev.source_key
                    and same_pcm
                    and abs(source_gap) <= 2
                )
                both_silence = (
                    part.source_key is None and prev.source_key is None
                    and part.timeline is None and prev.timeline is None
                )
                if (same_source or both_silence) and abs(part.gain - prev.gain) < 1e-8:
                    # Нормализуем границу к предыдущему end. Если из-за
                    # округления part.start оказался на 1–2 сэмпла правее,
                    # простое объединение через max(prev.end, part.end)
                    # пропускало эти исходные сэмплы и создавало скачок PCM.
                    # Если start левее (перекрытие), отбрасываем дубликат.
                    # В обоих случаях виртуальный поток читает исходник
                    # строго непрерывно.
                    part.start = int(prev.end)
                    prev.end = max(prev.end, int(part.end))
                    continue
            merged.append(_CompositePart(part.timeline, part.start, part.end,
                                          float(part.gain), part.source_key))

        self.parts = merged
        self.starts: list[int] = []
        total = 0
        for part in self.parts:
            self.starts.append(total)
            total += part.length
        self.length = total
        self.fade_start = bool(fade_start)
        self.fade_end = bool(fade_end)

    @staticmethod
    def _edge_gain(indices: np.ndarray, length: int, fade_in: bool,
                   fade_out: bool, fade_frames: int) -> np.ndarray:
        gain = np.ones(len(indices), dtype=np.float32)
        if fade_frames <= 0 or length <= 1:
            return gain
        fade = min(fade_frames, max(1, length // 2))
        if fade_in:
            mask = indices < fade
            if np.any(mask):
                x = np.clip(indices[mask] / float(fade), 0.0, 1.0)
                gain[mask] *= np.sin(x * (np.pi / 2.0)) ** 2
        if fade_out:
            mask = indices >= length - fade
            if np.any(mask):
                x = np.clip((length - 1 - indices[mask]) / float(fade), 0.0, 1.0)
                gain[mask] *= np.sin(x * (np.pi / 2.0)) ** 2
        return gain

    def read(self, start: int, count: int) -> np.ndarray:
        count = max(0, int(count))
        out = np.zeros((count, CHANNELS), dtype=np.float32)
        if count <= 0 or not self.parts:
            return out
        lo = max(0, int(start))
        hi = min(self.length, int(start) + count)
        if hi <= lo:
            return out

        # Most playback plans have only a few parts, but edited recordings may
        # contain thousands of cuts. Binary-search the first overlapping source
        # slice so WSOLA block reads do not scan the entire annotation history.
        i = max(0, bisect.bisect_right(self.starts, lo) - 1)
        while i < len(self.parts):
            part = self.parts[i]
            part_virtual_start = self.starts[i]
            if part_virtual_start >= hi:
                break
            part_virtual_end = part_virtual_start + part.length
            a = max(lo, part_virtual_start)
            b = min(hi, part_virtual_end)
            if b > a:
                local_a = a - part_virtual_start
                target_a = a - int(start)
                target_b = target_a + (b - a)
                if part.timeline is not None:
                    piece = part.timeline.read(part.start + local_a, b - a)
                    if part.gain != 1.0:
                        piece *= part.gain
                    out[target_a:target_b] = piece

                fade_in = (i > 0) or (i == 0 and self.fade_start)
                fade_out = (i < len(self.parts) - 1) or (i == len(self.parts) - 1 and self.fade_end)
                if fade_in or fade_out:
                    indices = np.arange(local_a, local_a + (b - a), dtype=np.int64)
                    edge = self._edge_gain(indices, part.length, fade_in, fade_out,
                                           self.FADE_FRAMES)
                    out[target_a:target_b] *= edge[:, None]
            i += 1
        return out


@dataclass
class _PlaybackRun:
    renderer: WSOLARenderer
    output_frames: int
    done: int = 0


class PlaybackPlan:
    """Continuous audio stream plus a visual-time map for every timeline clip.

    Adjacent clips with the same effective source/output ratio are rendered by
    one WSOLA instance. This preserves WSOLA overlap/search history across marks
    and ordinary fragment edges, eliminating audible resets at those points.
    """

    def __init__(self, clips: list[AudioClipPlan], sample_rate: int = SAMPLE_RATE):
        self.clips = clips
        self.sample_rate = int(sample_rate)
        self.total_frames = sum(max(0, int(c.output_frames)) for c in clips)
        self.done = 0
        self._index = 0
        self._runs = self._build_runs()
        self._run_index = 0

    @staticmethod
    def _clip_source(clip: AudioClipPlan):
        if clip.source_timeline is not None:
            tl = clip.source_timeline
            start = max(0, int(clip.source_start))
            end = int(clip.source_end) if clip.source_end > start else int(tl.length)
            end = min(int(tl.length), max(start, end))
            return tl, start, end
        if clip.renderer is not None:
            tl = clip.renderer.timeline
            return tl, 0, int(tl.length)
        ratio = max(0.01, float(clip.speed_ratio if clip.speed_ratio is not None else 1.0))
        silence_length = max(1, int(round(max(0, clip.output_frames) * ratio)))
        return None, 0, silence_length

    def _build_runs(self) -> list[_PlaybackRun]:
        if not self.clips:
            return []
        items = []
        for clip in self.clips:
            source_tl, source_start, source_end = self._clip_source(clip)
            source_length = max(1, source_end - source_start)
            ratio = (float(clip.speed_ratio) if clip.speed_ratio is not None else
                     (float(clip.renderer.speed) if clip.renderer is not None else
                      source_length / max(1, int(clip.output_frames))))
            ratio = max(0.01, ratio)
            items.append((clip, source_tl, source_start, source_end,
                          source_length, ratio))

        groups: list[list[tuple]] = []
        for item in items:
            if not groups:
                groups.append([item])
                continue
            previous_ratio = groups[-1][-1][5]
            current_ratio = item[5]
            # Rounding of short chunks can cause tiny ratio differences. Keep
            # those in one WSOLA stream; genuinely different stretch ratios
            # (e.g. a duration-extended recording) start a new run.
            tolerance = max(0.0015, abs(previous_ratio) * 0.005)
            if abs(current_ratio - previous_ratio) <= tolerance:
                groups[-1].append(item)
            else:
                groups.append([item])

        runs: list[_PlaybackRun] = []
        for group_index, group in enumerate(groups):
            out_frames = sum(max(0, int(item[0].output_frames)) for item in group)
            source_frames = sum(item[4] for item in group)
            if out_frames <= 0 or source_frames <= 0:
                continue
            # Use the unrounded time ratios recorded for each clip instead of
            # recomputing speed from independently rounded PCM frame counts.
            # At nominal 1.0x, splitting a continuous source at annotation
            # marks can make sum(round(part_duration * SR)) differ from the
            # source length by one or more samples. Deriving the ratio from
            # those integer totals would turn 1.0x into e.g. 0.999998 and
            # accidentally enable WSOLA. That creates audible processing at
            # ordinary annotation boundaries. Weight each clip's precise
            # source/output time ratio by its output duration.
            ratio = sum(
                float(item[5]) * max(0, int(item[0].output_frames))
                for item in group
            ) / float(out_frames)
            parts: list[_CompositePart] = []
            for clip, source_tl, source_start, source_end, source_length, _ in group:
                parts.append(_CompositePart(
                    source_tl, source_start, source_end, float(clip.gain), clip.source_key
                ))
            composite = CompositeTimeline(
                parts,
                fade_start=(group_index > 0),
                fade_end=(group_index < len(groups) - 1),
            )
            renderer = WSOLARenderer(composite, ratio, out_frames)
            runs.append(_PlaybackRun(renderer, out_frames))
        return runs

    def render(self, frames: int) -> np.ndarray:
        remaining = min(max(0, int(frames)), self.total_frames - self.done)
        if remaining <= 0:
            return np.zeros((0, CHANNELS), dtype=np.float32)
        outputs: list[np.ndarray] = []
        while remaining > 0 and self._run_index < len(self._runs):
            run = self._runs[self._run_index]
            available = run.output_frames - run.done
            if available <= 0:
                self._run_index += 1
                continue
            n = min(remaining, available)
            data = run.renderer.render(n)
            if len(data) < n:
                # A defensive zero pad keeps the device stream clock exact if
                # a decoder returns a short final block.
                pad = np.zeros((n - len(data), CHANNELS), dtype=np.float32)
                data = np.concatenate((data, pad), axis=0)
            outputs.append(data)
            run.done += n
            self.done += n
            remaining -= n
            if run.done >= run.output_frames:
                self._run_index += 1
        if not outputs:
            return np.zeros((0, CHANNELS), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def visual_position(self, output_frame: int) -> Optional[float]:
        if not self.clips:
            return None
        frame = max(0, min(int(output_frame), self.total_frames))
        consumed = 0
        for i, clip in enumerate(self.clips):
            end = consumed + max(0, int(clip.output_frames))
            if frame < end or i == len(self.clips) - 1:
                if clip.output_frames <= 0:
                    return clip.visual_end
                frac = min(1.0, max(0.0, (frame - consumed) / clip.output_frames))
                return clip.visual_start + (clip.visual_end - clip.visual_start) * frac
            consumed = end
        return self.clips[-1].visual_end


class PCMOutputResampler:
    """Потоковый ресемплер 48 kHz PCM в частоту звукового устройства.

    WSOLA и PlaybackPlan всегда работают в 48 kHz, как и Cload. На выходе
    преобразуем поток в частоту, которую реально принимает устройство Windows
    (например, 44.1 или 96 kHz), не меняя ни длительность, ни позицию playhead.
    Состояние интерполяции сохраняется между блоками, поэтому на стыках нет
    разрывов фазы.
    """

    def __init__(self, plan: PlaybackPlan, output_rate: int):
        self.plan = plan
        self.output_rate = max(8000, int(output_rate))
        self.ratio = SAMPLE_RATE / float(self.output_rate)
        self.total_frames = int(round(plan.total_frames * self.output_rate / SAMPLE_RATE))
        self.done = 0
        self._source = np.zeros((0, CHANNELS), dtype=np.float32)
        self._position = 0.0
        self._eof = False

    def render(self, frames: int) -> np.ndarray:
        count = min(max(0, int(frames)), self.total_frames - self.done)
        if count <= 0:
            return np.zeros((0, CHANNELS), dtype=np.float32)

        positions = self._position + np.arange(count, dtype=np.float64) * self.ratio
        last_index = int(np.floor(positions[-1])) + 1
        while len(self._source) <= last_index and not self._eof:
            need = max(1, last_index + 1 - len(self._source))
            chunk = self.plan.render(need)
            if len(chunk) == 0:
                self._eof = True
                break
            if len(self._source):
                self._source = np.concatenate((self._source, chunk), axis=0)
            else:
                self._source = chunk

        # На последней точке используем последний исходный sample, а не
        # искусственно домешиваем ноль, чтобы не было провала амплитуды в конце.
        if len(self._source) == 0:
            self._source = np.zeros((1, CHANNELS), dtype=np.float32)
        if len(self._source) <= last_index:
            pad = last_index + 1 - len(self._source)
            tail = np.repeat(self._source[-1:], pad, axis=0)
            self._source = np.concatenate((self._source, tail), axis=0)

        i0 = np.floor(positions).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(self._source) - 1)
        frac = (positions - i0).astype(np.float32)[:, None]
        out = self._source[i0] * (1.0 - frac) + self._source[i1] * frac

        self._position += count * self.ratio
        # Сохраняем один sample слева для непрерывной интерполяции следующего блока.
        drop = max(0, int(np.floor(self._position)) - 1)
        if drop:
            self._source = self._source[drop:]
            self._position -= drop
        self.done += count
        return out.astype(np.float32, copy=False)

    def plan_position(self, output_frames: int) -> int:
        """Сколько кадров 48-kHz плана соответствует уже услышанному выходу."""
        return min(self.plan.total_frames, max(0, int(round(
            int(output_frames) * SAMPLE_RATE / self.output_rate
        ))))


def _ffmpeg_executable() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg не найден: для аудиовоспроизведения нужен ffmpeg.exe") from exc


class SourceAudioCache:
    """Декодирует source один раз в memmap PCM 48 kHz int16 stereo."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS):
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self._memory: dict[str, Optional[np.memmap]] = {}

    def _cache_key(self, source: str) -> tuple[str, str]:
        path = Path(source).expanduser().resolve()
        path_key = str(path)
        if not path.exists() or not path.is_file():
            return path_key, path_key
        stat = path.stat()
        # Same path can be replaced while the application remains open. Cache
        # by file signature as well as path to avoid replaying stale PCM.
        return path_key, f"{path_key}|{stat.st_size}|{stat.st_mtime_ns}"

    def is_cached(self, source: str) -> bool:
        """Проверить наличие декодированного PCM без запуска FFmpeg."""
        try:
            path_key, key = self._cache_key(source)
        except OSError:
            return False
        return key in self._memory

    def get(self, source: str) -> Optional[np.memmap]:
        path = Path(source).expanduser().resolve()
        path_key, key = self._cache_key(source)
        if not path.exists() or not path.is_file():
            self._memory[path_key] = None
            return None
        stat = path.stat()
        # Same path can be replaced while the application remains open. Cache
        # by file signature as well as path to avoid replaying stale PCM.
        if key in self._memory:
            return self._memory[key]
        token_src = f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{self.sample_rate}|{self.channels}"
        token = hashlib.sha256(token_src.encode("utf-8", errors="replace")).hexdigest()[:24]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # int16 matches Cload's playback cache and halves disk usage compared
        # with float32; ArrayTimeline reads and normalises it block by block.
        pcm_path = CACHE_DIR / f"audio_{token}.s16"
        expected_bytes_per_frame = self.channels * 2
        if not pcm_path.exists() or pcm_path.stat().st_size == 0 or pcm_path.stat().st_size % expected_bytes_per_frame:
            tmp = pcm_path.with_suffix(".s16.tmp")
            try:
                cmd = [
                    _ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(path), "-map", "0:a:0", "-vn", "-ac", str(self.channels),
                    "-ar", str(self.sample_rate), "-c:a", "pcm_s16le", "-f", "s16le", str(tmp),
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=1800, check=False)
                if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
                    detail = proc.stderr.decode("utf-8", errors="replace")[-600:]
                    try:
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
                    # Изображение или видеоролик без звуковой дорожки — нормальная тишина.
                    if "matches no streams" in detail.lower() or "does not contain any stream" in detail.lower() or "does not contain audio" in detail.lower():
                        self._memory[key] = None
                        return None
                    raise RuntimeError(detail or f"Не удалось декодировать аудио: {path.name}")
                os.replace(tmp, pcm_path)
            except subprocess.TimeoutExpired as exc:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Истекло время декодирования аудио: {path.name}") from exc
        frames = pcm_path.stat().st_size // expected_bytes_per_frame
        if frames <= 0:
            self._memory[key] = None
            return None
        data = np.memmap(str(pcm_path), dtype="<i2", mode="r", shape=(frames, self.channels))
        self._memory[key] = data
        return data


# Qt6 audio output is optional at import time, but required for WSOLA playback.
try:
    from PySide6.QtCore import QObject, QTimer, Qt, Signal, QRunnable, QThreadPool
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
    # Qt 6.7 renamed the QAudio namespace to QtAudio. PySide keeps a legacy
    # alias, but the release notes warn that it is not reliable in every build.
    try:
        from PySide6.QtMultimedia import QtAudio as QAudio
    except ImportError:
        from PySide6.QtMultimedia import QAudio
    QT_AUDIO_AVAILABLE = True
except Exception:  # pragma: no cover - depends on target Windows environment
    QObject = object  # type: ignore
    QTimer = Qt = Signal = QRunnable = QThreadPool = QAudio = QAudioFormat = QAudioSink = QMediaDevices = None  # type: ignore
    QT_AUDIO_AVAILABLE = False


if QT_AUDIO_AVAILABLE:
    class _CacheWarmupSignals(QObject):
        completed = Signal(object)


    class _CacheWarmupTask(QRunnable):
        """Декодирование исходных аудиофайлов в фоне, без блокировки GUI."""
        def __init__(self, cache: SourceAudioCache, sources: list[str], signals: _CacheWarmupSignals):
            super().__init__()
            self.cache = cache
            self.sources = list(sources)
            self.signals = signals

        def run(self) -> None:
            errors: dict[str, str] = {}
            for source in self.sources:
                try:
                    self.cache.get(source)
                except Exception as exc:
                    errors[source] = str(exc)
            self.signals.completed.emit(errors)


    class TimelineAudioPlayer(QObject):
        finished = Signal()
        errorOccurred = Signal(str)
        cachePreparationFinished = Signal(object)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.cache = SourceAudioCache()
            self.sink = None
            self.io = None
            self.plan: Optional[PlaybackPlan] = None
            self.output: Optional[PCMOutputResampler] = None
            self._pending = b""
            self._written = 0
            self._bytes_per_frame = BYTES_PER_FRAME
            self._timer = QTimer(self)
            self._timer.setTimerType(Qt.TimerType.PreciseTimer)
            self._timer.setInterval(AUDIO_FEED_MS)
            self._timer.timeout.connect(self._feed)
            self._device = None
            self._format = self._make_format()
            self._output_rate = int(self._format.sampleRate())
            self._output_channels = int(self._format.channelCount())
            bytes_per_sample = 4 if self._format.sampleFormat() == QAudioFormat.SampleFormat.Float else 2
            self._bytes_per_frame = self._output_channels * bytes_per_sample
            # Диагностика редких щелчков на границах меток. Файл создаётся
            # только при воспроизведении и содержит разрывы между вызовами
            # _feed, а также PCM-геометрию границ клипов.
            self._diag_log_path = CACHE_DIR / "audio_playback_diagnostic.log"
            self._diag_enabled = False
            self._diag_last_feed = None
            self._diag_max_feed_gap = 0.0
            self._diag_feed_gap_events = 0
            self._warmup_pending: set[str] = set()
            self._warmup_inflight: set[str] = set()
            self._warmup_errors: dict[str, str] = {}
            self._warmup_cycle_active = False
            self._warmup_task = None
            # Не делаем QObject-сигналы дочерними: фоновая задача может
            # закончить декодирование уже во время закрытия окна приложения.
            self._warmup_signals = _CacheWarmupSignals()
            self._warmup_signals.completed.connect(self._on_cache_warmup_completed)

        @staticmethod
        def _timeline_audio_sources(timeline: Any) -> list[str]:
            sources: set[str] = set()
            for fragment in getattr(timeline, "fragments", ()):
                source = getattr(fragment, "audio_source", None) or getattr(fragment, "source", None)
                if source:
                    sources.add(str(source))
            return sorted(sources, key=str.casefold)

        def ensure_timeline_cache(self, timeline: Any) -> tuple[bool, dict[str, str]]:
            """Обеспечить фоновую подготовку PCM для текущей монтажной последовательности.

            Возвращает (готово, ошибки). Если PCM ещё не готов, задача запускается
            в QThreadPool, а вызывающий код может отложить старт воспроизведения.
            """
            sources = self._timeline_audio_sources(timeline)
            missing = [src for src in sources if not self.cache.is_cached(src)]
            if not missing:
                return True, {}
            for source in missing:
                if source not in self._warmup_inflight:
                    self._warmup_pending.add(source)
            if self._warmup_pending and self._warmup_task is None:
                self._start_cache_warmup()
            return False, {}

        def _start_cache_warmup(self) -> None:
            batch = sorted(self._warmup_pending, key=str.casefold)
            self._warmup_pending.clear()
            if not batch:
                return
            if not self._warmup_cycle_active:
                self._warmup_errors.clear()
                self._warmup_cycle_active = True
            self._warmup_inflight = set(batch)
            task = _CacheWarmupTask(self.cache, batch, self._warmup_signals)
            self._warmup_task = task
            QThreadPool.globalInstance().start(task)

        def _on_cache_warmup_completed(self, errors: object) -> None:
            result = dict(errors or {})
            self._warmup_errors.update({str(k): str(v) for k, v in result.items()})
            self._warmup_inflight.clear()
            self._warmup_task = None
            if self._warmup_pending:
                self._start_cache_warmup()
                return
            completed_errors = dict(self._warmup_errors)
            self._warmup_errors.clear()
            self._warmup_cycle_active = False
            self.cachePreparationFinished.emit(completed_errors)

        def _diag_write(self, message: str) -> None:
            if not self._diag_enabled:
                return
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with self._diag_log_path.open("a", encoding="utf-8") as stream:
                    stream.write(message.rstrip() + "\n")
            except Exception:
                pass

        def _diag_plan(self, plan: PlaybackPlan) -> None:
            self._diag_write(
                f"PLAN sample_rate={SAMPLE_RATE} output_rate={self._output_rate} "
                f"channels={self._output_channels} buffer_ms={AUDIO_BUFFER_MS} "
                f"clips={len(plan.clips)} runs={len(plan._runs)} total_frames={plan.total_frames}"
            )
            for run_index, run in enumerate(plan._runs):
                parts = getattr(run.renderer.timeline, "parts", None)
                self._diag_write(
                    f"RUN {run_index} ratio={run.renderer.speed:.12f} "
                    f"output_frames={run.output_frames} composite_parts="
                    f"{len(parts) if parts is not None else 'n/a'}"
                )
            for index in range(1, len(plan.clips)):
                prev = plan.clips[index - 1]
                cur = plan.clips[index]
                same_key = bool(prev.source_key and prev.source_key == cur.source_key)
                gap = None
                jump = None
                local_prev = None
                local_next = None
                if same_key and prev.source_timeline is not None and cur.source_timeline is not None:
                    gap = int(cur.source_start) - int(prev.source_end)
                    try:
                        if prev.source_end >= 2 and cur.source_start >= 0:
                            before = prev.source_timeline.read(prev.source_end - 2, 2)
                            after = cur.source_timeline.read(cur.source_start, 2)
                            jump = float(abs(after[0] - before[-1]).max())
                            local_prev = float(abs(before[-1] - before[-2]).max())
                            local_next = float(abs(after[1] - after[0]).max())
                    except Exception:
                        pass
                self._diag_write(
                    f"BOUNDARY {index} vis={prev.visual_end:.6f}->{cur.visual_start:.6f} "
                    f"same_source={same_key} source_gap_frames={gap} "
                    f"pcm_jump={jump} local_before={local_prev} local_after={local_next} "
                    f"gain={prev.gain:.6f}->{cur.gain:.6f} "
                    f"ratio={prev.speed_ratio}->{cur.speed_ratio}"
                )

        def _make_format(self):
            device = QMediaDevices.defaultAudioOutput()
            if device.isNull():
                raise RuntimeError("В Windows не выбрано устройство вывода звука")

            # Сначала пробуем исходный формат Cload. Если устройство Windows
            # настроено, например, на 44.1 kHz, используем его preferred format
            # и ресемплируем поток на выходе. Не возвращаемся к аудио mpv.
            candidates = []
            for rate, channels, sample_format in (
                (SAMPLE_RATE, CHANNELS, QAudioFormat.SampleFormat.Int16),
                (SAMPLE_RATE, CHANNELS, QAudioFormat.SampleFormat.Float),
                (SAMPLE_RATE, 1, QAudioFormat.SampleFormat.Int16),
                (SAMPLE_RATE, 1, QAudioFormat.SampleFormat.Float),
            ):
                fmt = QAudioFormat()
                fmt.setSampleRate(rate)
                fmt.setChannelCount(channels)
                fmt.setSampleFormat(sample_format)
                candidates.append(fmt)

            preferred = device.preferredFormat()
            pref_rate = int(preferred.sampleRate())
            pref_channels = int(preferred.channelCount())
            # Preferred format обычно поддерживается самим устройством. Если
            # его sample format экзотический, пробуем Float/Int16 на той же rate.
            if pref_rate >= 8000:
                for channels in (2, 1):
                    for sample_format in (
                        QAudioFormat.SampleFormat.Int16,
                        QAudioFormat.SampleFormat.Float,
                    ):
                        fmt = QAudioFormat()
                        fmt.setSampleRate(pref_rate)
                        fmt.setChannelCount(channels)
                        fmt.setSampleFormat(sample_format)
                        candidates.append(fmt)
                # На некоторых ПК Windows по умолчанию выбран surround-выход
                # (5.1/7.1). Тогда выводим L/R в первые два канала, остальные
                # заполняем нулями, сохраняя совместимость с устройством.
                if (1 <= pref_channels <= 8
                        and preferred.sampleFormat() in (
                            QAudioFormat.SampleFormat.Int16,
                            QAudioFormat.SampleFormat.Float,
                        )):
                    candidates.append(preferred)

            seen = set()
            for fmt in candidates:
                key = (fmt.sampleRate(), fmt.channelCount(), fmt.sampleFormat())
                if key in seen:
                    continue
                seen.add(key)
                if device.isFormatSupported(fmt):
                    self._device = device
                    return fmt

            raise RuntimeError(
                "Не удалось подобрать PCM-формат для устройства Windows. "
                f"Предпочтительный формат: {pref_rate} Hz, {pref_channels} ch. "
                "Требуется Int16 или Float PCM."
            )

        @property
        def available(self) -> bool:
            return self._device is not None

        def _make_clip(self, fragment: Any, idx: int, local_start: float,
                       local_end: float, global_speed: float,
                       visual_start: float, visual_end: float,
                       include_muted: bool,
                       source_cache: dict[str, tuple[Optional[np.memmap], Optional[ArrayTimeline]]]) -> AudioClipPlan:
            visual_fraction = max(0.0, (local_end - local_start) / max(fragment.duration, 1e-9))
            output_seconds = fragment.playback_duration * visual_fraction / max(global_speed, 0.01)
            output_frames = max(1, int(round(output_seconds * SAMPLE_RATE)))
            expected_source_frames = max(1, int(round(output_frames * max(0.01, global_speed))))
            gain = 10.0 ** (float(getattr(fragment, "audio_gain_db", 0.0)) / 20.0)

            def silent_clip() -> AudioClipPlan:
                return AudioClipPlan(
                    visual_start, visual_end, output_frames, None, gain,
                    source_timeline=None, source_key=None,
                    source_start=0, source_end=expected_source_frames,
                    speed_ratio=expected_source_frames / float(output_frames),
                )

            force_silent = bool(fragment.audio_muted and not include_muted)
            if force_silent:
                return silent_clip()

            audio_source = getattr(fragment, "audio_source", None)
            if audio_source:
                source = str(audio_source)
                source_start = float(getattr(fragment, "audio_start", None) or 0.0)
                source_end = getattr(fragment, "audio_end", None)
                if source_end is None:
                    pcm = self.cache.get(source)
                    source_end = (len(pcm) / SAMPLE_RATE) if pcm is not None else source_start
                source_end = float(source_end)
                frac0 = local_start / max(fragment.duration, 1e-9)
                frac1 = local_end / max(fragment.duration, 1e-9)
                selected_start = source_start + frac0 * (source_end - source_start)
                selected_end = source_start + frac1 * (source_end - source_start)
            else:
                source = str(fragment.source)
                selected_start = float(fragment.start) + float(local_start)
                selected_end = float(fragment.start) + float(local_end)

            cached = source_cache.get(source)
            if cached is None:
                pcm = self.cache.get(source)
                cached = (pcm, ArrayTimeline(pcm) if pcm is not None else None)
                source_cache[source] = cached
            pcm, source_timeline = cached
            if pcm is None or source_timeline is None:
                return silent_clip()
            a = max(0, min(len(pcm), int(round(selected_start * SAMPLE_RATE))))
            b = max(a, min(len(pcm), int(round(selected_end * SAMPLE_RATE))))
            if b <= a:
                return silent_clip()

            source_length = b - a
            # Calculate the intended ratio in seconds, before frame rounding.
            # Per-fragment integer rounding is not additive: splitting an
            # otherwise continuous 1.0x recording at a marker can create a
            # one-sample discrepancy and spuriously activate WSOLA.
            source_seconds = max(0.0, selected_end - selected_start)
            speed_ratio = source_seconds / max(output_seconds, 1e-12)
            return AudioClipPlan(
                visual_start, visual_end, output_frames, None, gain,
                source_timeline=source_timeline,
                source_key=str(Path(source).expanduser().resolve()).casefold(),
                source_start=a, source_end=b, speed_ratio=speed_ratio,
            )

        def build_plan(self, timeline: Any, start_vis: float, end_vis: float,
                       global_speed: float, include_muted: bool = False) -> PlaybackPlan:
            parts = timeline.visual_range_parts(start_vis, end_vis)
            clips: list[AudioClipPlan] = []
            # Quantise the cumulative output time, not each annotation clip
            # independently. round(a) + round(b) can differ from round(a+b)
            # by one or more samples, so a harmless marker could otherwise
            # change the total stream length and its apparent playback ratio.
            cumulative_seconds = 0.0
            previous_cumulative_frames = 0
            # Один memmap и один ArrayTimeline на исходник за весь план.
            # Без этого каждый маркер делал отдельный Path.stat() и создавал
            # новую обёртку над тем же массивом.
            source_cache: dict[str, tuple[Optional[np.memmap], Optional[ArrayTimeline]]] = {}
            for idx, local_start, local_end in parts:
                fragment = timeline.fragments[idx]
                if fragment.muted and not include_muted:
                    continue
                visual_start = timeline.fragment_to_vis(idx, local_start)
                visual_end = timeline.fragment_to_vis(idx, local_end)
                visual_fraction = max(
                    0.0, (local_end - local_start) / max(fragment.duration, 1e-9)
                )
                output_seconds = (
                    fragment.playback_duration * visual_fraction / max(global_speed, 0.01)
                )
                cumulative_seconds += output_seconds
                cumulative_frames = int(round(cumulative_seconds * SAMPLE_RATE))
                allocated_frames = max(0, cumulative_frames - previous_cumulative_frames)
                previous_cumulative_frames = cumulative_frames
                if allocated_frames <= 0:
                    continue
                clip = self._make_clip(
                    fragment, idx, local_start, local_end, global_speed,
                    visual_start, visual_end, include_muted, source_cache
                )
                clip.output_frames = allocated_frames
                clips.append(clip)
            return PlaybackPlan(clips)

        def start(self, timeline: Any, start_vis: float, end_vis: float,
                  global_speed: float, include_muted: bool = False) -> bool:
            self.stop()
            plan = self.build_plan(timeline, start_vis, end_vis, global_speed, include_muted)
            if plan.total_frames <= 0:
                return False
            # Подробная диагностика перебирает все границы клипов, читает PCM
            # вокруг каждой из них и пишет большой лог. Это полезно при отладке
            # щелчков, но не должно выполняться при обычном нажатии «Старт».
            # Включается явно через VIDEOANNOTATOR_AUDIO_DIAGNOSTICS=1.
            import os
            self._diag_enabled = os.environ.get("VIDEOANNOTATOR_AUDIO_DIAGNOSTICS", "").strip().lower() in ("1", "true", "yes", "on")
            self._diag_last_feed = None
            self._diag_max_feed_gap = 0.0
            self._diag_feed_gap_events = 0
            if self._diag_enabled:
                try:
                    self._diag_log_path.unlink(missing_ok=True)
                except Exception:
                    pass
                self._diag_write("=== AUDIO PLAYBACK DIAGNOSTIC START ===")
                self._diag_write(
                    f"START visual_range={float(start_vis):.6f}->{float(end_vis):.6f} "
                    f"global_speed={float(global_speed):.6f} include_muted={bool(include_muted)}"
                )
                self._diag_plan(plan)
            self.plan = plan
            self.output = PCMOutputResampler(plan, self._output_rate)
            self.sink = QAudioSink(self._device, self._format, self)
            self.sink.setBufferSize(
                self._output_rate * AUDIO_BUFFER_MS // 1000 * self._bytes_per_frame
            )
            self.sink.setVolume(1.0)
            self.io = self.sink.start()
            if self.io is None or self.sink.error() != QAudio.Error.NoError:
                message = f"Не удалось открыть звуковое устройство (ошибка {self.sink.error()})"
                self.stop()
                self.errorOccurred.emit(message)
                return False
            self._pending = b""
            self._written = 0
            self._feed()
            self._timer.start()
            return True

        def _buffered_bytes(self) -> int:
            if self.sink is None:
                return 0
            return max(0, self.sink.bufferSize() - self.sink.bytesFree())

        def _feed(self):
            if self.sink is None or self.io is None or self.output is None:
                return
            now = time.monotonic()
            if self._diag_enabled:
                if self._diag_last_feed is not None:
                    gap = now - self._diag_last_feed
                    self._diag_max_feed_gap = max(self._diag_max_feed_gap, gap)
                    # Записываем только заметные задержки, чтобы лог не рос
                    # до больших размеров и сам не мешал аудиоподаче.
                    if gap >= 0.040:
                        self._diag_feed_gap_events += 1
                        try:
                            state = str(self.sink.state())
                            error = str(self.sink.error())
                            free_now = int(self.sink.bytesFree())
                            buffered = self._buffered_bytes()
                        except Exception:
                            state, error, free_now, buffered = "?", "?", -1, -1
                        self._diag_write(
                            f"FEED_GAP ms={gap * 1000.0:.2f} state={state} error={error} "
                            f"bytes_free={free_now} buffered_bytes={buffered} "
                            f"plan_done={self.output.done}/{self.output.total_frames}"
                        )
                self._diag_last_feed = now
            free = self.sink.bytesFree()
            while free >= self._bytes_per_frame:
                if not self._pending:
                    max_frames = min(BLOCK_FRAMES, free // self._bytes_per_frame)
                    samples = self.output.render(max_frames)
                    if not len(samples):
                        break
                    if self._output_channels == 1:
                        samples = samples.mean(axis=1, keepdims=True)
                    elif self._output_channels > 2:
                        multichannel = np.zeros((len(samples), self._output_channels), dtype=np.float32)
                        multichannel[:, :2] = samples[:, :2]
                        samples = multichannel
                    if self._format.sampleFormat() == QAudioFormat.SampleFormat.Float:
                        pcm = np.clip(samples, -1.0, 1.0).astype("<f4", copy=False)
                    else:
                        pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
                    self._pending = pcm.tobytes()
                count = min(len(self._pending), free)
                count -= count % self._bytes_per_frame
                if count <= 0:
                    break
                written = self.io.write(self._pending[:count])
                if written <= 0:
                    break
                self._pending = self._pending[written:]
                self._written += written
                free -= written
            if (not self._pending and self.output.done >= self.output.total_frames
                    and self._buffered_bytes() == 0):
                self._timer.stop()
                self.finished.emit()

        def position_frames(self) -> Optional[int]:
            if self.sink is None or self.output is None:
                return None
            heard_bytes = max(0, self._written - self._buffered_bytes())
            heard_output_frames = heard_bytes // self._bytes_per_frame
            return self.output.plan_position(heard_output_frames)

        def position_visual(self) -> Optional[float]:
            if self.plan is None:
                return None
            frame = self.position_frames()
            if frame is None:
                return None
            return self.plan.visual_position(frame)

        def stop(self):
            self._timer.stop()
            if self._diag_enabled:
                self._diag_write(
                    f"STOP max_feed_gap_ms={self._diag_max_feed_gap * 1000.0:.2f} "
                    f"feed_gap_events={self._diag_feed_gap_events}"
                )
                self._diag_write("=== AUDIO PLAYBACK DIAGNOSTIC END ===")
                self._diag_enabled = False
            if self.sink is not None:
                try:
                    self.sink.reset()
                except Exception:
                    pass
                self.sink.deleteLater()
            self.sink = None
            self.io = None
            self.plan = None
            self.output = None
            self._pending = b""
            self._written = 0

else:
    class TimelineAudioPlayer:  # pragma: no cover - target environment only
        def __init__(self, parent=None):
            self.available = False
            self.plan = None
            self.output = None
        def start(self, *args, **kwargs):
            return False
        def stop(self):
            pass
        def position_visual(self):
            return None
