# video_engine.py
"""
Video Engine — библиотека и GUI-просмотрщик видео с фрагментами,
аудиоволной, метками, выделениями и программным интерфейсом.

Зависимости: PySide6, python-mpv (libmpv-2.dll), numpy, av (опционально).
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Windows: UTF-8 в консоли
# ---------------------------------------------------------------------------
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None:
        _enc = (_stream.encoding or "").lower()
        if _enc not in ("utf-8", "utf8"):
            try:
                setattr(
                    sys,
                    _stream_name,
                    io.TextIOWrapper(
                        _stream.buffer, encoding="utf-8", errors="replace"
                    ),
                )
            except Exception:
                pass

# ---------------------------------------------------------------------------
# Windows: поиск libmpv-2.dll в корне проекта до import mpv
# ---------------------------------------------------------------------------
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = _PROJECT_DIR + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    try:
        os.add_dll_directory(_PROJECT_DIR)
    except OSError:
        pass

import numpy as np

from audio_playback import TimelineAudioPlayer, media_position_reached_end
from settings import CACHE_DIR

from PySide6.QtCore import (
    QObject,
    QPoint,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QMenu,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Опциональные зависимости
# ---------------------------------------------------------------------------
try:
    import mpv  # type: ignore

    MPV_AVAILABLE = True
except Exception:
    mpv = None  # type: ignore
    MPV_AVAILABLE = False

try:
    import av  # type: ignore

    AV_AVAILABLE = True
except Exception:
    av = None  # type: ignore
    AV_AVAILABLE = False


# ---------------------------------------------------------------------------
# Модель данных
# ---------------------------------------------------------------------------
@dataclass
class Fragment:
    """
    Фрагмент. start/end — секунды в исходном файле source.
    muted=True — невоспроизводимый (вырезанный), но отображается на экране;
    его можно воспроизвести отдельно; при установке курсора показывается кадр.
    """

    source: str
    start: float
    end: float
    speed: float = 1.0
    muted: bool = False
    label: str = ""
    # Дополнительные свойства для монтажной разметки. source/start/end всегда
    # описывают исходный участок и задают визуальную координату.
    audio_muted: bool = False
    playback_source: Optional[str] = None
    playback_start: Optional[float] = None
    playback_end: Optional[float] = None
    replacement_kind: str = ""
    audio_source: Optional[str] = None
    audio_start: Optional[float] = None
    audio_end: Optional[float] = None
    audio_gain_db: float = 0.0
    play_duration_override: Optional[float] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def playback_duration(self) -> float:
        if self.play_duration_override is not None:
            return max(0.0, float(self.play_duration_override))
        return self.duration / max(0.01, float(self.speed))

    def copy(self) -> "Fragment":
        return Fragment(
            source=self.source,
            start=self.start,
            end=self.end,
            speed=self.speed,
            muted=self.muted,
            label=self.label,
            audio_muted=self.audio_muted,
            playback_source=self.playback_source,
            playback_start=self.playback_start,
            playback_end=self.playback_end,
            replacement_kind=self.replacement_kind,
            audio_source=self.audio_source,
            audio_start=self.audio_start,
            audio_end=self.audio_end,
            audio_gain_db=self.audio_gain_db,
            play_duration_override=self.play_duration_override,
        )


@dataclass
class Marker:
    """Метка. time — координата на визуальном таймлайне (включая muted)."""

    time: float
    label: str = ""
    color: str = "#ffcc00"


@dataclass
class Highlight:
    """Визуальное выделение на аудиоэкране. Координаты — визуальный таймлайн."""

    start: float
    end: float
    color: str = "#ffaa00"
    hatch: bool = True
    label: str = ""


# ---------------------------------------------------------------------------
# Таймлайн
# ---------------------------------------------------------------------------
class Timeline:
    """
    Последовательность фрагментов + метки + выделения.

    Два пространства координат:
      * visual   — с учётом muted-фрагментов (для отрисовки и кликов);
      * playback — без muted-фрагментов (для воспроизведения и total).
    Метки и выделения хранятся в visual-координатах: разбиение и mute
    не меняют visual-длину, поэтому метки автоматически сохраняются.
    """

    def __init__(self) -> None:
        self.fragments: List[Fragment] = []
        self.markers: List[Marker] = []
        self.highlights: List[Highlight] = []
        self._source_durations: dict[str, float] = {}

    # --- базовые свойства ---
    def clear(self) -> None:
        self.fragments.clear()
        self.markers.clear()
        self.highlights.clear()
        self._source_durations.clear()

    def add_fragment(self, frag: Fragment) -> None:
        self.fragments.append(frag)

    def visual_duration(self) -> float:
        return sum(f.duration for f in self.fragments)

    def total_duration(self) -> float:
        """Длительность результата: muted исключаются, speed учитывается."""
        return sum(f.playback_duration for f in self.fragments if not f.muted)

    # --- преобразования ---
    def vis_to_fragment(self, t_vis: float) -> Tuple[int, float, float]:
        """
        visual-время -> (индекс, локальное смещение в фрагменте, абсолютное
        время в исходнике).
        """
        if not self.fragments:
            return -1, 0.0, 0.0
        t_vis = max(0.0, t_vis)
        acc = 0.0
        for i, f in enumerate(self.fragments):
            d = f.duration
            if t_vis < acc + d or i == len(self.fragments) - 1:
                local = min(max(0.0, t_vis - acc), d)
                return i, local, f.start + local
            acc += d
        last = self.fragments[-1]
        return len(self.fragments) - 1, last.duration, last.end

    def playback_to_fragment(self, t_play: float) -> Tuple[int, float, float]:
        """playback-время -> (индекс, local, absolute)."""
        if not self.fragments:
            return -1, 0.0, 0.0
        t_play = max(0.0, t_play)
        acc = 0.0
        for i, f in enumerate(self.fragments):
            if f.muted:
                continue
            d = f.playback_duration
            if t_play < acc + d:
                local = max(0.0, min(f.duration, (t_play - acc) * f.duration / max(d, 1e-9)))
                return i, local, f.start + local
            acc += d
        # end
        for i in range(len(self.fragments) - 1, -1, -1):
            if not self.fragments[i].muted:
                f = self.fragments[i]
                return i, f.duration, f.end
        return -1, 0.0, 0.0

    def fragment_to_vis(self, idx: int, local: float = 0.0) -> float:
        if idx < 0 or idx >= len(self.fragments):
            return 0.0
        acc = 0.0
        for i in range(idx):
            acc += self.fragments[i].duration
        f = self.fragments[idx]
        return acc + min(max(0.0, local), f.duration)

    def fragment_to_playback(self, idx: int, local: float = 0.0) -> Optional[float]:
        if idx < 0 or idx >= len(self.fragments):
            return None
        f = self.fragments[idx]
        if f.muted:
            return None
        acc = 0.0
        for i in range(idx):
            fr = self.fragments[i]
            if not fr.muted:
                acc += fr.playback_duration
        return acc + min(max(0.0, local), f.duration) * f.playback_duration / max(f.duration, 1e-9)

    def visual_range_parts(self, start_vis: float, end_vis: float) -> List[Tuple[int, float, float]]:
        """Вернуть пересечения visual-диапазона с фрагментами как (idx, local_start, local_end).

        В отличие от vis_to_fragment, метод поддерживает диапазон, который
        пересекает несколько внутренних сегментов (например, из-за меток
        других классов или границ исходных файлов).
        """
        start = max(0.0, float(start_vis))
        end = min(self.visual_duration(), float(end_vis))
        if end <= start + 1e-9:
            return []
        parts: List[Tuple[int, float, float]] = []
        acc = 0.0
        for idx, fragment in enumerate(self.fragments):
            fragment_end = acc + fragment.duration
            lo = max(start, acc)
            hi = min(end, fragment_end)
            if hi > lo + 1e-9:
                parts.append((idx, lo - acc, hi - acc))
            acc = fragment_end
            if acc >= end - 1e-9:
                break
        return parts

    def absolute_to_fragment_coords(
        self, source: str, abs_time: float
    ) -> Optional[Tuple[int, float, float, Optional[float]]]:
        """
        Найти фрагмент по source и абсолютному времени.
        Возвращает (idx, local, vis_time, playback_time | None).
        """
        acc_vis = 0.0
        for i, f in enumerate(self.fragments):
            if f.source == source and f.start - 1e-6 <= abs_time <= f.end + 1e-6:
                local = min(max(0.0, abs_time - f.start), f.duration)
                vis_t = acc_vis + local
                play_t = self.fragment_to_playback(i, local)
                return i, local, vis_t, play_t
            acc_vis += f.duration
        return None

    def absolute_to_timeline(self, source: str, abs_time: float) -> Optional[float]:
        res = self.absolute_to_fragment_coords(source, abs_time)
        return res[2] if res else None

    # --- разбиение / вставка ---
    def split_vis_at(self, t_vis: float) -> bool:
        """Разбить фрагмент по visual-времени. Метки сохраняются."""
        idx, local, abs_time = self.vis_to_fragment(t_vis)
        if idx < 0:
            return False
        f = self.fragments[idx]
        if abs_time <= f.start + 1e-6 or abs_time >= f.end - 1e-6:
            return False
        left = f.copy()
        right = f.copy()
        left.end = abs_time
        right.start = abs_time
        if f.play_duration_override is not None:
            ratio = (abs_time - f.start) / max(f.duration, 1e-9)
            left.play_duration_override = f.play_duration_override * ratio
            right.play_duration_override = f.play_duration_override * (1.0 - ratio)
        # Внешний материал делится пропорционально тому же локальному отрезку.
        if f.playback_start is not None and f.playback_end is not None:
            media_cut = f.playback_start + (f.playback_end - f.playback_start) * (abs_time - f.start) / max(f.duration, 1e-9)
            left.playback_end = media_cut
            right.playback_start = media_cut
        if f.audio_start is not None and f.audio_end is not None:
            audio_cut = f.audio_start + (f.audio_end - f.audio_start) * (abs_time - f.start) / max(f.duration, 1e-9)
            left.audio_end = audio_cut
            right.audio_start = audio_cut
        self.fragments[idx : idx + 1] = [left, right]
        # visual-длина не изменилась; метки остаются на тех же координатах
        return True

    def split_range(self, t_from: float, t_to: float) -> None:
        if t_from > t_to:
            t_from, t_to = t_to, t_from
        self.split_vis_at(t_from)
        self.split_vis_at(t_to)

    def insert_fragment(self, frag: Fragment, t_vis: float) -> int:
        """Вставить фрагмент в visual-позицию, разбив существующий."""
        self.split_vis_at(t_vis)
        idx, local, _ = self.vis_to_fragment(t_vis)
        if idx < 0:
            self.fragments.append(frag)
            return len(self.fragments) - 1
        # если local == 0 — вставка перед idx; если в конце — после
        f = self.fragments[idx]
        if local >= f.duration - 1e-6 and len(self.fragments) > 0:
            self.fragments.insert(idx + 1, frag)
            return idx + 1
        self.fragments.insert(idx, frag)
        return idx

    # --- чтение файла ---
    def probe_duration(self, source: str) -> float:
        if source in self._source_durations:
            return self._source_durations[source]
        dur = 0.0
        if AV_AVAILABLE and av is not None:
            try:
                c = av.open(source)
                if c.duration:
                    dur = float(c.duration / av.time_base)
                c.close()
            except Exception:
                dur = 0.0
        if dur <= 0.0:
            # ffprobe — резервный вариант, в том числе когда PyAV не установлен.
            try:
                import json as _json
                import subprocess as _subprocess
                result = _subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "json", source], capture_output=True, text=True,
                    timeout=20, check=False,
                )
                if result.returncode == 0:
                    dur = float(_json.loads(result.stdout).get("format", {}).get("duration") or 0.0)
            except Exception:
                dur = 0.0
        self._source_durations[source] = max(0.0, dur)
        return self._source_durations[source]

    def read_file_as_fragment(
        self,
        path: str,
        start: Optional[float] = None,
        end: Optional[float] = None,
        speed: float = 1.0,
        muted: bool = False,
        label: str = "",
    ) -> Fragment:
        dur = self.probe_duration(path)
        s = 0.0 if start is None else float(start)
        e = dur if (end is None or dur <= 0) else float(end)
        if e <= s:
            e = s + max(0.1, dur if dur > 0 else 1.0)
        return Fragment(path, s, e, speed, muted, label)

    def add_file_as_fragment(
        self,
        path: str,
        start: Optional[float] = None,
        end: Optional[float] = None,
        speed: float = 1.0,
        muted: bool = False,
        label: str = "",
    ) -> Fragment:
        frag = self.read_file_as_fragment(
            path, start, end, speed, muted, label
        )
        self.add_fragment(frag)
        return frag

    # --- метки ---
    def add_marker(self, time: float, label: str = "", color: str = "#ffcc00") -> Marker:
        m = Marker(max(0.0, float(time)), label, color)
        self.markers.append(m)
        self.markers.sort(key=lambda x: x.time)
        return m

    def remove_marker(self, marker: Marker) -> None:
        if marker in self.markers:
            self.markers.remove(marker)

    def next_marker(self, t: float, direction: int = 1, every_other: bool = False) -> Optional[Marker]:
        step = 2 if every_other else 1
        if direction > 0:
            cand = [m for m in self.markers if m.time > t + 1e-9]
            if not cand:
                return None
            return cand[min(step - 1, len(cand) - 1)]
        cand = [m for m in self.markers if m.time < t - 1e-9]
        if not cand:
            return None
        cand.reverse()
        return cand[min(step - 1, len(cand) - 1)]

    def step_marker(self, t: float, direction: int = 1, every_other: bool = False) -> Optional[Marker]:
        return self.next_marker(t, direction, every_other)

    # --- выделения ---
    def add_highlight(
        self, start: float, end: float, color: str = "#ffaa00",
        hatch: bool = True, label: str = ""
    ) -> Highlight:
        if start > end:
            start, end = end, start
        h = Highlight(start, end, color, hatch, label)
        self.highlights.append(h)
        return h


# ---------------------------------------------------------------------------
# Волна
# ---------------------------------------------------------------------------
class WaveformData:
    def __init__(self, samples: np.ndarray, duration: float) -> None:
        self.samples = samples
        self.duration = max(0.0, duration)

    @classmethod
    def from_file(cls, path: str, max_points: int = 150_000) -> "WaveformData":
        """Огибающая из дискового кэша; при изменении файла считается заново."""
        cache_file = None
        try:
            st = os.stat(path)
            key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{max_points}"
            cache_file = CACHE_DIR / f"wave_{hashlib.sha256(key.encode('utf-8', 'replace')).hexdigest()[:20]}.npz"
            with np.load(cache_file) as data:
                return cls(data["samples"], float(data["duration"]))
        except Exception:
            pass
        wf = cls._decode_file(path, max_points)
        if cache_file is not None and wf.samples.size and float(wf.samples.max()) > 0:
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                np.savez(cache_file, samples=wf.samples, duration=wf.duration)
            except OSError:
                pass
        return wf

    @classmethod
    def _decode_file(cls, path: str, max_points: int) -> "WaveformData":
        """Построить подробную пиковую огибающую с шагом около 10 мс.

        Декодирование выполняется блоками. Такая детализация постоянно
        используется основной волной и не зависит от включения панели пауз.
        """
        peaks: List[float] = []
        duration = 0.0

        def to_mono(raw: np.ndarray) -> np.ndarray:
            data = np.asarray(raw)
            if np.issubdtype(data.dtype, np.integer):
                scale = float(max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max))
                data = data.astype(np.float32) / max(scale, 1.0)
            else:
                data = data.astype(np.float32, copy=False)
            if data.ndim == 2:
                channels = data if data.shape[0] <= 8 and data.shape[1] > data.shape[0] else data.T
                channel_rms = np.sqrt(np.mean(np.square(channels, dtype=np.float64), axis=1))
                mixed = channels.mean(axis=0)
                mixed_rms = float(np.sqrt(np.mean(np.square(mixed, dtype=np.float64))))
                data = (channels[int(np.argmax(channel_rms))]
                        if mixed_rms < float(np.max(channel_rms)) * 0.25 else mixed)
            return np.asarray(data, dtype=np.float32).reshape(-1)

        def append_binned(mono: np.ndarray, hop: int, carry: np.ndarray) -> np.ndarray:
            if mono.size:
                combined = np.concatenate((carry, mono)) if carry.size else mono
            else:
                combined = carry
            count = int(combined.size // hop)
            if count:
                used = count * hop
                bins = combined[:used].reshape(count, hop)
                peaks.extend(np.max(np.abs(bins), axis=1).astype(np.float32).tolist())
                return combined[used:].copy()
            return combined.copy()

        # PyAV: дробим каждый декодированный аудиобуфер на окна около 10 мс,
        # а не используем один пик на целый AAC/PCM-кадр.
        if AV_AVAILABLE and av is not None:
            container = None
            try:
                container = av.open(path)
                if container.streams.audio:
                    stream = container.streams.audio[0]
                    sr = int(stream.rate or 16000)
                    hop = max(1, int(round(sr * 0.01)))
                    carry = np.zeros(0, dtype=np.float32)
                    for frame in container.decode(stream):
                        raw = frame.to_ndarray()
                        if raw is None or raw.size == 0:
                            continue
                        frame_sr = int(getattr(frame, "sample_rate", 0) or sr)
                        if frame_sr != sr:
                            if carry.size:
                                peaks.append(float(np.max(np.abs(carry))))
                                carry = np.zeros(0, dtype=np.float32)
                            sr = frame_sr
                            hop = max(1, int(round(sr * 0.01)))
                        carry = append_binned(to_mono(raw), hop, carry)
                    if carry.size:
                        peaks.append(float(np.max(np.abs(carry))))
                if container.duration:
                    duration = float(container.duration / av.time_base)
            except Exception:
                peaks = []
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass

        # SoundFile: читаем блоками по несколько секунд, но считаем пик
        # внутри каждого 10-мс окна. Это даёт высокую точность без сотен
        # тысяч мелких операций чтения.
        if not peaks:
            try:
                import soundfile as sf
                with sf.SoundFile(path) as f:
                    sr = int(f.samplerate)
                    total = int(len(f))
                    duration = total / max(1, sr)
                    target_bins = min(max(1, int(max_points)),
                                      max(1, int(np.ceil(total / max(1, round(sr * 0.01))))))
                    hop = max(1, int(np.ceil(total / target_bins)))
                    chunk_frames = max(hop, min(max(sr * 10, hop * 1024), sr * 30))
                    carry = np.zeros(0, dtype=np.float32)
                    while True:
                        block = f.read(chunk_frames, dtype="float32", always_2d=True)
                        if not len(block):
                            break
                        carry = append_binned(to_mono(block), hop, carry)
                    if carry.size:
                        peaks.append(float(np.max(np.abs(carry))))
            except Exception:
                peaks = []

        # FFmpeg — резервный путь для видео и контейнеров, которые не прочитали
        # PyAV/SoundFile. 16 кГц достаточно для точной 10-мс огибающей.
        if not peaks:
            try:
                import shutil
                import subprocess
                ffmpeg = shutil.which("ffmpeg")
                if not ffmpeg:
                    try:
                        import imageio_ffmpeg  # type: ignore
                        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                    except Exception:
                        ffmpeg = None
                if ffmpeg:
                    sr = 16000
                    proc = subprocess.run(
                        [ffmpeg, "-v", "error", "-i", path, "-vn", "-ac", "2", "-ar", str(sr),
                         "-f", "f32le", "pipe:1"], capture_output=True, timeout=600, check=False)
                    if proc.returncode == 0 and proc.stdout:
                        raw = np.frombuffer(proc.stdout, dtype="<f4")
                        if raw.size % 2 == 0 and raw.size:
                            raw = to_mono(raw.reshape(-1, 2))
                        hop = max(1, int(round(sr * 0.01)))
                        n = int(np.ceil(len(raw) / hop))
                        padded = np.pad(raw, (0, n * hop - len(raw)))
                        peaks = np.max(np.abs(padded.reshape(n, hop)), axis=1).astype(np.float32).tolist()
                        if duration <= 0:
                            duration = len(raw) / sr
            except Exception:
                peaks = []

        if not peaks:
            return cls(np.zeros(100, dtype=np.float32), max(0.0, duration))
        arr = np.asarray(peaks, dtype=np.float32)
        if len(arr) > max_points:
            hop = int(np.ceil(len(arr) / max_points))
            n = int(np.ceil(len(arr) / hop))
            arr = np.pad(arr, (0, n * hop - len(arr))).reshape(n, hop).max(axis=1)
        arr /= max(float(arr.max()), 1e-9)
        return cls(arr.astype(np.float32), max(0.0, duration))


# ---------------------------------------------------------------------------
# Видео-виджет
# ---------------------------------------------------------------------------
class VideoWidget(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setMinimumSize(320, 240)
        self.setStyleSheet("background: black;")

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))



# ---------------------------------------------------------------------------
# Виджет таймлайна + волна
# ---------------------------------------------------------------------------
class TimelineWidget(QWidget):
    seekRequested = Signal(float)        # visual time
    clickWhilePlaying = Signal()
    contextMenuRequested = Signal(QPointF)

    def __init__(self, timeline: Timeline, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self.waveform: Optional[WaveformData] = None
        self.cursor_vis = 0.0
        self.view_start = 0.0
        self.view_end = 10.0
        self.min_view = 0.05
        self.is_playing = False
        self._menu_provider: Optional[Callable[[QPointF, "TimelineWidget"], Any]] = None

        self.setMinimumHeight(120)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)

    def set_menu_provider(self, provider: Optional[Callable[[QPointF, "TimelineWidget"], Any]]) -> None:
        self._menu_provider = provider

    def set_waveform(self, wf: Optional[WaveformData]) -> None:
        self.waveform = wf
        self._fit_view_if_needed()
        self.update()

    def set_cursor_vis(self, t_vis: float) -> None:
        self.cursor_vis = max(0.0, t_vis)
        self.update()

    def set_playing(self, playing: bool) -> None:
        self.is_playing = playing

    def _fit_view_if_needed(self) -> None:
        total = self.timeline.visual_duration()
        if total > 0 and (self.view_end <= 0 or self.view_end > total * 1.5):
            self.view_start = 0.0
            self.view_end = total

    def _time_to_x(self, t: float) -> float:
        span = self.view_end - self.view_start
        if span <= 1e-9 or self.width() <= 0:
            return 0.0
        return (t - self.view_start) / span * self.width()

    def _x_to_time(self, x: float) -> float:
        if self.width() <= 0:
            return self.view_start
        return self.view_start + x / self.width() * (self.view_end - self.view_start)

    def paintEvent(self, event) -> None:
        p = QPainter(getattr(self, "_canvas", None) or self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#1e1e1e"))

        total_vis = self.timeline.visual_duration()
        if total_vis <= 0:
            p.setPen(QColor("#888888"))
            p.drawText(12, 24, "Нет фрагментов")
            return

        # Подробная волна всегда включена. Для каждого экранного пикселя
        # берём максимум всех исходных 10-мс окон, попавших в его интервал.
        # Поэтому при общем масштабе не теряются короткие всплески, а при
        # приближении видна мелкая структура записи. Режим не зависит от пауз.
        if self.waveform is not None and self.waveform.samples.size > 0:
            arr = self.waveform.samples
            wf_dur = self.waveform.duration or total_vis
            if wf_dur > 0 and len(arr):
                p.setPen(QPen(QColor("#3a7bd5"), 1))
                y = h * 0.5
                for x in range(w):
                    t0 = self._x_to_time(x)
                    t1 = self._x_to_time(x + 1)
                    if t1 < 0 or t0 > wf_dur:
                        continue
                    lo = max(0, min(len(arr) - 1, int(np.floor(max(0.0, t0) / wf_dur * len(arr)))))
                    hi_time = min(wf_dur, max(0.0, t1))
                    hi = max(lo + 1, min(len(arr), int(np.ceil(hi_time / wf_dur * len(arr)))))
                    amp = float(np.max(arr[lo:hi])) * (h * 0.36)
                    p.drawLine(x, int(y - amp), x, int(y + amp))

        # фрагменты
        acc = 0.0
        for i, f in enumerate(self.timeline.fragments):
            x1 = self._time_to_x(acc)
            x2 = self._time_to_x(acc + f.duration)
            rect = QRectF(x1, 0, max(1.0, x2 - x1), h)

            if f.muted:
                p.fillRect(rect, QColor(190, 45, 45, 75))
                p.save()
                p.setClipRect(rect)
                p.setPen(QPen(QColor(230, 80, 80, 160), 1, Qt.PenStyle.DotLine))
                step = 8
                for sx in range(int(x1) - h, int(x2) + h, step):
                    p.drawLine(sx, h, sx + h, 0)
                p.restore()
            else:
                p.fillRect(rect, QColor(40, 95, 170, 30))

            p.setPen(QPen(QColor("#666666"), 1, Qt.PenStyle.DashLine))
            p.drawLine(int(x1), 0, int(x1), h)

            label = f.label or f"#{i} x{f.speed:g}"
            if f.muted:
                label += " [muted]"
            p.setPen(QColor("#dddddd"))
            p.drawText(int(x1) + 4, 16, label)
            acc += f.duration

        # выделения
        for hl in self.timeline.highlights:
            x1 = self._time_to_x(hl.start)
            x2 = self._time_to_x(hl.end)
            if x2 < 0 or x1 > w:
                continue
            rect = QRectF(x1, 0, max(1.0, x2 - x1), h)
            col = QColor(hl.color)
            col.setAlpha(75)
            p.fillRect(rect, col)
            if hl.hatch:
                p.save()
                p.setClipRect(rect)
                p.setPen(QPen(QColor(hl.color), 1))
                step = 7
                for sx in range(int(x1) - h, int(x2) + h, step):
                    p.drawLine(sx, h, sx + h, 0)
                p.restore()
            if hl.label:
                p.setPen(QColor(hl.color))
                p.drawText(int(x1) + 4, h - 10, hl.label)

        # метки
        for m in self.timeline.markers:
            x = self._time_to_x(m.time)
            if -2 <= x <= w + 2:
                p.setPen(QPen(QColor(m.color), 2))
                p.drawLine(int(x), 0, int(x), h)
                if m.label:
                    p.setPen(QColor(m.color))
                    p.drawText(int(x) + 3, 30, m.label)

        if getattr(self, "_canvas", None) is None:      # в кэш курсор не рисуется
            # курсор
            cx = self._time_to_x(self.cursor_vis)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawLine(int(cx), 0, int(cx), h)
            p.setBrush(QBrush(QColor("#ffffff")))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(
                QPolygonF([
                    QPointF(cx - 5, 0),
                    QPointF(cx + 5, 0),
                    QPointF(cx, 8),
                ])
        )

    # мышь
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            t = self._x_to_time(event.position().x())
            t = max(0.0, min(t, self.timeline.visual_duration()))
            if self.is_playing:
                self.clickWhilePlaying.emit()
            else:
                self.cursor_vis = t
                self.seekRequested.emit(t)
                self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        total = self.timeline.visual_duration()
        if total <= 0:
            return
        mouse_x = event.position().x()
        mouse_t = self._x_to_time(mouse_x)
        factor = 0.85 if delta > 0 else 1.18
        old_span = max(1e-6, self.view_end - self.view_start)
        new_span = max(self.min_view, min(old_span * factor, total * 1.5))
        ratio = max(0.0, min(1.0, (mouse_t - self.view_start) / old_span))
        new_start = mouse_t - ratio * new_span
        new_end = new_start + new_span
        if new_start < 0:
            new_start, new_end = 0.0, new_span
        if new_end > total:
            new_end = total
            new_start = max(0.0, total - new_span)
        self.view_start, self.view_end = new_start, new_end
        self.update()

    def _on_context_menu(self, pos: QPoint) -> None:
        self.contextMenuRequested.emit(QPointF(pos))


# ---------------------------------------------------------------------------
# Движок воспроизведения
# ---------------------------------------------------------------------------
class VideoEngine(QObject):
    positionChanged = Signal(float)   # visual time
    playingChanged = Signal(bool)
    preparingChanged = Signal(bool)
    errorOccurred = Signal(str)

    def __init__(self, video_widget: VideoWidget, timeline: Timeline,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self.video_widget = video_widget
        self._player: Any = None
        self._audio_player: Any = None
        self._audio_authoritative = False
        self._audio_active = False
        self._pending_play_request: Optional[tuple[str, tuple[float, ...]]] = None
        self._preparing_audio = False
        self._audio_range_end_vis: Optional[float] = None
        self._audio_include_muted = False
        self.audio_init_error: Optional[str] = None
        try:
            self._audio_player = TimelineAudioPlayer(self)
            self._audio_player.errorOccurred.connect(self.errorOccurred.emit)
            self._audio_player.finished.connect(self._on_audio_finished)
            cache_prepared_signal = getattr(self._audio_player, "cachePreparationFinished", None)
            if cache_prepared_signal is not None:
                cache_prepared_signal.connect(self._on_audio_cache_prepared)
            self._audio_authoritative = bool(self._audio_player.available)
        except Exception as audio_exc:
            self._audio_player = None
            self._audio_authoritative = False
            self.audio_init_error = f"PCM audio engine unavailable: {audio_exc}"
            self.errorOccurred.emit(self.audio_init_error)

        self._playing = False
        self._current_idx = -1
        self._current_local = 0.0
        self._cursor_vis = 0.0
        self._cursor_abs = 0.0
        self._on_muted_preview = False
        self._single_mode = False
        self._playlist_indices: List[int] = []
        self._single_end: Optional[float] = None
        # Exact visual endpoint of a one-fragment/range preview.  mpv may
        # report EOF a video frame (or a few milliseconds) before its
        # requested ``end`` timestamp; the UI must nevertheless land exactly
        # on the selected fragment boundary.
        self._single_end_vis: Optional[float] = None
        self._current_playlist_pos = 0
        self._single_last_playlist_pos: Optional[int] = None
        self._playlist_media_ranges: List[Tuple[float, float]] = []
        self._global_speed = 1.0
        # Distinguish a user's Pause/Stop from mpv pausing itself at EOF.
        # Without this flag the pause-property observer can stop the timer
        # before the cursor is snapped to the requested range endpoint.
        self._manual_pause_requested = False

        # Плавная временная шкала курсора. Позиция mpv для видео может
        # обновляться только на границах кадров; между такими обновлениями
        # курсор интерполируется по монотонным часам и реальной скорости.
        self._active_media_rate = 1.0
        self._media_clock_anchor: Optional[float] = None
        self._media_clock_wall = time.monotonic()
        self._last_polled_media_time: Optional[float] = None
        self._awaiting_segment_sample = False

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)  # около 60 обновлений курсора в секунду
        self._timer.timeout.connect(self._on_timer)

        if MPV_AVAILABLE and mpv is not None:
            try:
                mpv_options = dict(
                    wid=str(int(self.video_widget.winId())),
                    osc=False,
                    input_default_bindings=False,
                    input_vo_keyboard=False,
                    keep_open="yes",
                    gapless_audio="yes",
                    prefetch_playlist="yes",     # следующий файл открывается заранее
                    hr_seek="yes",
                    # Не менять размер встроенного окна при переходе между
                    # файлами с разным разрешением/соотношением сторон.
                    auto_window_resize=False,
                    keepaspect=True,
                    keepaspect_window=False,
                    # Когда доступен отдельный PCM/WSOLA-движок, mpv отвечает
                    # только за изображение и не декодирует звук.
                    mute=bool(self._audio_authoritative),
                    audio_pitch_correction=True,
                )
                if self._audio_authoritative:
                    self._player = mpv.MPV(**mpv_options)
                else:
                    try:
                        self._player = mpv.MPV(
                            **mpv_options,
                            af="scaletempo2=min-speed=0.05:max-speed=8.0",
                        )
                    except Exception:
                        self._player = mpv.MPV(
                            **mpv_options,
                            af="scaletempo=speed=tempo",
                        )
                # time-pos обновляется таймером Qt с интерполяцией. Не
                # подписываемся на callback mpv для каждого видеокадра:
                # он может приходить с нерегулярной частотой и из другого потока.
                self._player.observe_property("pause", self._on_pause)
                self._player.observe_property("playlist-pos", self._on_playlist_pos)
            except Exception as e:
                self._player = None
                self.errorOccurred.emit(f"mpv init failed: {e}")
        else:
            self.errorOccurred.emit("python-mpv / libmpv недоступны")

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def is_preparing(self) -> bool:
        return self._preparing_audio

    @property
    def has_pending_play(self) -> bool:
        return self._pending_play_request is not None

    def prepare_audio_cache(self) -> None:
        """Заранее декодировать исходное аудио в фоне после открытия/изменения проекта."""
        if not self._audio_authoritative or self._audio_player is None:
            return
        ready, errors = self._audio_player.ensure_timeline_cache(self.timeline)
        if errors:
            return
        if not ready and not self._preparing_audio:
            self._preparing_audio = True
            self.preparingChanged.emit(True)

    def cancel_pending_play(self) -> None:
        self._pending_play_request = None
        if self._preparing_audio:
            self._preparing_audio = False
            self.preparingChanged.emit(False)

    def _on_audio_cache_prepared(self, errors: object) -> None:
        all_errors = dict(errors or {})
        required_sources = {
            str(getattr(fragment, "audio_source", None) or getattr(fragment, "source", ""))
            for fragment in self.timeline.fragments
        }
        error_map = {source: detail for source, detail in all_errors.items()
                     if str(source) in required_sources}
        pending = self._pending_play_request
        self._pending_play_request = None
        if self._preparing_audio:
            self._preparing_audio = False
            self.preparingChanged.emit(False)
        if pending is None:
            return
        if error_map:
            first_source, detail = next(iter(error_map.items()))
            self.errorOccurred.emit(
                f"Не удалось подготовить аудио для воспроизведения ({os.path.basename(str(first_source))}): {detail}"
            )
            return
        kind, values = pending
        if kind == "vis":
            QTimer.singleShot(0, lambda value=values[0]: self.play_from_vis(value))
        elif kind == "range":
            QTimer.singleShot(0, lambda a=values[0], b=values[1]: self.play_visual_range(a, b))

    def _defer_play_until_audio_ready(self, kind: str, values: tuple[float, ...]) -> bool:
        """Отложить старт, если PCM ещё декодируется. Возвращает True, если отложен."""
        if not self._audio_authoritative or self._audio_player is None:
            return False
        ready, errors = self._audio_player.ensure_timeline_cache(self.timeline)
        if errors:
            first_source, detail = next(iter(errors.items()))
            self.errorOccurred.emit(
                f"Не удалось подготовить аудио ({os.path.basename(str(first_source))}): {detail}"
            )
            self._pending_play_request = None
            return True
        if ready:
            return False
        self._pending_play_request = (kind, tuple(float(x) for x in values))
        if not self._preparing_audio:
            self._preparing_audio = True
            self.preparingChanged.emit(True)
        return True

    # --- курсор ---
    def _update_cursor_from_vis(self, t_vis: float) -> None:
        idx, local, abs_t = self.timeline.vis_to_fragment(t_vis)
        self._cursor_vis = max(0.0, t_vis)
        self._cursor_abs = abs_t
        self._current_idx = idx
        self._current_local = local
        self.positionChanged.emit(self._cursor_vis)

    def get_cursor_vis(self) -> float:
        return self._cursor_vis

    def get_cursor_absolute(self) -> float:
        return round(self._cursor_abs, 3)

    def get_cursor_in_block(self) -> Tuple[int, float]:
        if self._current_idx < 0:
            return -1, 0.0
        return self._current_idx, round(self._current_local, 3)

    def get_playback_position(self) -> float:
        idx = self._current_idx
        if idx < 0:
            return 0.0
        pb = self.timeline.fragment_to_playback(idx, self._current_local)
        if pb is None:
            # на muted-блоке: вернуть playback-позицию начала блока
            acc = 0.0
            for i in range(idx):
                f = self.timeline.fragments[i]
                if not f.muted:
                    acc += f.playback_duration
            return acc
        return pb

    def _media_spec(self, fragment: Fragment) -> tuple[str, float, float]:
        source = fragment.playback_source or fragment.source
        start = fragment.playback_start if fragment.playback_start is not None else fragment.start
        end = fragment.playback_end if fragment.playback_end is not None else fragment.end
        if end <= start:
            start, end = fragment.start, fragment.end
            source = fragment.source
        return str(source), float(start), float(end)

    def _coalesce_video_segments(self, items: List[dict]) -> List[dict]:
        """Объединить чисто технические границы видеоплейлиста.

        При добавлении метки _rebuild_engine_timeline делит один исходный
        фрагмент на несколько Fragment. Передавать каждый такой кусок в mpv
        отдельным элементом playlist не нужно: на границе mpv переключает
        playlist-pos и может кратковременно задержать GUI-поток, который
        обслуживает QAudioSink. PCM-аудио при этом уже воспроизводится своим
        непрерывным планом.

        Объединяем только соседние непрерывные интервалы одного медиаресурса
        с одинаковой скоростью. Реальные монтажные стыки, пропуски и смены
        скорости остаются отдельными элементами. Без авторитетного PCM-плеера
        старое поведение сохраняется, поскольку mpv тогда же задаёт аудио.
        """
        if not self._audio_authoritative or len(items) < 2:
            return items

        merged: List[dict] = []
        for original in items:
            item = dict(original)
            if merged:
                previous = merged[-1]
                prev_idx = int(previous["index"])
                curr_idx = int(item["index"])
                prev_fragment = self.timeline.fragments[prev_idx]
                curr_fragment = self.timeline.fragments[curr_idx]
                prev_source = os.path.normcase(os.path.abspath(os.path.expanduser(
                    str(previous["media_source"])
                )))
                curr_source = os.path.normcase(os.path.abspath(os.path.expanduser(
                    str(item["media_source"])
                )))
                contiguous = abs(float(previous["media_end"]) - float(item["media_start"])) <= 1e-5
                same_rate = abs(float(prev_fragment.speed) - float(curr_fragment.speed)) <= 1e-9
                if prev_source == curr_source and contiguous and same_rate:
                    previous["media_end"] = float(item["media_end"])
                    if "local_end" in item:
                        previous["local_end"] = item["local_end"]
                    continue
            merged.append(item)
        return merged

    def _local_to_media(self, fragment: Fragment, local: float) -> float:
        _, media_start, media_end = self._media_spec(fragment)
        frac = min(1.0, max(0.0, local / max(fragment.duration, 1e-9)))
        return media_start + frac * (media_end - media_start)

    def _media_to_local(self, fragment: Fragment, media_time: float) -> float:
        _, media_start, media_end = self._media_spec(fragment)
        frac = min(1.0, max(0.0, (media_time - media_start) / max(media_end - media_start, 1e-9)))
        return frac * fragment.duration

    def _apply_fragment_playback_properties(self, fragment: Fragment) -> None:
        self._active_media_rate = max(
            0.01, min(1000.0, float(fragment.speed) * self._global_speed)
        )
        if self._player is None:
            return
        try:
            self._player.speed = self._active_media_rate
        except Exception:
            pass
        try:
            self._player.mute = bool(self._audio_authoritative or fragment.audio_muted)
        except Exception:
            pass
        try:
            self._player.volume = (
                0.0 if self._audio_authoritative else
                max(0.0, min(130.0, 80.0 * (10.0 ** (float(fragment.audio_gain_db) / 20.0))))
            )
        except Exception:
            pass
        if fragment.audio_source and not self._audio_authoritative:
            try:
                self._player.audio_file = str(fragment.audio_source)
            except Exception:
                # External audio track selection depends on the libmpv build.
                pass

    # --- загрузка/воспроизведение ---
    def show_frame_at_vis(self, t_vis: float) -> None:
        """Показать кадр в позиции visual time (в т.ч. muted)."""
        self.cancel_pending_play()
        if self._audio_player is not None:
            self._audio_player.stop()
        self._audio_active = False
        idx, local, abs_t = self.timeline.vis_to_fragment(t_vis)
        if self._player is None:
            self._single_mode = False
            self._single_end = None
            self._single_end_vis = None
            self._update_cursor_from_vis(t_vis)
            self._playing = False
            self._timer.stop()
            self.playingChanged.emit(False)
            return
        if idx < 0:
            return
        f = self.timeline.fragments[idx]
        media_source, media_start, media_end = self._media_spec(f)
        media_time = self._local_to_media(f, local)
        self._on_muted_preview = f.muted
        self._single_mode = True
        self._single_end = media_time
        self._single_end_vis = float(t_vis)
        self._current_playlist_pos = 0
        self._single_last_playlist_pos = 0
        self._playlist_indices = [idx]
        self._playlist_media_ranges = [(media_time, media_time)]
        self._reset_media_clock(media_time, awaiting_segment_sample=True)
        try:
            self._manual_pause_requested = True
            self._playing = False
            self._player.pause = True
            self._player.loadfile(
                media_source, "replace",
                start=str(media_time),
                pause="yes",
            )
            self._apply_fragment_playback_properties(f)
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
            self._update_cursor_from_vis(t_vis)
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def play_from_vis(self, t_vis: float) -> None:
        """Воспроизвести с visual-позиции с gapless-переходами (muted пропускаются)."""
        if self._player is None and not self._audio_authoritative:
            return
        if self._defer_play_until_audio_ready("vis", (float(t_vis),)):
            return
        if not self._audio_authoritative and self._global_speed < 0.25:
            self.errorOccurred.emit(
                "Для скорости ниже 0.25 требуется отдельный PCM/WSOLA-аудиодвижок. "
                "Запуск через mpv отменён, чтобы не получить тишину."
            )
            return
        total_play = self.timeline.total_duration()
        if total_play <= 0:
            return

        idx, local, abs_t = self.timeline.vis_to_fragment(t_vis)
        if idx < 0:
            return

        # Найти первый воспроизводимый фрагмент >= idx.
        start_found = None
        for i in range(idx, len(self.timeline.fragments)):
            f = self.timeline.fragments[i]
            if not f.muted:
                s_abs = abs_t if i == idx else f.start
                if f.end > s_abs + 1e-4:
                    start_found = (i, s_abs)
                    break

        if start_found is None:
            self.stop()
            return

        first_i, first_s = start_found
        playlist_items: List[dict] = []
        for i in range(first_i, len(self.timeline.fragments)):
            fragment = self.timeline.fragments[i]
            if fragment.muted or fragment.duration <= 1e-4:
                continue
            media_source, media_start, media_end = self._media_spec(fragment)
            if i == first_i:
                media_start = self._local_to_media(
                    fragment, max(0.0, first_s - fragment.start)
                )
            if media_end <= media_start + 1e-6:
                continue
            playlist_items.append({
                "index": i,
                "media_source": media_source,
                "media_start": float(media_start),
                "media_end": float(media_end),
            })
        playlist_items = self._coalesce_video_segments(playlist_items)
        if not playlist_items:
            self.stop()
            return

        self._playlist_indices = [int(item["index"]) for item in playlist_items]
        self._playlist_media_ranges = [
            (float(item["media_start"]), float(item["media_end"]))
            for item in playlist_items
        ]
        self._current_playlist_pos = 0
        self._single_mode = False
        self._single_end = None
        self._single_end_vis = None
        self._current_playlist_pos = 0
        self._single_last_playlist_pos = None
        self._on_muted_preview = False

        try:
            self._manual_pause_requested = True
            self._playing = False
            first_item = playlist_items[0]
            first_f = self.timeline.fragments[int(first_item["index"])]
            src0 = str(first_item["media_source"])
            media_first_s = float(first_item["media_start"])
            media_e0 = float(first_item["media_end"])
            self._reset_media_clock(media_first_s, awaiting_segment_sample=True)

            # Сначала загружаем видеоплейлист в paused-состоянии. Первичный
            # decode PCM может занять время; видео нельзя запускать раньше
            # аудио, иначе на первом старте появится рассинхронизация.
            if self._player is not None:
                self._player.pause = True
                self._player.loadfile(
                    src0, "replace", start=str(media_first_s), end=str(media_e0)
                )
                self._apply_fragment_playback_properties(first_f)
                for item in playlist_items[1:]:
                    self._player.loadfile(
                        str(item["media_source"]), "append",
                        start=str(item["media_start"]), end=str(item["media_end"]),
                    )

            self._audio_range_end_vis = self.timeline.visual_duration()
            self._audio_include_muted = False
            self._audio_active = self._start_audio_plan(
                float(t_vis), self._audio_range_end_vis, include_muted=False
            )
            if self._audio_authoritative and not self._audio_active:
                # Не переключаемся незаметно на аудиофильтр mpv: на малых
                # скоростях он может давать тишину. Если PCM не стартовал,
                # останавливаем сценарий и показываем причину пользователю.
                if self._player is not None:
                    self._player.pause = True
                self._playing = False
                self._timer.stop()
                return
            if self._player is None and not self._audio_active:
                self.errorOccurred.emit("Не удалось запустить PCM-аудиодвижок")
                return
            if self._player is not None:
                self._player.mute = bool(self._audio_active or first_f.audio_muted)

            self._manual_pause_requested = False
            self._playing = True
            self.playingChanged.emit(True)
            self._timer.start()
            self._current_idx = first_i
            self._current_local = max(0.0, first_s - first_f.start)
            self._cursor_vis = self.timeline.fragment_to_vis(first_i, self._current_local)
            self._cursor_abs = first_s
            self.positionChanged.emit(self._cursor_vis)
            if self._player is not None:
                self._player.pause = False
        except Exception as e:
            if self._audio_player is not None:
                self._audio_player.stop()
            self._audio_active = False
            self._playing = False
            self._timer.stop()
            self.errorOccurred.emit(str(e))

    def play_visual_range(self, start_vis: float, end_vis: float) -> bool:
        """Воспроизвести visual-диапазон целиком, включая muted-сегменты.

        Диапазон может пересекать несколько внутренних Fragment, возникающих
        из-за разметки других классов или склейки исходных файлов. Для каждого
        участка в playlist передаются точные media start/end.
        """
        if self._player is None and not self._audio_authoritative:
            return False
        if self._defer_play_until_audio_ready("range", (float(start_vis), float(end_vis))):
            return True
        if not self._audio_authoritative and self._global_speed < 0.25:
            self.errorOccurred.emit(
                "Для скорости ниже 0.25 требуется отдельный PCM/WSOLA-аудиодвижок. "
                "Предпрослушивание через mpv отменено, чтобы не получить тишину."
            )
            return False
        parts = self.timeline.visual_range_parts(start_vis, end_vis)
        if not parts:
            return False

        items: List[dict] = []
        for idx, local_start, local_end in parts:
            fragment = self.timeline.fragments[idx]
            media_source, _, _ = self._media_spec(fragment)
            media_start = self._local_to_media(fragment, local_start)
            media_end = self._local_to_media(fragment, local_end)
            if media_end <= media_start + 1e-6:
                continue
            items.append({
                "index": idx,
                "local_start": local_start,
                "local_end": local_end,
                "media_source": media_source,
                "media_start": media_start,
                "media_end": media_end,
            })
        if not items:
            return False

        items = self._coalesce_video_segments(items)
        first = items[0]
        last = items[-1]
        self._playlist_indices = [int(item["index"]) for item in items]
        self._playlist_media_ranges = [
            (float(item["media_start"]), float(item["media_end"]))
            for item in items
        ]
        self._current_playlist_pos = 0
        self._single_mode = True
        self._single_last_playlist_pos = len(items) - 1
        self._single_end = float(last["media_end"])
        self._single_end_vis = float(end_vis)
        self._on_muted_preview = False

        first_fragment = self.timeline.fragments[int(first["index"])]
        self._reset_media_clock(float(first["media_start"]), awaiting_segment_sample=True)
        try:
            # Сначала останавливаем предыдущий playlist, затем задаём весь
            # новый диапазон. Не вызываем show_frame_at_vis: он загружает
            # отдельный кадр и может перебить первый старт воспроизведения.
            self._manual_pause_requested = True
            self._playing = False
            if self._player is not None:
                self._player.pause = True
                self._player.loadfile(
                    str(first["media_source"]), "replace",
                    start=str(first["media_start"]),
                    end=str(first["media_end"]),
                )
                self._apply_fragment_playback_properties(first_fragment)
                for item in items[1:]:
                    fragment = self.timeline.fragments[int(item["index"])]
                    self._player.loadfile(
                        str(item["media_source"]), "append",
                        start=str(item["media_start"]),
                        end=str(item["media_end"]),
                    )

            first_vis = self.timeline.fragment_to_vis(
                int(first["index"]), float(first["local_start"])
            )
            self._current_idx = int(first["index"])
            self._current_local = float(first["local_start"])
            self._cursor_vis = first_vis
            self._cursor_abs = first_fragment.start + self._current_local
            self.positionChanged.emit(first_vis)

            # PCM audio starts first and establishes the authoritative clock;
            # only after the audio buffer has been primed do we unpause video.
            self._audio_range_end_vis = float(end_vis)
            self._audio_include_muted = True
            self._audio_active = self._start_audio_plan(
                float(start_vis), float(end_vis), include_muted=True
            )
            if self._audio_authoritative and not self._audio_active:
                if self._player is not None:
                    self._player.pause = True
                self._playing = False
                self._timer.stop()
                return False
            if self._player is None and not self._audio_active:
                return False
            if self._player is not None:
                self._player.mute = bool(self._audio_active)
                if not self._audio_active:
                    # Fallback на mpv используется только при отсутствии
                    # Qt PCM backend; низкие скорости отсекаются отдельно.
                    self._player.mute = False

            self._manual_pause_requested = False
            self._playing = True
            self.playingChanged.emit(True)
            self._timer.start()
            if self._player is not None:
                self._player.pause = False
            return True
        except Exception as exc:
            if self._audio_player is not None:
                self._audio_player.stop()
            self._audio_active = False
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
            self.errorOccurred.emit(str(exc))
            return False

    def play_fragment(self, idx: int, start_abs: Optional[float] = None,
                      end_abs: Optional[float] = None) -> None:
        """Воспроизвести один фрагмент (включая muted) от начала до конца."""
        if idx < 0 or idx >= len(self.timeline.fragments):
            return
        fragment = self.timeline.fragments[idx]
        start = fragment.start if start_abs is None else max(fragment.start, float(start_abs))
        end = fragment.end if end_abs is None else min(fragment.end, float(end_abs))
        if end <= start:
            return
        start_local = start - fragment.start
        end_local = end - fragment.start
        visual_start = self.timeline.fragment_to_vis(idx, start_local)
        visual_end = self.timeline.fragment_to_vis(idx, end_local)
        self.play_visual_range(visual_start, visual_end)

    def pause(self) -> None:
        try:
            self.cancel_pending_play()
            audio_position = self._audio_player.position_visual() if self._audio_active and self._audio_player is not None else None
            if audio_position is not None:
                self._update_cursor_from_vis(audio_position)
            self._manual_pause_requested = True
            if self._audio_player is not None:
                self._audio_player.stop()
            self._audio_active = False
            if self._player is not None:
                self._player.pause = True
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
            self._reset_media_clock(self._estimate_media_clock(), keep_last_sample=True)
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def toggle_pause(self) -> None:
        if self._player is None and not self._audio_authoritative:
            return
        if self._playing:
            self.pause()
        else:
            self.play_from_vis(self._cursor_vis)

    def stop(self) -> None:
        try:
            self.cancel_pending_play()
            self._manual_pause_requested = True
            if self._audio_player is not None:
                self._audio_player.stop()
            self._audio_active = False
            if self._player is not None:
                self._player.pause = True
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def set_speed(self, speed: float) -> None:
        # Позиция берётся по реально услышанным PCM-кадрам, затем оба потока
        # синхронно приостанавливаются и возобновляются на новой скорости.
        current_vis = (
            self._audio_player.position_visual()
            if self._audio_active and self._audio_player is not None
            else self._cursor_vis
        )
        was_playing = self._playing
        if was_playing and self._audio_active and self._player is not None:
            try:
                self._player.pause = True
            except Exception:
                pass
        self._global_speed = max(0.1, min(3.0, float(speed)))
        if 0 <= self._current_idx < len(self.timeline.fragments):
            self._apply_fragment_playback_properties(self.timeline.fragments[self._current_idx])

        if was_playing and self._audio_authoritative and current_vis is not None:
            end_vis = self._audio_range_end_vis
            if end_vis is None:
                end_vis = self.timeline.visual_duration()
            self._audio_active = self._start_audio_plan(
                float(current_vis), float(end_vis), include_muted=self._audio_include_muted
            )
            if self._audio_authoritative and not self._audio_active:
                self._playing = False
                self._manual_pause_requested = True
                self._timer.stop()
                if self._player is not None:
                    self._player.pause = True
                self.playingChanged.emit(False)
                return
            if self._player is not None:
                if self._audio_active:
                    self._player.mute = True
                else:
                    current_fragment = (
                        self.timeline.fragments[self._current_idx]
                        if 0 <= self._current_idx < len(self.timeline.fragments)
                        else None
                    )
                    self._player.mute = bool(current_fragment.audio_muted) if current_fragment else False
            self._update_cursor_from_vis(float(current_vis))
            if self._player is not None:
                self._manual_pause_requested = False
                self._player.pause = False

    def goto_start(self) -> None:
        self.show_frame_at_vis(0.0)

    def goto_end(self) -> None:
        self.show_frame_at_vis(self.timeline.visual_duration())

    # --- внутренние обработчики mpv ---
    def _resume_video_after_early_pause(self) -> None:
        """Не даёт mpv заморозить видео до завершения PCM-плана.

        Если mpv прислал pause=True при загрузке/буферизации или на границе
        промежуточного playlist item, видео надо продолжить. На EOF последнего
        элемента оставляем последний кадр на экране, пока PCM не доиграет точно
        рассчитанный диапазон.
        """
        if self._player is None or not self._playing or self._manual_pause_requested:
            return
        pos = self._current_playlist_pos
        if self._single_mode:
            is_last_item = (
                self._single_last_playlist_pos is None
                or pos >= self._single_last_playlist_pos
            )
            end_time = self._single_end
        else:
            is_last_item = pos >= max(0, len(self._playlist_indices) - 1)
            end_time = (
                self._playlist_media_ranges[pos][1]
                if 0 <= pos < len(self._playlist_media_ranges) else None
            )
        if not is_last_item or end_time is None:
            self._player.pause = False
            return

        tolerance = 0.06
        try:
            fps = float(
                getattr(self._player, "estimated_vf_fps", None)
                or getattr(self._player, "container_fps", None)
                or 0.0
            )
            if fps > 0.0:
                tolerance = max(0.035, min(0.20, 1.25 / fps))
        except Exception:
            pass
        try:
            sample = self._player.time_pos
        except Exception:
            sample = None
        if sample is None:
            sample = self._estimate_media_clock()
        if not media_position_reached_end(sample, float(end_time), tolerance):
            self._player.pause = False

    def _on_pause(self, name: str, value: Any) -> None:
        if value is None:
            return
        if self._audio_authoritative and not self._manual_pause_requested:
            # Отдельный PCM-плеер является часами и владельцем завершения.
            # Раннюю pause mpv отменяем; EOF последнего кадра оставляет кадр
            # на экране, пока PCM не пройдёт весь заданный диапазон.
            if bool(value):
                try:
                    self._resume_video_after_early_pause()
                except Exception:
                    pass
            return
        paused = bool(value)
        if paused and self._audio_active and not self._manual_pause_requested:
            # Время окончания и остановкой управляет PCM-движок; mpv может
            # завершить видеодорожку чуть раньше из-за последнего кадра.
            return
        if not paused:
            self._manual_pause_requested = False
            if not self._playing:
                self._playing = True
                self.playingChanged.emit(True)
            return

        # mpv also sets pause=True when the final playlist item reaches EOF.
        # That must complete a range preview, not leave the cursor at the last
        # decoded video frame. Explicit user Pause/Stop is excluded.
        if self._playing and not self._manual_pause_requested and self._single_mode:
            try:
                pos = self._player.playlist_pos
                if pos is not None:
                    self._select_playlist_position(int(pos))
            except Exception:
                pass
            last_pos = self._single_last_playlist_pos
            is_last_item = (
                last_pos is None or self._current_playlist_pos >= last_pos
            )
            # ВАЖНО: для диапазона из одного внутреннего сегмента playlist
            # тоже может прислать pause=True при загрузке/буферизации. Старый
            # код считал len(playlist) <= 1 признаком EOF и завершал preview
            # сразу, не доходя до конца. Теперь завершение подтверждается
            # фактической позицией последнего сегмента.
            reached_end = False
            if is_last_item and self._single_end is not None:
                tolerance = 0.06
                try:
                    fps = float(
                        getattr(self._player, "estimated_vf_fps", None)
                        or getattr(self._player, "container_fps", None)
                        or 0.0
                    )
                    if fps > 0.0:
                        tolerance = max(0.035, min(0.20, 1.25 / fps))
                except Exception:
                    pass
                sample = None
                try:
                    sample = self._player.time_pos
                except Exception:
                    pass
                if sample is None:
                    sample = self._estimate_media_clock()
                reached_end = media_position_reached_end(
                    sample, float(self._single_end), tolerance
                )
            if reached_end:
                self._finish_single_playback()
                return
            # pause=True само по себе не означает, что фрагмент завершён:
            # mpv может прислать его при загрузке, буферизации или на EOF
            # последнего видеокадра раньше расчётной временной границы.
            # Возобновляем плеер, а точное завершение контролирует таймер
            # по интерполированной media-позиции (либо PCM-аудиоплан).
            try:
                self._manual_pause_requested = False
                self._player.pause = False
                self._playing = True
                self.playingChanged.emit(True)
                self._timer.start()
                return
            except Exception:
                pass

        was_playing = self._playing
        self._playing = False
        self._timer.stop()
        if was_playing:
            self.playingChanged.emit(False)

    def _finish_single_playback(self) -> None:
        """Stop a range preview and place the cursor on its exact visual end."""
        end_vis = self._single_end_vis
        self._manual_pause_requested = True
        try:
            # Set the guard before touching mpv: the resulting pause-property
            # notification is an internal completion, not a second EOF.
            if self._player is not None:
                self._player.pause = True
        except Exception:
            pass
        self._playing = False
        self._timer.stop()
        if self._audio_player is not None:
            self._audio_player.stop()
        self._audio_active = False
        if end_vis is not None:
            self._update_cursor_from_vis(end_vis)
        elif self._single_end is not None:
            self._sync_cursor_from_media_time(self._single_end)
        self._single_mode = False
        self._single_end = None
        self._single_end_vis = None
        self.playingChanged.emit(False)

    def _start_audio_plan(self, start_vis: float, end_vis: float,
                          include_muted: bool = False) -> bool:
        if not self._audio_authoritative or self._audio_player is None:
            return False
        try:
            started = self._audio_player.start(
                self.timeline, float(start_vis), float(end_vis),
                self._global_speed, bool(include_muted),
            )
            if not started:
                self.errorOccurred.emit(
                    "PCM/WSOLA-аудиодвижок не смог запустить поток. "
                    "Воспроизведение не будет автоматически переключено на mpv."
                )
            return bool(started)
        except Exception as exc:
            self._audio_active = False
            try:
                self._audio_player.stop()
            except Exception:
                pass
            self.errorOccurred.emit(f"Ошибка PCM-аудиодвижка: {exc}")
            return False

    def _on_audio_finished(self) -> None:
        if not self._audio_active or not self._playing:
            return
        end_vis = self._audio_range_end_vis
        if self._single_mode:
            self._finish_single_playback()
            return
        self._manual_pause_requested = True
        if self._player is not None:
            try:
                self._player.pause = True
            except Exception:
                pass
        self._audio_active = False
        self._playing = False
        self._timer.stop()
        if self._audio_player is not None:
            self._audio_player.stop()
        if end_vis is not None:
            self._update_cursor_from_vis(end_vis)
        self.playingChanged.emit(False)

    def _reset_media_clock(
        self,
        media_time: Optional[float],
        *,
        keep_last_sample: bool = False,
        awaiting_segment_sample: bool = False,
    ) -> None:
        """Сбросить опорную точку интерполяции времени в текущем источнике."""
        self._media_clock_anchor = (
            float(media_time) if media_time is not None else None
        )
        self._media_clock_wall = time.monotonic()
        self._awaiting_segment_sample = bool(awaiting_segment_sample)
        if not keep_last_sample:
            self._last_polled_media_time = None

    def _estimate_media_clock(self) -> Optional[float]:
        """Оценить текущую позицию источника между обновлениями mpv."""
        if self._media_clock_anchor is None:
            return None
        elapsed = max(0.0, time.monotonic() - self._media_clock_wall)
        estimate = self._media_clock_anchor + elapsed * self._active_media_rate
        if 0 <= self._current_playlist_pos < len(self._playlist_media_ranges):
            media_start, media_end = self._playlist_media_ranges[self._current_playlist_pos]
            estimate = max(media_start, min(media_end, estimate))
        return estimate

    def _select_playlist_position(self, pos: int) -> None:
        if not (0 <= pos < len(self._playlist_indices)):
            return
        if pos == self._current_playlist_pos:
            return
        self._current_playlist_pos = pos
        frag_idx = self._playlist_indices[pos]
        self._current_idx = frag_idx
        fragment = self.timeline.fragments[frag_idx]
        self._apply_fragment_playback_properties(fragment)
        range_start = None
        if pos < len(self._playlist_media_ranges):
            range_start = self._playlist_media_ranges[pos][0]
        self._reset_media_clock(range_start, awaiting_segment_sample=True)

    def _on_playlist_pos(self, name: str, value: Any) -> None:
        if value is None or self._player is None:
            return
        try:
            self._select_playlist_position(int(value))
        except Exception:
            return

    def _on_time_pos(self, name: str, value: Any) -> None:
        """Совместимый callback: обновляет опорную точку, не двигая UI из потока mpv."""
        if value is None:
            return
        try:
            sample = float(value)
            if self._last_polled_media_time is None or abs(sample - self._last_polled_media_time) > 0.0005:
                self._media_clock_anchor = sample
                self._media_clock_wall = time.monotonic()
                self._last_polled_media_time = sample
        except Exception:
            pass

    def _sync_cursor_from_media_time(self, media_time: float) -> None:
        idx = self._current_idx
        if idx < 0 or idx >= len(self.timeline.fragments):
            return
        fragment = self.timeline.fragments[idx]
        local = self._media_to_local(fragment, media_time)
        vis_t = self.timeline.fragment_to_vis(idx, local)
        changed = abs(vis_t - self._cursor_vis) > 0.0002
        self._current_local = local
        self._cursor_vis = vis_t
        self._cursor_abs = fragment.start + local
        if changed:
            self.positionChanged.emit(vis_t)

    def _on_timer(self) -> None:
        if not self._playing:
            return
        if self._player is None and not self._audio_active:
            return

        now = time.monotonic()
        # Poll playlist-pos для перехода видео между элементами.
        if self._player is not None:
            try:
                playlist_pos = self._player.playlist_pos
                if playlist_pos is not None:
                    self._select_playlist_position(int(playlist_pos))
            except Exception:
                pass

        # time-pos может меняться ступенчато по видеокадрам. Обновляем якорь
        # только при появлении новой позиции, а между кадрами интерполируем.
        try:
            raw_value = self._player.time_pos if self._player is not None and not self._audio_active else None
            if raw_value is not None:
                sample = float(raw_value)
                media_range = None
                if 0 <= self._current_playlist_pos < len(self._playlist_media_ranges):
                    media_range = self._playlist_media_ranges[self._current_playlist_pos]
                if media_range is None or (media_range[0] - 0.25 <= sample <= media_range[1] + 0.25):
                    if self._awaiting_segment_sample:
                        # После смены элемента playlist-pos может уже прийти,
                        # а time-pos ещё короткое время относиться к старому файлу.
                        # Принимаем только позицию около начала нового сегмента.
                        expected_start = media_range[0] if media_range is not None else sample
                        if abs(sample - expected_start) <= 0.25:
                            self._media_clock_anchor = sample
                            self._media_clock_wall = now
                            self._last_polled_media_time = sample
                            self._awaiting_segment_sample = False
                    else:
                        previous = self._last_polled_media_time
                        if previous is None:
                            self._media_clock_anchor = sample
                            self._media_clock_wall = now
                        elif sample < previous - 0.02:
                            # Резкий обратный скачок возможен при seek/смене файла.
                            self._media_clock_anchor = sample
                            self._media_clock_wall = now
                        elif abs(sample - previous) > 0.0005:
                            self._media_clock_anchor = sample
                            self._media_clock_wall = now
                        self._last_polled_media_time = sample
        except Exception:
            pass

        if self._audio_active and self._audio_player is not None:
            audio_vis = self._audio_player.position_visual()
            if audio_vis is not None:
                self._update_cursor_from_vis(audio_vis)
        else:
            estimated = self._estimate_media_clock()
            if estimated is not None:
                self._sync_cursor_from_media_time(estimated)

        if self._audio_active:
            return

        if self._single_mode and self._single_end is not None:
            is_last_item = (
                self._single_last_playlist_pos is None
                or self._current_playlist_pos >= self._single_last_playlist_pos
            )
            if is_last_item and estimated is not None:
                # Завершаем у самой границы, не срезая заметную часть клипа
                # фиксированным запасом 40 мс исходного времени (на 0.1x он
                # превращался бы в 400 мс реального времени).
                if estimated >= self._single_end - 0.003:
                    self._finish_single_playback()
                    return

    # --- управление метками ---
    def step_marker(self, direction: int = 1, every_other: bool = False) -> Optional[Marker]:
        m = self.timeline.step_marker(self._cursor_vis, direction, every_other)
        if m is not None:
            self.show_frame_at_vis(m.time)
        return m


# ---------------------------------------------------------------------------
# Главное окно
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Video Engine")
        self.resize(1200, 820)

        self.timeline = Timeline()
        self._menu_provider: Optional[Callable[[QPointF, "MainWindow"], Any]] = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.video_widget = VideoWidget()
        self.timeline_widget = TimelineWidget(self.timeline)
        self.splitter.addWidget(self.video_widget)
        self.splitter.addWidget(self.timeline_widget)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([540, 190])
        layout.addWidget(self.splitter)

        self.status = QLabel("0.000 / 0.000")
        layout.addWidget(self.status)

        self.engine = VideoEngine(self.video_widget, self.timeline, self)
        self.engine.positionChanged.connect(self._on_position)
        self.engine.playingChanged.connect(self._on_playing_changed)
        self.engine.errorOccurred.connect(self._on_engine_error)

        self.timeline_widget.seekRequested.connect(self._on_seek_requested)
        self.timeline_widget.clickWhilePlaying.connect(self._on_click_while_playing)
        self.timeline_widget.contextMenuRequested.connect(self._on_context_menu)

        self._refresh_status()

    # --- внешнее меню ---
    def set_context_menu_provider(
        self, provider: Optional[Callable[[QPointF, "MainWindow"], Any]]
    ) -> None:
        self._menu_provider = provider

    def _on_context_menu(self, pos: QPointF) -> None:
        menu: Optional[QMenu] = None
        if self._menu_provider is not None:
            try:
                res = self._menu_provider(pos, self)
                if isinstance(res, QMenu):
                    menu = res
                elif isinstance(res, dict):
                    menu = QMenu(self)
                    for label, cb in res.items():
                        act = menu.addAction(str(label))
                        if callable(cb):
                            act.triggered.connect(cb)
                elif isinstance(res, list):
                    menu = QMenu(self)
                    for item in res:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            act = menu.addAction(str(item[0]))
                            if callable(item[1]):
                                act.triggered.connect(item[1])
            except Exception as e:
                print(f"[menu provider] {e}")

        if menu is None:
            menu = self._build_default_menu()

        menu.exec(self.timeline_widget.mapToGlobal(pos.toPoint()))

    def _build_default_menu(self) -> QMenu:
        menu = QMenu(self)
        t_vis = self.timeline_widget.cursor_vis

        act_split = menu.addAction("Разбить фрагмент здесь")
        act_split.triggered.connect(lambda: self.api_split_at(t_vis))

        act_marker = menu.addAction("Добавить метку")
        act_marker.triggered.connect(lambda: self.api_add_marker(t_vis, "M"))

        act_del = menu.addAction("Удалить ближайшую метку")
        act_del.triggered.connect(lambda: self.api_remove_nearest_marker(t_vis))

        menu.addSeparator()

        act_mute = menu.addAction("Пометить как невоспроизводимый")
        act_mute.triggered.connect(lambda: self.api_toggle_muted_at(t_vis))

        act_play_one = menu.addAction("Воспроизвести этот фрагмент")
        act_play_one.triggered.connect(lambda: self.api_play_fragment_at(t_vis))

        act_hl = menu.addAction("Выделить 1 сек цветом")
        act_hl.triggered.connect(
            lambda: self.api_highlight(t_vis, t_vis + 1.0, "#ffaa00", True, "HL")
        )

        menu.addSeparator()

        act_start = menu.addAction("В начало")
        act_start.triggered.connect(self.api_goto_start)

        act_end = menu.addAction("В конец")
        act_end.triggered.connect(self.api_goto_end)

        act_next = menu.addAction("Следующая метка")
        act_next.triggered.connect(lambda: self.api_step_marker(+1, False))

        act_prev = menu.addAction("Предыдущая метка")
        act_prev.triggered.connect(lambda: self.api_step_marker(-1, False))

        return menu

    # --- слоты ---
    def _on_position(self, t_vis: float) -> None:
        self.timeline_widget.set_cursor_vis(t_vis)
        self._refresh_status()

    def _on_playing_changed(self, playing: bool) -> None:
        self.timeline_widget.set_playing(playing)

    def _on_engine_error(self, msg: str) -> None:
        print(f"[VideoEngine] {msg}")

    def _on_seek_requested(self, t_vis: float) -> None:
        self.engine.show_frame_at_vis(t_vis)
        self.timeline_widget.set_cursor_vis(t_vis)
        self._refresh_status()

    def _on_click_while_playing(self) -> None:
        self.engine.pause()

    def _refresh_status(self) -> None:
        if self.engine is None:
            return
        # В статусе: время курсора / длина без вырезанных
        if self.engine.is_playing:
            cur = self.engine.get_playback_position()
        else:
            idx = self.engine.get_cursor_in_block()[0]
            if idx >= 0 and not self.timeline.fragments[idx].muted:
                cur = self.engine.get_playback_position()
            else:
                cur = self.engine.get_cursor_vis()
        total = self.timeline.total_duration()
        self.status.setText(f"{cur:.3f} / {total:.3f}")

    # -----------------------------------------------------------------------
    # Программный интерфейс (API)
    # -----------------------------------------------------------------------
    def api_get_cursor_absolute(self) -> float:
        """Абсолютное время курсора в секундах исходника (точность до мс)."""
        return self.engine.get_cursor_absolute()

    def api_get_cursor_in_block(self) -> Tuple[int, float]:
        """(индекс блока, смещение от начала блока в секундах)."""
        return self.engine.get_cursor_in_block()

    def api_get_cursor_vis(self) -> float:
        return self.engine.get_cursor_vis()

    def api_set_cursor_vis(self, t_vis: float) -> None:
        self._on_seek_requested(t_vis)

    def api_set_cursor_absolute(self, source: str, abs_time: float) -> None:
        res = self.timeline.absolute_to_fragment_coords(source, abs_time)
        if res:
            _, _, vis_t, _ = res
            self._on_seek_requested(vis_t)

    def api_goto_start(self) -> None:
        self.engine.goto_start()
        self.timeline_widget.set_cursor_vis(0.0)
        self._refresh_status()

    def api_goto_end(self) -> None:
        total_vis = self.timeline.visual_duration()
        self.engine.goto_end()
        self.timeline_widget.set_cursor_vis(total_vis)
        self._refresh_status()

    def api_play(self) -> None:
        self.engine.play_from_vis(self.engine.get_cursor_vis())

    def api_pause(self) -> None:
        self.engine.pause()

    def api_toggle_pause(self) -> None:
        self.engine.toggle_pause()

    def api_add_marker(self, t_vis: Optional[float] = None,
                       label: str = "", color: str = "#ffcc00") -> Marker:
        if t_vis is None:
            t_vis = self.timeline_widget.cursor_vis
        m = self.timeline.add_marker(t_vis, label, color)
        self.timeline_widget.update()
        return m

    def api_remove_nearest_marker(self, t_vis: Optional[float] = None) -> None:
        if t_vis is None:
            t_vis = self.timeline_widget.cursor_vis
        if not self.timeline.markers:
            return
        nearest = min(self.timeline.markers, key=lambda m: abs(m.time - t_vis))
        self.timeline.remove_marker(nearest)
        self.timeline_widget.update()

    def api_split_at(self, t_vis: Optional[float] = None) -> bool:
        if t_vis is None:
            t_vis = self.timeline_widget.cursor_vis
        ok = self.timeline.split_vis_at(t_vis)
        self.timeline_widget.update()
        self._refresh_status()
        return ok

    def api_split_range(self, t_from: float, t_to: float) -> None:
        self.timeline.split_range(t_from, t_to)
        self.timeline_widget.update()
        self._refresh_status()

    def api_insert_fragment(self, frag: Fragment, t_vis: float) -> int:
        idx = self.timeline.insert_fragment(frag, t_vis)
        self.timeline_widget.update()
        self._refresh_status()
        return idx

    def api_read_file_as_fragment(
        self, path: str, start: Optional[float] = None,
        end: Optional[float] = None, speed: float = 1.0,
        muted: bool = False, label: str = ""
    ) -> Fragment:
        frag = self.timeline.add_file_as_fragment(
            path, start, end, speed, muted, label
        )
        self.timeline_widget.update()
        self._refresh_status()
        return frag

    def api_highlight(
        self, start: float, end: float, color: str = "#ffaa00",
        hatch: bool = True, label: str = ""
    ) -> Highlight:
        h = self.timeline.add_highlight(start, end, color, hatch, label)
        self.timeline_widget.update()
        return h

    def api_clear_highlights(self) -> None:
        self.timeline.highlights.clear()
        self.timeline_widget.update()

    def api_play_fragment(self, idx: int) -> None:
        self.engine.play_fragment(idx)

    def api_play_fragment_at(self, t_vis: float) -> None:
        idx, local, _ = self.timeline.vis_to_fragment(t_vis)
        if idx >= 0:
            self.engine.play_fragment(idx, self.timeline.fragments[idx].start + local)

    def api_toggle_muted_at(self, t_vis: float) -> None:
        idx, _, _ = self.timeline.vis_to_fragment(t_vis)
        if idx >= 0:
            self.timeline.fragments[idx].muted = not self.timeline.fragments[idx].muted
            self.timeline_widget.update()
            self._refresh_status()

    def api_step_marker(self, direction: int = 1,
                        every_other: bool = False) -> Optional[Marker]:
        m = self.engine.step_marker(direction, every_other)
        if m is not None:
            self.timeline_widget.set_cursor_vis(m.time)
            self._refresh_status()
        return m

    def api_absolute_to_fragment_coords(
        self, source: str, abs_time: float
    ) -> Optional[Tuple[int, float, float, Optional[float]]]:
        return self.timeline.absolute_to_fragment_coords(source, abs_time)

    def api_vis_to_fragment(self, t_vis: float) -> Tuple[int, float, float]:
        return self.timeline.vis_to_fragment(t_vis)


# ---------------------------------------------------------------------------
# Запуск GUI
# ---------------------------------------------------------------------------
def run_gui() -> None:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()