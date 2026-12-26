# video_engine.py
"""
Video Engine — библиотека и GUI-просмотрщик видео с фрагментами,
аудиоволной, метками, выделениями и программным интерфейсом.

Зависимости: PySide6, python-mpv (libmpv-2.dll), numpy, av (опционально).
"""
from __future__ import annotations

import io
import os
import sys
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

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def copy(self) -> "Fragment":
        return Fragment(
            source=self.source,
            start=self.start,
            end=self.end,
            speed=self.speed,
            muted=self.muted,
            label=self.label,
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

    def add_fragment(self, frag: Fragment) -> None:
        self.fragments.append(frag)

    def visual_duration(self) -> float:
        return sum(f.duration for f in self.fragments)

    def total_duration(self) -> float:
        """Длина без muted-фрагментов (для статуса и воспроизведения)."""
        return sum(f.duration for f in self.fragments if not f.muted)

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
            d = f.duration
            if t_play < acc + d:
                local = max(0.0, t_play - acc)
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
                acc += fr.duration
        return acc + min(max(0.0, local), f.duration)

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
        left = Fragment(f.source, f.start, abs_time, f.speed, f.muted, f.label)
        right = Fragment(f.source, abs_time, f.end, f.speed, f.muted, f.label)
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
        self._source_durations[source] = dur
        return dur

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
    def from_file(cls, path: str, max_points: int = 20000) -> "WaveformData":
        if not AV_AVAILABLE or av is None:
            return cls(np.zeros(100, dtype=np.float32), 0.0)
        container = None
        try:
            container = av.open(path)
            if not container.streams.audio:
                return cls(np.zeros(100, dtype=np.float32), 0.0)
            stream = container.streams.audio[0]
            peaks: List[float] = []
            for frame in container.decode(stream):
                try:
                    arr = frame.to_ndarray()
                except Exception:
                    continue
                if arr is None or arr.size == 0:
                    continue
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                peaks.append(float(np.abs(arr).max()))
            dur = float(container.duration / av.time_base) if container.duration else 0.0
            if not peaks:
                return cls(np.zeros(100, dtype=np.float32), dur)
            arr_out = np.array(peaks, dtype=np.float32)
            if len(arr_out) > max_points:
                step = max(1, len(arr_out) // max_points)
                arr_out = arr_out[: step * max_points].reshape(-1, step).max(axis=1)
            mx = float(arr_out.max())
            if mx > 1e-9:
                arr_out = arr_out / mx
            return cls(arr_out, dur)
        except Exception:
            return cls(np.zeros(100, dtype=np.float32), 0.0)
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass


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
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#1e1e1e"))

        total_vis = self.timeline.visual_duration()
        if total_vis <= 0:
            p.setPen(QColor("#888888"))
            p.drawText(12, 24, "Нет фрагментов")
            return

        # волна (привязка к visual-длительности)
        if self.waveform is not None and self.waveform.samples.size > 0:
            arr = self.waveform.samples
            wf_dur = self.waveform.duration or total_vis
            if wf_dur > 0:
                for x in range(w):
                    t = self._x_to_time(x)
                    if t < 0 or t > wf_dur:
                        continue
                    idx = int(t / wf_dur * (len(arr) - 1))
                    idx = max(0, min(idx, len(arr) - 1))
                    amp = float(arr[idx]) * (h * 0.36)
                    y = h * 0.5
                    p.setPen(QPen(QColor("#3a7bd5"), 1))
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
    errorOccurred = Signal(str)

    def __init__(self, video_widget: VideoWidget, timeline: Timeline,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self.video_widget = video_widget
        self._player: Any = None

        self._playing = False
        self._current_idx = -1
        self._current_local = 0.0
        self._cursor_vis = 0.0
        self._cursor_abs = 0.0
        self._on_muted_preview = False
        self._single_mode = False
        self._playlist_indices: List[int] = []
        self._single_end: Optional[float] = None

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._on_timer)

        if MPV_AVAILABLE and mpv is not None:
            try:
                self._player = mpv.MPV(
                    wid=str(int(self.video_widget.winId())),
                    osc=False,
                    input_default_bindings=False,
                    input_vo_keyboard=False,
                    keep_open="yes",
                    gapless_audio="yes",
                    hr_seek="yes",
                )
                self._player.observe_property("time-pos", self._on_time_pos)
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
                    acc += f.duration
            return acc
        return pb

    # --- загрузка/воспроизведение ---
    def show_frame_at_vis(self, t_vis: float) -> None:
        """Показать кадр в позиции visual time (в т.ч. muted)."""
        if self._player is None:
            return
        idx, local, abs_t = self.timeline.vis_to_fragment(t_vis)
        if idx < 0:
            return
        f = self.timeline.fragments[idx]
        self._on_muted_preview = f.muted
        self._single_mode = True
        self._single_end = abs_t
        try:
            self._player.pause = True
            self._player.loadfile(
                f.source, "replace",
                start=str(abs_t),
                pause="yes",
            )
            self._player.speed = f.speed
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
            self._update_cursor_from_vis(t_vis)
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def play_from_vis(self, t_vis: float) -> None:
        """Воспроизвести с visual-позиции с gapless-переходами (muted пропускаются)."""
        if self._player is None:
            return
        total_play = self.timeline.total_duration()
        if total_play <= 0:
            return

        idx, local, abs_t = self.timeline.vis_to_fragment(t_vis)
        if idx < 0:
            return

        # Найти первый воспроизводимый фрагмент >= idx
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
        playlist_indices: List[int] = [first_i]
        for i in range(first_i + 1, len(self.timeline.fragments)):
            f = self.timeline.fragments[i]
            if not f.muted and f.duration > 1e-4:
                playlist_indices.append(i)

        self._playlist_indices = playlist_indices
        self._single_mode = False
        self._single_end = None
        self._on_muted_preview = False

        try:
            first_f = self.timeline.fragments[first_i]
            self._player.loadfile(
                first_f.source, "replace",
                start=str(first_s),
                end=str(first_f.end),
            )
            self._player.speed = first_f.speed
            for i in playlist_indices[1:]:
                f = self.timeline.fragments[i]
                self._player.loadfile(
                    f.source, "append",
                    start=str(f.start),
                    end=str(f.end),
                )
            self._player.pause = False
            self._playing = True
            self.playingChanged.emit(True)
            self._timer.start()
            self._current_idx = first_i
            self._current_local = max(0.0, first_s - first_f.start)
            self._cursor_vis = self.timeline.fragment_to_vis(first_i, self._current_local)
            self._cursor_abs = first_s
            self.positionChanged.emit(self._cursor_vis)
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def play_fragment(self, idx: int, start_abs: Optional[float] = None,
                      end_abs: Optional[float] = None) -> None:
        """Воспроизвести один фрагмент (включая muted)."""
        if self._player is None or idx < 0 or idx >= len(self.timeline.fragments):
            return
        f = self.timeline.fragments[idx]
        s = f.start if start_abs is None else max(f.start, start_abs)
        e = f.end if end_abs is None else min(f.end, end_abs)
        if e <= s:
            return
        self._single_mode = True
        self._single_end = e
        self._on_muted_preview = f.muted
        self._playlist_indices = [idx]
        try:
            self._player.loadfile(
                f.source, "replace",
                start=str(s),
                end=str(e),
            )
            self._player.speed = f.speed
            self._player.pause = False
            self._playing = True
            self.playingChanged.emit(True)
            self._timer.start()
            self._current_idx = idx
            self._current_local = s - f.start
            self._cursor_vis = self.timeline.fragment_to_vis(idx, self._current_local)
            self._cursor_abs = s
            self.positionChanged.emit(self._cursor_vis)
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def pause(self) -> None:
        if self._player is None:
            return
        try:
            self._player.pause = True
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def toggle_pause(self) -> None:
        if self._player is None:
            return
        if self._playing:
            self.pause()
        else:
            self.play_from_vis(self._cursor_vis)

    def stop(self) -> None:
        if self._player is None:
            return
        try:
            self._player.pause = True
            self._playing = False
            self.playingChanged.emit(False)
            self._timer.stop()
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def set_speed(self, speed: float) -> None:
        if self._player is not None:
            try:
                self._player.speed = speed
            except Exception as e:
                self.errorOccurred.emit(str(e))

    def goto_start(self) -> None:
        self.show_frame_at_vis(0.0)

    def goto_end(self) -> None:
        self.show_frame_at_vis(self.timeline.visual_duration())

    # --- внутренние обработчики mpv ---
    def _on_pause(self, name: str, value: Any) -> None:
        if value is not None:
            self._playing = not bool(value)
            self.playingChanged.emit(self._playing)

    def _on_playlist_pos(self, name: str, value: Any) -> None:
        if value is None or self._player is None:
            return
        try:
            pos = int(value)
        except Exception:
            return
        if 0 <= pos < len(self._playlist_indices):
            frag_idx = self._playlist_indices[pos]
            self._current_idx = frag_idx
            f = self.timeline.fragments[frag_idx]
            try:
                self._player.speed = f.speed
            except Exception:
                pass

    def _on_time_pos(self, name: str, value: Any) -> None:
        if value is None or self._player is None:
            return
        if not self._playing and not self._single_mode:
            return
        idx = self._current_idx
        if idx < 0 or idx >= len(self.timeline.fragments):
            return
        f = self.timeline.fragments[idx]
        local = max(0.0, min(float(value) - f.start, f.duration))
        vis_t = self.timeline.fragment_to_vis(idx, local)
        self._current_local = local
        self._cursor_vis = vis_t
        self._cursor_abs = f.start + local
        if self._playing:
            self.positionChanged.emit(vis_t)

    def _on_timer(self) -> None:
        if self._player is None or not self._playing:
            return
        if self._single_mode and self._single_end is not None:
            pos = self._player.time_pos
            if pos is not None and pos >= self._single_end - 0.04:
                self.pause()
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