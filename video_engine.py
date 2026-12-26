# video_engine.py
"""
Video Engine — просмотрщик видео с фрагментами, метками и аудиоволной.
Зависимости: PySide6, python-mpv, PyAV (опционально), numpy.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable

import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, Signal, QObject
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QFont, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QSplitter,
    QLabel, QMenu, QFileDialog, QMessageBox, QHBoxLayout, QPushButton
)

try:
    import mpv
    MPV_AVAILABLE = True
except ImportError:
    MPV_AVAILABLE = False

try:
    import av
    AV_AVAILABLE = True
except ImportError:
    AV_AVAILABLE = False


# ---------------------------------------------------------------------------
# Модель данных
# ---------------------------------------------------------------------------

@dataclass
class Fragment:
    """Фрагмент таймлайна: ссылка на файл + интервал [start, end) в секундах."""
    source: str
    start: float
    end: float
    speed: float = 1.0
    muted: bool = False          # невоспроизводимый (вырезанный) фрагмент
    label: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Marker:
    """Метка на таймлайне (абсолютное время)."""
    time: float
    label: str = ""
    color: str = "#ffcc00"


# ---------------------------------------------------------------------------
# Таймлайн: фрагменты + метки + преобразования времени
# ---------------------------------------------------------------------------

class Timeline:
    def __init__(self):
        self.fragments: List[Fragment] = []
        self.markers: List[Marker] = []
        self._source_durations: dict[str, float] = {}

    # --- управление фрагментами ---
    def add_fragment(self, frag: Fragment):
        self.fragments.append(frag)

    def total_duration(self) -> float:
        """Длина таймлайна без вырезанных фрагментов (muted пропускаются)."""
        return sum(f.duration for f in self.fragments if not f.muted)

    def timeline_to_absolute(self, t: float) -> Tuple[int, float]:
        """Перевести время таймлайна в (индекс фрагмента, локальное время)."""
        acc = 0.0
        for i, f in enumerate(self.fragments):
            if f.muted:
                continue
            if t < acc + f.duration:
                return i, f.start + (t - acc)
            acc += f.duration
        if self.fragments:
            last = self.fragments[-1]
            return len(self.fragments) - 1, last.end
        return -1, 0.0

    def absolute_to_timeline(self, source: str, abs_time: float) -> Optional[float]:
        """Найти фрагмент, содержащий absolute time, и вернуть время таймлайна."""
        acc = 0.0
        for f in self.fragments:
            if f.muted:
                continue
            if f.source == source and f.start <= abs_time < f.end:
                return acc + (abs_time - f.start)
            acc += f.duration
        return None

    def split_at(self, t: float):
        """Разбить фрагмент в позиции t (время таймлайна)."""
        idx, local = self.timeline_to_absolute(t)
        if idx < 0:
            return
        f = self.fragments[idx]
        if f.muted:
            return
        abs_pos = f.start + local
        if abs_pos <= f.start or abs_pos >= f.end:
            return
        left = Fragment(f.source, f.start, abs_pos, f.speed, f.muted, f.label)
        right = Fragment(f.source, abs_pos, f.end, f.speed, f.muted, f.label)
        self.fragments[idx:idx + 1] = [left, right]
        # метки остаются на месте — они в абсолютном времени таймлайна

    def insert_fragment(self, frag: Fragment, t: float):
        """Вставить фрагмент в позицию t (разбивая существующий при необходимости)."""
        self.split_at(t)
        idx, _ = self.timeline_to_absolute(t)
        if idx < 0:
            self.fragments.append(frag)
        else:
            self.fragments.insert(idx, frag)

    # --- метки ---
    def add_marker(self, time: float, label: str = ""):
        self.markers.append(Marker(time, label))
        self.markers.sort(key=lambda m: m.time)

    def remove_marker(self, marker: Marker):
        if marker in self.markers:
            self.markers.remove(marker)

    def next_marker(self, t: float, step: int = 1) -> Optional[Marker]:
        after = [m for m in self.markers if m.time > t]
        before = [m for m in self.markers if m.time <= t]
        if step > 0:
            return after[0] if after else None
        else:
            return before[-1] if before else None

    # --- длительности исходников ---
    def probe_duration(self, source: str) -> float:
        if source in self._source_durations:
            return self._source_durations[source]
        if AV_AVAILABLE:
            try:
                container = av.open(source)
                dur = float(container.duration / av.time_base)
                container.close()
                self._source_durations[source] = dur
                return dur
            except Exception:
                pass
        return 0.0


# ---------------------------------------------------------------------------
# Аудиоволна (упрощённая, через PyAV)
# ---------------------------------------------------------------------------

class WaveformData:
    """Предварительно вычисленная волна для отрисовки."""
    def __init__(self, samples: np.ndarray, duration: float):
        self.samples = samples  # нормализованные амплитуды 0..1
        self.duration = duration

    @classmethod
    def from_file(cls, path: str, max_points: int = 20000) -> "WaveformData":
        if not AV_AVAILABLE:
            return cls(np.zeros(100), 0.0)
        try:
            container = av.open(path)
            stream = container.streams.audio[0]
            samples = []
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                samples.append(np.abs(arr).max())
            container.close()
            if not samples:
                return cls(np.zeros(100), 0.0)
            arr = np.array(samples, dtype=np.float32)
            # downsampling до max_points
            if len(arr) > max_points:
                step = len(arr) // max_points
                arr = arr[:step * max_points].reshape(-1, step).max(axis=1)
            arr = arr / (arr.max() + 1e-9)
            dur = float(container.duration / av.time_base) if container.duration else 0.0
            return cls(arr, dur)
        except Exception:
            return cls(np.zeros(100), 0.0)


# ---------------------------------------------------------------------------
# Виджет таймлайна + аудиоволна
# ---------------------------------------------------------------------------

class TimelineWidget(QWidget):
    """Нижняя панель: волна, фрагменты, метки, курсор."""
    seekRequested = Signal(float)          # время таймлайна
    contextMenuRequested = Signal(QPointF)

    def __init__(self, timeline: Timeline, parent=None):
        super().__init__(parent)
        self.timeline = timeline
        self.waveform: Optional[WaveformData] = None
        self.cursor_time = 0.0
        self.view_start = 0.0
        self.view_end = 100.0
        self.min_view = 0.1
        self.setMinimumHeight(120)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)

    def set_waveform(self, wf: WaveformData):
        self.waveform = wf
        self.update()

    def set_cursor(self, t: float):
        self.cursor_time = max(0.0, min(t, self.timeline.total_duration()))
        self.update()

    def _time_to_x(self, t: float) -> float:
        if self.view_end <= self.view_start:
            return 0.0
        return (t - self.view_start) / (self.view_end - self.view_start) * self.width()

    def _x_to_time(self, x: float) -> float:
        if self.width() == 0:
            return self.view_start
        return self.view_start + x / self.width() * (self.view_end - self.view_start)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        # фон
        p.fillRect(0, 0, w, h, QColor("#1e1e1e"))

        total = self.timeline.total_duration()
        if total <= 0:
            p.setPen(QColor("#888"))
            p.drawText(10, 20, "Нет фрагментов")
            return

        # --- волна ---
        if self.waveform and self.waveform.samples.size:
            arr = self.waveform.samples
            dur = self.waveform.duration or total
            for x in range(w):
                t = self._x_to_time(x)
                if t < 0 or t > dur:
                    continue
                idx = int(t / dur * (len(arr) - 1))
                amp = float(arr[idx]) * (h * 0.4)
                y = h / 2
                p.setPen(QPen(QColor("#3a7bd5"), 1))
                p.drawLine(x, int(y - amp), x, int(y + amp))

        # --- фрагменты (рамки) ---
        acc = 0.0
        for f in self.timeline.fragments:
            if f.muted:
                continue
            x1 = self._time_to_x(acc)
            x2 = self._time_to_x(acc + f.duration)
            if f.muted:
                p.fillRect(QRectF(x1, 0, x2 - x1, h), QColor(80, 80, 80, 80))
            p.setPen(QPen(QColor("#555"), 1, Qt.DashLine))
            p.drawLine(int(x1), 0, int(x1), h)
            acc += f.duration

        # --- выделенные (невоспроизводимые) фрагменты ---
        acc = 0.0
        for f in self.timeline.fragments:
            if f.muted:
                x1 = self._time_to_x(acc)
                x2 = self._time_to_x(acc + f.duration)
                p.fillRect(QRectF(x1, 0, x2 - x1, h), QColor(200, 50, 50, 60))
                # штриховка
                pen = QPen(QColor(200, 50, 50, 120), 1, Qt.DotLine)
                p.setPen(pen)
                for sx in range(int(x1), int(x2), 6):
                    p.drawLine(sx, 0, sx + 6, h)
            acc += f.duration

        # --- метки ---
        for m in self.timeline.markers:
            x = self._time_to_x(m.time)
            p.setPen(QPen(QColor(m.color), 2))
            p.drawLine(int(x), 0, int(x), h)
            p.setPen(QColor(m.color))
            p.drawText(int(x) + 3, 15, m.label)

        # --- курсор ---
        cx = self._time_to_x(self.cursor_time)
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(int(cx), 0, int(cx), h)

    # --- мышь ---
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            t = self._x_to_time(event.position().x())
            self.seekRequested.emit(t)

    def mouseMoveEvent(self, event):
        # можно показать время под курсором
        pass

    def wheelEvent(self, event):
        """Масштабирование относительно курсора мыши."""
        delta = event.angleDelta().y()
        if delta == 0:
            return
        mouse_x = event.position().x()
        mouse_t = self._x_to_time(mouse_x)
        factor = 0.9 if delta > 0 else 1.1
        new_span = (self.view_end - self.view_start) * factor
        new_span = max(self.min_view, min(new_span, self.timeline.total_duration() * 2))
        ratio = (mouse_t - self.view_start) / (self.view_end - self.view_start) if self.view_end > self.view_start else 0.5
        self.view_start = mouse_t - ratio * new_span
        self.view_end = self.view_start + new_span
        self.view_start = max(0, self.view_start)
        self.view_end = min(self.timeline.total_duration(), self.view_end)
        if self.view_end <= self.view_start:
            self.view_start, self.view_end = 0, self.timeline.total_duration()
        self.update()

    def _on_context_menu(self, pos: QPointF):
        self.contextMenuRequested.emit(pos)


# ---------------------------------------------------------------------------
# Видео-виджет (окно для mpv)
# ---------------------------------------------------------------------------

class VideoWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DontCreateNativeWidgetSiblings)
        self.setMinimumSize(320, 240)
        self.setStyleSheet("background: black;")

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)


# ---------------------------------------------------------------------------
# Движок воспроизведения (обёртка mpv)
# ---------------------------------------------------------------------------

class VideoEngine(QObject):
    positionChanged = Signal(float)   # время таймлайна
    durationChanged = Signal(float)

    def __init__(self, video_widget: VideoWidget, timeline: Timeline, parent=None):
        super().__init__(parent)
        self.timeline = timeline
        self.video_widget = video_widget
        self._player = None
        self._current_index = -1
        self._current_local_start = 0.0
        self._playing = False
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._update_position)

        if MPV_AVAILABLE:
            self._player = mpv.MPV(
                wid=str(int(video_widget.winId())),
                osc=False,
                input_default_bindings=False,
                input_vo_keyboard=False,
                keep_open="yes",
                gapless_audio="yes",
                hr_seek="yes",
            )
            self._player.observe_property("time-pos", self._on_time_pos)
            self._player.observe_property("pause", self._on_pause)
        else:
            print("python-mpv не установлен — воспроизведение недоступно.")

    # --- управление ---
    def load_file(self, path: str):
        if self._player:
            self._player.loadfile(path)
            self._player.pause = True

    def play_fragment(self, index: int, start: Optional[float] = None, end: Optional[float] = None):
        """Воспроизвести фрагмент по индексу (с опциональными границами)."""
        if not self._player or index < 0 or index >= len(self.timeline.fragments):
            return
        f = self.timeline.fragments[index]
        s = start if start is not None else f.start
        e = end if end is not None else f.end
        self._current_index = index
        self._current_local_start = s
        self._player.loadfile(f.source, "replace", start=str(s), end=str(e), pause="no")
        self._player.speed = f.speed
        self._playing = True
        self._timer.start()

    def toggle_pause(self):
        if self._player:
            self._player.pause = not self._player.pause
            self._playing = not self._player.pause
            if self._playing:
                self._timer.start()
            else:
                self._timer.stop()

    def stop(self):
        if self._player:
            self._player.pause = True
            self._playing = False
            self._timer.stop()

    def seek_absolute(self, source_time: float):
        """Seek в абсолютное время исходного файла."""
        if self._player:
            self._player.command("seek", str(source_time), "absolute")
            self._timer.start()

    def seek_timeline(self, t: float):
        """Seek по времени таймлайна (с учётом фрагментов)."""
        idx, local = self.timeline.timeline_to_absolute(t)
        if idx < 0:
            return
        f = self.timeline.fragments[idx]
        abs_time = f.start + local
        self._current_index = idx
        self._player.loadfile(f.source, "replace", start=str(abs_time), pause="yes")
        self._player.pause = False
        self._playing = True
        self._timer.start()

    def set_speed(self, speed: float):
        if self._player:
            self._player.speed = speed

    def get_position(self) -> float:
        """Текущее время таймлайна."""
        if not self._player or self._current_index < 0:
            return 0.0
        pos = self._player.time_pos
        if pos is None:
            return 0.0
        f = self.timeline.fragments[self._current_index]
        acc = 0.0
        for i, fr in enumerate(self.timeline.fragments):
            if i == self._current_index:
                break
            if not fr.muted:
                acc += fr.duration
        return acc + max(0.0, pos - f.start)

    def _on_time_pos(self, name, value):
        if value is not None:
            self.positionChanged.emit(self.get_position())

    def _on_pause(self, name, value):
        self._playing = not value

    def _update_position(self):
        if self._playing and self._player:
            self.positionChanged.emit(self.get_position())
            # автоматический переход к следующему фрагменту
            pos = self._player.time_pos
            if pos is not None and self._current_index >= 0:
                f = self.timeline.fragments[self._current_index]
                if pos >= f.end - 0.05:
                    self._advance()

    def _advance(self):
        """Перейти к следующему воспроизводимому фрагменту."""
        for i in range(self._current_index + 1, len(self.timeline.fragments)):
            if not self.timeline.fragments[i].muted:
                self.play_fragment(i)
                return
        self.stop()


# ---------------------------------------------------------------------------
# Главное окно
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Engine — демо")
        self.resize(1200, 800)

        self.timeline = Timeline()
        self.engine: Optional[VideoEngine] = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # видео + таймлайн через splitter
        splitter = QSplitter(Qt.Vertical)
        self.video_widget = VideoWidget()
        self.timeline_widget = TimelineWidget(self.timeline)
        splitter.addWidget(self.video_widget)
        splitter.addWidget(self.timeline_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

        # статусная строка
        self.status = QLabel("Готово")
        layout.addWidget(self.status)

        # движок
        if MPV_AVAILABLE:
            self.engine = VideoEngine(self.video_widget, self.timeline, self)
            self.engine.positionChanged.connect(self._on_position)
            self.engine.durationChanged.connect(lambda d: None)

        # сигналы
        self.timeline_widget.seekRequested.connect(self._on_seek_requested)
        self.timeline_widget.contextMenuRequested.connect(self._on_context_menu)

    def _on_position(self, t: float):
        self.timeline_widget.set_cursor(t)
        total = self.timeline.total_duration()
        self.status.setText(f"{t:07.3f} / {total:07.3f}")

    def _on_seek_requested(self, t: float):
        if self.engine:
            self.engine.seek_timeline(t)

    def _on_context_menu(self, pos: QPointF):
        menu = QMenu(self)
        menu.addAction("Разбить фрагмент здесь", lambda: self._split_at_cursor())
        menu.addAction("Добавить метку", lambda: self._add_marker())
        menu.addAction("Удалить метку рядом", lambda: self._remove_marker_near())
        menu.addAction("Пометить как невоспроизводимый", lambda: self._mute_current())
        menu.addSeparator()
        menu.addAction("Воспроизвести только этот фрагмент", lambda: self._play_current_only())
        menu.exec(self.timeline_widget.mapToGlobal(pos.toPoint()))

    def _split_at_cursor(self):
        self.timeline.split_at(self.timeline_widget.cursor_time)
        self.timeline_widget.update()

    def _add_marker(self):
        self.timeline.add_marker(self.timeline_widget.cursor_time, "M")
        self.timeline_widget.update()

    def _remove_marker_near(self):
        t = self.timeline_widget.cursor_time
        for m in list(self.timeline.markers):
            if abs(m.time - t) < 0.5:
                self.timeline.remove_marker(m)
                break
        self.timeline_widget.update()

    def _mute_current(self):
        idx, _ = self.timeline.timeline_to_absolute(self.timeline_widget.cursor_time)
        if idx >= 0:
            self.timeline.fragments[idx].muted = True
            self.timeline_widget.update()

    def _play_current_only(self):
        idx, _ = self.timeline.timeline_to_absolute(self.timeline_widget.cursor_time)
        if idx >= 0 and self.engine:
            f = self.timeline.fragments[idx]
            self.engine.play_fragment(idx, f.start, f.end)


# ---------------------------------------------------------------------------
# Точка входа для ручного запуска
# ---------------------------------------------------------------------------

def run_gui():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()