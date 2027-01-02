"""Главное окно VideoAnnotator.

GUI.py отвечает за:
* открытие медиа и жизненный цикл проекта;
* десять слоёв меток и их фрагменты; слой n работает с результатом слоя n-1
  (см. levels.py);
* визуализацию, мышь, курсор, переходы и базовые команды;
* объединение аннотаций с VideoEditor.v2 Timeline/VideoEngine;
* историю, autosave, экспорт и программный API для внешних модулей.

Вычислительные алгоритмы вынесены в Clasters.py, Pauses.py, Level.py,
запись микрофона — в Record.py, экспорт — в Render.py, озвучивание текста —
в voice_gui.py, voice_client.py и папке voice/.
"""
from __future__ import annotations

import bisect
import copy
import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from settings import (AppSettings, SettingsStore, project_state_path, CACHE_DIR, PROJECTS_DIR,
                      AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS)
from burner import Burner
from history import History, undoable
import smoother
import autopause
from subtitles import (DEFAULT_STYLE, StyleDialog, TranscriptPanel, parse_srt, to_srt)
from video_engine import (Fragment, Marker, Timeline, TimelineWidget, VideoWidget,
                          VideoEngine, WaveformData, MPV_AVAILABLE, AV_AVAILABLE)
from Pauses import (PauseInterval, PauseMarking, find_pauses, make_pause_markings,
                    pause_threshold_info, pause_rms_profile, PausesPanel)
from Clasters import (cluster_embeddings, find_similar_windows, compute_embeddings,
                      Cluster, ClusterPiece, ClusterReport, ClustersPanel)
from Level import LevelPanel, LevelSettings, apply_level, analyse_level, estimate_peak
from Record import RecordDialog
from Render import render_project, _render, _ffprobe
import fit
import levels
from voice_client import VoiceClient
from voice_gui import SpeakDialog, VoiceSettingsDialog
from selection_logic import constrain_selection_endpoint, snap_fragment_boundaries

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, QThread, Signal, QPointF
from PySide6.QtGui import QPixmap, QAction, QPainter, QColor, QPen, QBrush, QFont, QFontMetrics, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
    QProgressDialog, QPushButton, QWidgetAction, QSplitter, QSpinBox, QVBoxLayout, QWidget,
    QListWidget, QListWidgetItem, QDialogButtonBox, QAbstractItemView, QSizePolicy,
)


# ---------------------------------------------------------------------------
# Вспомогательные структуры
# ---------------------------------------------------------------------------
DELETE_MODES = {
    "cut": {"title": "Вырезка", "color": "#D83B3B", "hatch": True},
    "accelerate": {"title": "Ускорение", "color": "#E49A32", "hatch": False},
    "motion": {"title": "По движению", "color": "#2E9E73", "hatch": False},
    "rife": {"title": "RIFE / оптический поток", "color": "#7A62C9", "hatch": False},
}
SPEED_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.85, 1.0,
                1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


def _default_layer(index: int) -> dict:
    return {"name": f"Класс {index + 1}", "marks_ms": [], "fragments": {}}


def _fragment_key(start_ms: float, end_ms: float) -> str:
    return f"{float(start_ms):.3f}:{float(end_ms):.3f}"


SMOOTH_MODES = ("motion", "rife", "smooth", "fade")   # smooth, fade — из старых проектов


def _default_meta() -> dict:
    return {
        "selected": False,
        "pause": False,
        "delete_mode": None,
        "target_duration_ms": None,
        "level_pct": None,
        "gain_db": 0.0,
        "show_level": False,
        "replacement_path": None,
        "replacement_kind": "",
        "replacement_start": 0.0,
        "replacement_end": None,
        "audio_source": None,
        "audio_start": 0.0,
        "audio_end": None,
        "level_audio_path": None,
        "burn_subtitles": False,
        "level_key": None,          # из какого содержимого посчитан выровненный звук
        "smooth_key": None,         # из какого содержимого построен переход
        "level_offset_ms": 0.0,   # смещение части внутри выровненного WAV
        "smooth_replacement": False,
        "label": "",
    }


def _copy_meta(value: dict | None) -> dict:
    out = _default_meta()
    if isinstance(value, dict):
        out.update(value)
    if out.get("delete_mode") in ("smooth", "fade"):
        out["delete_mode"] = "motion"
    return out


@contextmanager
def _busy_cursor():
    """Курсор ожидания на время длительной операции."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def _hms(ms: float) -> str:
    n = max(0, int(round(float(ms))))
    h, rem = divmod(n, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def _has_audio_stream(path: str) -> bool:
    try:
        import av
        with av.open(path) as container:
            return bool(container.streams.audio)
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
             "-of", "csv=p=0", path], capture_output=True, text=True, timeout=20)
        return bool(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _read_media_audio(path: str) -> tuple[np.ndarray, int]:
    """Загрузить аудио в mono float32 [-1,1].

    soundfile читает обычные аудиофайлы, PyAV — контейнеры с видео, FFmpeg
    используется как резервный декодер на Windows без PyAV.
    """
    ext = Path(path).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        try:
            import soundfile as sf
            x, sr = sf.read(path, dtype="float32", always_2d=False)
            if x.ndim == 2:
                mixed = x.mean(axis=1)
                source_rms = np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=0))
                mixed_rms = float(np.sqrt(np.mean(np.square(mixed, dtype=np.float64))))
                if source_rms.size and mixed_rms < float(np.max(source_rms)) * 0.25:
                    x = x[:, int(np.argmax(source_rms))]
                else:
                    x = mixed
            return np.asarray(x, dtype=np.float32), int(sr)
        except Exception:
            pass
    try:
        import av  # type: ignore
        chunks = []
        with av.open(path) as container:
            streams = list(container.streams.audio)
            if not streams:
                raise RuntimeError("В медиафайле отсутствует аудиодорожка")
            stream = streams[0]
            sr = int(stream.rate or 16000)
            for frame in container.decode(stream):
                raw = frame.to_ndarray()
                if np.issubdtype(raw.dtype, np.integer):
                    scale = float(max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max))
                    raw = raw.astype(np.float32) / max(scale, 1.0)
                else:
                    raw = raw.astype(np.float32, copy=False)
                if raw.ndim == 2:
                    channels = raw if raw.shape[0] <= 8 and raw.shape[1] > raw.shape[0] else raw.T
                    mixed = channels.mean(axis=0)
                    channel_rms = np.sqrt(np.mean(np.square(channels, dtype=np.float64), axis=1))
                    mixed_rms = float(np.sqrt(np.mean(np.square(mixed, dtype=np.float64))))
                    raw = channels[int(np.argmax(channel_rms))] if mixed_rms < float(np.max(channel_rms)) * 0.25 else mixed
                chunks.append(raw.reshape(-1))
            if not chunks:
                raise RuntimeError("Аудиодорожка пуста")
            return np.concatenate(chunks).astype(np.float32), sr
    except Exception:
        pass
    try:
        import subprocess, shutil
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg  # type: ignore
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        sr = 16000
        proc = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-vn", "-ac", "2",
                               "-ar", str(sr), "-f", "f32le", "pipe:1"],
                              capture_output=True, timeout=600, check=False)
        if proc.returncode != 0 or not proc.stdout:
            detail = proc.stderr.decode("utf-8", errors="replace")[-1000:]
            raise RuntimeError(detail or "В файле нет доступной аудиодорожки")
        decoded = np.frombuffer(proc.stdout, dtype="<f4").copy()
        if decoded.size % 2 == 0 and decoded.size:
            channels = decoded.reshape(-1, 2)
            mixed = channels.mean(axis=1)
            channel_rms = np.sqrt(np.mean(np.square(channels, dtype=np.float64), axis=0))
            mixed_rms = float(np.sqrt(np.mean(np.square(mixed, dtype=np.float64))))
            decoded = channels[:, int(np.argmax(channel_rms))] if mixed_rms < float(np.max(channel_rms)) * 0.25 else mixed
        return decoded.astype(np.float32, copy=False), sr
    except Exception as exc:
        raise RuntimeError(f"Не удалось извлечь аудио: {exc}") from exc


def _file_signature(path: str) -> dict:
    p = Path(path).resolve()
    st = p.stat()
    return {"path": str(p), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _infer_media_kind(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(f"Неподдерживаемый тип файла: {ext}")


# ---------------------------------------------------------------------------
# Фоновый экспорт
# ---------------------------------------------------------------------------
class ExportWorker(QThread):
    progressChanged = Signal(float, str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, source: str, output: str, segments: list[dict], parent=None):
        super().__init__(parent)
        self.source = source
        self.output = output
        self.segments = segments
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            result = render_project(self.source, self.output, self.segments,
                                    lambda f, t: self.progressChanged.emit(float(f), str(t)),
                                    lambda: self._cancel)
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Стабильная однострочная подпись фрагмента
# ---------------------------------------------------------------------------
class OneLineElidedLabel(QLabel):
    """Однострочная подпись: не меняет высоту панели, полный текст в tooltip."""
    def __init__(self, text: str = "", parent=None):
        self._full_text = ""
        super().__init__(text, parent)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(130)
        self.setFixedHeight(28)
        self.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._apply_elision()

    def _apply_elision(self) -> None:
        metrics = QFontMetrics(self.font())
        available = max(0, self.contentsRect().width() - 8)
        shown = metrics.elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, available
        )
        super().setText(shown)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._apply_elision()


# ---------------------------------------------------------------------------
# Волна с разметкой / мышью
# ---------------------------------------------------------------------------
class AnnotationTimelineWidget(TimelineWidget):
    """Наследник TimelineWidget: добавляет drag меток, курсорный zoom и overlays."""
    def __init__(self, main_window: "MainWindow", timeline: Timeline, parent=None):
        super().__init__(timeline, parent)
        self.main_window = main_window
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self._pending_mark = -1
        self._dragging_mark = False
        self._press_x = 0.0
        self._selecting_range = False
        self._selection_dragged = False
        self._selection_start_ms: float | None = None
        self._selection_end_ms: float | None = None
        self._drag_timer = QTimer(self)
        self._drag_timer.setInterval(150)
        self._drag_timer.timeout.connect(self._edge_pan_step)
        self._mouse_x: float | None = None
        self._pan_direction = 0

    def _active_marks(self) -> list[float]:
        return self.main_window.layers[self.main_window.current_class]["marks_ms"]

    def _nearest_mark(self, x: float) -> int:
        marks = self._active_marks()
        if not marks:
            return -1
        index = min(range(len(marks)), key=lambda i: abs(self._time_to_x(marks[i] / 1000.0) - x))
        return index if abs(self._time_to_x(marks[index] / 1000.0) - x) <= self.main_window.settings.mark_hit_pixels else -1

    def mousePressEvent(self, event):
        x = float(event.position().x())
        t = min(max(0.0, self._x_to_time(x)), self.timeline.visual_duration())
        if event.button() == Qt.MouseButton.LeftButton:
            if self.is_playing:
                self.clickWhilePlaying.emit()
                return
            self._press_x = x
            self._pending_mark = self._nearest_mark(x)
            self._dragging_mark = False
            self._selecting_range = self._pending_mark < 0
            self._selection_dragged = False
            if self._selecting_range:
                # Empty-area drag creates a new fragment bounded by two marks.
                self._selection_start_ms = t * 1000.0
                self._selection_end_ms = self._selection_start_ms
                self.main_window.set_cursor_ms(t * 1000.0)
                self.setCursor(Qt.CursorShape.CrossCursor)
                self.update()
            else:
                # A visible resize cursor makes it clear that the marker can
                # be moved rather than a range being selected.
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.main_window.show_wave_context_menu(t * 1000.0, self._nearest_mark(x), event.globalPosition().toPoint())
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        x = float(event.position().x())
        self._mouse_x = x
        t = min(max(0.0, self._x_to_time(x)), self.timeline.visual_duration())
        self.main_window.update_cursor_label(t * 1000.0)
        if self._pending_mark >= 0 and not self.is_playing:
            if abs(x - self._press_x) >= 2.0:
                self._dragging_mark = True
            if self._dragging_mark:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.main_window.move_mark(self._pending_mark, t * 1000.0)
        elif self._selecting_range and not self.is_playing:
            if abs(x - self._press_x) >= 3.0:
                self._selection_dragged = True
            if self._selection_dragged:
                self._selection_end_ms = self._constrain_selection_endpoint(t * 1000.0)
                self.setCursor(Qt.CursorShape.CrossCursor)
                self.update()
        elif not self._dragging_mark:
            self.setCursor(
                Qt.CursorShape.SizeHorCursor
                if self._nearest_mark(x) >= 0
                else Qt.CursorShape.ArrowCursor
            )
        self._pan_direction = -1 if x <= 40 else (1 if x >= self.width() - 40 else 0)
        if self._pan_direction and not self._drag_timer.isActive():
            self._drag_timer.start()
        elif not self._pan_direction:
            self._drag_timer.stop()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self._pending_mark >= 0 and not self._dragging_mark:
                marks = self._active_marks()
                if self._pending_mark < len(marks):
                    self.main_window.set_cursor_ms(marks[self._pending_mark])
            elif self._selecting_range:
                if self._selection_dragged and self._selection_start_ms is not None and self._selection_end_ms is not None:
                    self.main_window.create_fragment_from_selection(
                        self._selection_start_ms, self._selection_end_ms
                    )
                elif self._selection_start_ms is not None:
                    self.main_window.set_cursor_ms(self._selection_start_ms)
            self._selecting_range = False
            self._selection_dragged = False
            self._selection_start_ms = None
            self._selection_end_ms = None
            self._pending_mark = -1
            self._dragging_mark = False
            self._drag_timer.stop()
            self.main_window.end_mark_drag()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self._mouse_x = None
        self._drag_timer.stop()
        self._pan_direction = 0
        self.main_window.update_cursor_label(None)
        if not self._selecting_range and not self._dragging_mark:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)

    def _constrain_selection_endpoint(self, target_ms: float) -> float:
        """Stop a mouse selection at the first active-class mark it crosses."""
        start = self._selection_start_ms
        if start is None:
            return float(target_ms)
        target = min(max(0.0, float(target_ms)), self.main_window.media_duration_ms)
        return constrain_selection_endpoint(
            start, target, self._active_marks(),
            self.main_window.settings.mark_deduplicate_ms,
        )

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta:
            return
        total = self.timeline.visual_duration()
        if total <= 0:
            return
        old_span = max(1e-6, self.view_end - self.view_start)
        span = max(self.min_view, min(old_span * (0.8 if delta > 0 else 1.25), total * 1.5))
        # Масштабирование относительно курсора воспроизведения, не под мышью.
        anchor = min(max(self.cursor_vis, self.view_start), self.view_end)
        ratio = (anchor - self.view_start) / old_span
        new_start = anchor - ratio * span
        new_end = new_start + span
        if new_start < 0:
            new_start, new_end = 0.0, span
        if new_end > total:
            new_end = total
            new_start = max(0.0, total - span)
        self.view_start, self.view_end = new_start, new_end
        self.update()

    def _edge_pan_step(self):
        total = self.timeline.visual_duration()
        if total <= 0 or not self._pan_direction:
            self._drag_timer.stop(); return
        span = max(1e-6, self.view_end - self.view_start)
        shift = span * 0.08 * self._pan_direction
        start = min(max(0.0, self.view_start + shift), max(0.0, total - span))
        if abs(start - self.view_start) < 1e-9:
            self._pan_direction = 0
            self._drag_timer.stop()
            return
        self.view_start, self.view_end = start, min(total, start + span)
        if self._dragging_mark and self._pending_mark >= 0 and self._mouse_x is not None:
            t = self._x_to_time(self._mouse_x)
            self.main_window.move_mark(self._pending_mark, t * 1000.0)
        elif self._selecting_range and self._selection_dragged and self._mouse_x is not None:
            t = self._x_to_time(self._mouse_x)
            self._selection_end_ms = self._constrain_selection_endpoint(t * 1000.0)
        elif self._mouse_x is not None and not self.is_playing:
            # Keep the mouse stationary near the edge while the view scrolls;
            # the time cursor follows the changing time under that mouse point.
            # Avoid rebuilding the fragment controls on every 150-ms pan tick.
            t = min(max(0.0, self._x_to_time(self._mouse_x)), total)
            self.main_window.cursor_ms = t * 1000.0
            self.main_window.engine.show_frame_at_vis(t)
            self.main_window.timeline_widget.set_cursor_vis(t)
            self.main_window._refresh_cursor_readout()
        self.update()

    def set_waveform(self, wf):
        super().set_waveform(wf)
        # Волна изменилась — RMS-профиль для уровня паузы нужно пересчитать.
        mw = self.main_window
        mw._base_waveform = wf
        mw._refresh_level_waveform()
        mw._pause_rms_profile = None
        mw._pause_display_threshold_fraction = None
        mw._pause_quiet_ranges = []
        if getattr(mw, "show_pause_level", False) and wf is not None:
            QTimer.singleShot(0, mw._refresh_pause_level)

    def _paint_pause_level(self, p: QPainter):
        """RMS записи и порог паузы в одной шкале (той же, что у детектора)."""
        mw = self.main_window
        profile = mw._pause_rms_profile
        fraction = mw._pause_display_threshold_fraction
        if (not mw.show_pause_level or not mw.view_modules_visible.get("Паузы", True)
                or profile is None or fraction is None or not len(profile)):
            return
        h = self.height()
        mid, scale = h * 0.5, h * 0.36
        frame_s = mw.settings.pause_frame_ms / 1000.0
        p.save()
        p.setPen(QPen(QColor(255, 150, 40, 100), 1))
        for x in range(self.width()):
            t0, t1 = self._x_to_time(x), self._x_to_time(x + 1)
            lo = max(0, int(t0 / frame_s))
            if t1 < 0 or lo >= len(profile):
                continue
            hi = max(lo + 1, min(len(profile), int(math.ceil(t1 / frame_s))))
            amp = min(mid, float(np.max(profile[lo:hi])) * scale)
            p.drawLine(x, int(mid - amp), x, int(mid + amp))
        # Тихие участки (RMS <= порога) отмечаются только внутри полосы уровня:
        # фиолетовые — короче «Мин. тишины», малиновые — не короче неё.
        half = max(3.0, fraction * scale)  # при малом пороге полоса остаётся видимой
        top, height = int(round(mid - half)), int(round(2 * half))
        for start, end, is_long in mw._pause_quiet_ranges:
            x1, x2 = self._time_to_x(start), self._time_to_x(end)
            if x2 < 0 or x1 > self.width():
                continue
            color = QColor("#FF32A0") if is_long else QColor("#9A6CFF")
            p.fillRect(int(x1), top, max(1, int(x2) - int(x1)), height, color)
        p.setPen(QPen(QColor("#FFE13A"), 1, Qt.PenStyle.DashLine))
        for y in (mid - fraction * scale, mid + fraction * scale):
            p.drawLine(0, int(round(y)), self.width(), int(round(y)))
        p.restore()

    def _paint_target_level(self, p: QPainter):
        """Целевой уровень: две симметричные линии внутри фрагмента под курсором."""
        mw = self.main_window
        wf = mw._base_waveform
        if not mw.show_level_display or mw.level_panel is None or wf is None or not wf.samples.size:
            return
        found = mw._fragment_range_at()
        if found is None:
            return
        _, a, b = found
        x1 = int(round(self._time_to_x(a / 1000.0)))
        x2 = int(round(self._time_to_x(b / 1000.0)))
        h = self.height()
        mid = h * 0.5
        # Та же шкала, что у волны; проценты — от пика всей записи, как в АРУ.
        amp = min(mid, mw._level_wave_fraction(mw.level_panel.target.value(), (a + b) / 2) * h * 0.36)
        top, bottom = int(round(mid - amp)), int(round(mid + amp))
        p.fillRect(x1, top, max(1, x2 - x1), bottom - top, QColor(255, 225, 58, 40))
        p.setPen(QPen(QColor("#FFE13A"), 2))
        p.drawLine(x1, top, x2, top)
        p.drawLine(x1, bottom, x2, bottom)

    # --- кэш отрисовки -------------------------------------------------------
    # Волна и пометки при сотнях пауз рисуются десятки миллисекунд. Во время
    # игры меняется только курсор, поэтому остальное берётся из готовой картинки.
    def update(self, *args):
        self._cache_key = None
        super().update(*args)

    def set_cursor_vis(self, t_vis: float) -> None:
        self.cursor_vis = max(0.0, t_vis)
        QWidget.update(self)                      # без сброса кэша

    def paintEvent(self, event):
        mw = self.main_window
        ratio = self.devicePixelRatioF()
        key = (self.width(), self.height(), ratio, self.view_start, self.view_end,
               mw._fragment_range_at() if mw.show_level_display else None)
        if getattr(self, "_cache_key", None) != key:
            canvas = QPixmap(round(self.width() * ratio), round(self.height() * ratio))
            canvas.setDevicePixelRatio(ratio)
            self._canvas = canvas
            try:
                self._paint_static(event)
            finally:
                self._canvas = None
            self._cache, self._cache_key = canvas, key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        cx = self._time_to_x(self.cursor_vis)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(int(cx), 0, int(cx), self.height())
        p.setBrush(QBrush(QColor("#ffffff"))); p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF([QPointF(cx - 5, 0), QPointF(cx + 5, 0), QPointF(cx, 8)]))
        p.end()

    def _paint_static(self, event):
        # Base widget renders generic highlights; hide similarity groups without
        # affecting cluster overlays drawn below by this subclass.
        super().paintEvent(event)
        if self.timeline.visual_duration() <= 0:
            return
        p = QPainter(getattr(self, "_canvas", None) or self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        h = self.height()
        self._paint_pause_level(p)
        # Кластеры рисуются первым слоем под флажками.
        if (self.main_window.view_modules_visible.get("Кластеры", True)
                and self.main_window.show_clusters):
            for cluster in self.main_window.visible_clusters():
                col = QColor(cluster.color); col.setAlpha(88)
                edge = QColor(cluster.color); edge.setAlpha(220)
                p.setPen(QPen(edge, 1)); p.setBrush(QBrush(col))
                for piece in cluster.pieces:
                    x1 = self._time_to_x(piece.start_ms / 1000.0)
                    x2 = self._time_to_x(piece.end_ms / 1000.0)
                    p.drawRect(int(x1), 0, max(1, int(x2 - x1)), h)
        # Mouse range selection is rendered as a translucent band with firm
        # vertical boundaries, visually distinct from persistent annotations.
        if (self._selecting_range and self._selection_start_ms is not None
                and self._selection_end_ms is not None):
            sx = self._time_to_x(self._selection_start_ms / 1000.0)
            ex = self._time_to_x(self._selection_end_ms / 1000.0)
            left, right = sorted((sx, ex))
            p.fillRect(int(left), 0, max(1, int(right - left)), h, QColor(35, 190, 220, 58))
            p.setPen(QPen(QColor("#42DDF5"), 2))
            p.drawLine(int(sx), 0, int(sx), h)
            p.drawLine(int(ex), 0, int(ex), h)
            p.setBrush(QBrush(QColor("#42DDF5")))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(sx, 5), 4, 4)
            p.drawEllipse(QPointF(ex, 5), 4, 4)
        # While dragging a marker, accentuate the active boundary itself.
        active_marks = self._active_marks()
        if self._dragging_mark and 0 <= self._pending_mark < len(active_marks):
            mx = self._time_to_x(active_marks[self._pending_mark] / 1000.0)
            p.setPen(QPen(QColor("#8CFF68"), 3))
            p.drawLine(int(mx), 0, int(mx), h)
            p.setBrush(QBrush(QColor("#8CFF68")))
            p.setPen(QPen(QColor("#17351B"), 1))
            p.drawEllipse(QPointF(mx, 10), 6, 6)
        # Метаданные фрагментов текущего слоя и удаления в любом слое.
        layer = self.main_window.layers[self.main_window.current_class]
        marks = layer["marks_ms"]
        for a, b in zip(marks[:-1], marks[1:]):
            meta = layer["fragments"].get(_fragment_key(a, b), _default_meta())
            x1, x2 = self._time_to_x(a / 1000.0), self._time_to_x(b / 1000.0)
            if meta.get("selected"):
                c = QColor("#F3C742"); c.setAlpha(68)
                p.fillRect(int(x1), 0, max(1, int(x2-x1)), h, c)
            # Подсветка пауз рисуется отдельным слоем ниже, после остальных
            # метаданных: так она не теряется под заливкой выбора/удаления.
            if meta.get("delete_mode") in DELETE_MODES:
                spec = DELETE_MODES[meta["delete_mode"]]
                c = QColor(spec["color"]); c.setAlpha(85)
                rect_x, rect_w = int(x1), max(1, int(x2 - x1))
                p.fillRect(rect_x, 0, rect_w, h, c)
                if spec["hatch"]:
                    p.save(); p.setClipRect(rect_x, 0, rect_w, h)
                    p.setPen(QPen(QColor(spec["color"]), 1))
                    for sx in range(rect_x - h, rect_x + rect_w + h, 8):
                        p.drawLine(sx, h, sx + h, 0)
                    p.restore()
        # Отображаем только реально помеченные паузы текущего класса.
        # Соседние части одной паузы объединяются, чтобы внутренние метки
        # не дробили подсветку и не создавали ложные границы интервала.
        if self.main_window.view_modules_visible.get("Паузы", True):
            pause_ranges = []
            for a, b in zip(marks[:-1], marks[1:]):
                meta = layer["fragments"].get(_fragment_key(a, b), {})
                if not meta.get("pause"):
                    continue
                if pause_ranges and abs(pause_ranges[-1][1] - float(a)) <= 0.02:
                    pause_ranges[-1] = (pause_ranges[-1][0], float(b))
                else:
                    pause_ranges.append((float(a), float(b)))

            if pause_ranges:
                p.save()
                p.setClipRect(self.rect())
                fill = QColor("#20D99A")
                fill.setAlpha(112)
                edge = QColor("#5AF2BD")
                for pause_a, pause_b in pause_ranges:
                    x1 = self._time_to_x(pause_a / 1000.0)
                    x2 = self._time_to_x(pause_b / 1000.0)
                    if x2 < 0 or x1 > self.width():
                        continue
                    left = int(round(x1))
                    right = int(round(x2))
                    width = max(1, right - left)
                    p.fillRect(left, 0, width, h, fill)
                    # Тонкие, но контрастные внешние границы показывают
                    # точный интервал паузы; внутренних разделителей нет.
                    p.setPen(QPen(edge, 2))
                    p.drawLine(left, 0, left, h)
                    p.drawLine(right, 0, right, h)
                    p.drawLine(left, 1, right, 1)
                    p.drawLine(left, h - 2, right, h - 2)
                p.restore()

        self._paint_target_level(p)

        p.end()


# ---------------------------------------------------------------------------
# Программный API (фасад)
# ---------------------------------------------------------------------------
class EditorAPI:
    """Стабильный фасад для внешних модулей / сценариев автоматизации."""
    def __init__(self, window: "MainWindow"):
        self._w = window

    def open_media(self, path: str, ask_prepare: bool = True):
        return self._w.open_media(path, ask_prepare=ask_prepare)

    def close_media(self):
        return self._w.close_media()

    def get_cursor_ms(self) -> float:
        return self._w.cursor_ms

    def set_cursor_ms(self, position_ms: float):
        self._w.set_cursor_ms(position_ms)

    def get_fragment(self, position_ms: float | None = None) -> dict | None:
        return self._w.get_fragment_info(position_ms)

    def set_fragment_flags(self, selected: bool | None = None,
                           pause: bool | None = None,
                           deleted: bool | None = None,
                           delete_mode: str | None = None):
        self._w.set_fragment_flags(selected, pause, deleted, delete_mode)

    def insert_file(self, path: str, at_ms: float | None = None,
                    label: str = "", media_kind: str = "auto") -> int:
        return self._w.insert_file(path, at_ms, label, media_kind)

    def insert_block(self, block: np.ndarray, sample_rate: int,
                     at_ms: float | None = None, label: str = "Audio insert") -> int:
        return self._w.insert_block(block, sample_rate, at_ms, label)

    def replace_fragment_with_file(self, path: str, start_ms: float | None = None,
                                   end_ms: float | None = None,
                                   media_kind: str = "auto"):
        return self._w.replace_fragment_with_file(path, start_ms, end_ms, media_kind, with_audio)

    def save_fragment(self, path: str, start_ms: float | None = None, end_ms: float | None = None):
        return self._w.save_fragment(path, start_ms, end_ms)

    def replace_fragment_with_block(self, block: np.ndarray, sample_rate: int,
                                    start_ms: float | None = None,
                                    end_ms: float | None = None):
        return self._w.replace_fragment_with_block(block, sample_rate, start_ms, end_ms)

    def cut_fragment(self):
        return self._w.cut_fragment()

    def copy_fragment(self):
        return self._w.copy_fragment()

    def paste_fragment(self, at_ms: float | None = None):
        if at_ms is not None:
            self._w.set_cursor_ms(at_ms)
        return self._w.paste_fragment()

    def set_replacement_provider(self, callback: Callable[[dict], Any] | None):
        self._w.set_replacement_provider(callback)

    def save_annotations(self, path: str | None = None):
        return self._w.save_annotations(path)

    def export_result(self, path: str):
        return self._w.export_result(path)

    def create_fragment_from_selection(self, start_ms: float, end_ms: float) -> bool:
        """Создать фрагмент, добавив граничные метки в указанных координатах."""
        return self._w.create_fragment_from_selection(start_ms, end_ms)


# ---------------------------------------------------------------------------
# Диалог параметров подготовки медиа и эмбеддингов
# ---------------------------------------------------------------------------
class PrepareFileDialog(QDialog):
    """Параметры расчёта эмбеддингов перед открытием или повторным анализом."""
    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Подготовка файла")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.model_edit = QLineEdit(settings.embedding_model)
        self.layer_spin = QSpinBox(); self.layer_spin.setRange(0, 128); self.layer_spin.setValue(settings.embedding_layer)
        self.window_spin = QSpinBox(); self.window_spin.setRange(100, 120000); self.window_spin.setSuffix(" мс")
        self.window_spin.setValue(settings.embedding_window_ms)
        self.step_spin = QSpinBox(); self.step_spin.setRange(50, 120000); self.step_spin.setSuffix(" мс")
        self.step_spin.setValue(settings.embedding_step_ms)
        self.window_spin.valueChanged.connect(lambda value: self.step_spin.setMaximum(value))
        self.step_spin.setMaximum(self.window_spin.value())
        form.addRow("Модель", self.model_edit)
        form.addRow("Слой модели", self.layer_spin)
        form.addRow("Длина окна анализа", self.window_spin)
        form.addRow("Шаг окна", self.step_spin)
        layout.addLayout(form)
        self.compute_check = QCheckBox("Считать эмбеддинги")
        self.compute_check.setChecked(False)
        layout.addWidget(self.compute_check)
        hint = QLabel("Без эмбеддингов доступны разметка, паузы и громкость; кластеризация отключена.")
        hint.setWordWrap(True); hint.setStyleSheet("color:#777")
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def apply_to(self, settings: AppSettings):
        model = self.model_edit.text().strip()
        if not model:
            raise ValueError("Укажите идентификатор модели Hugging Face.")
        settings.embedding_model = model
        settings.embedding_layer = self.layer_spin.value()
        settings.embedding_window_ms = self.window_spin.value()
        settings.embedding_step_ms = min(self.step_spin.value(), settings.embedding_window_ms)
        settings.compute_embeddings_on_open = self.compute_check.isChecked()
        settings.validate()


# ---------------------------------------------------------------------------
# Диалог формирования списка файлов для склейки
# ---------------------------------------------------------------------------
class MergeFilesDialog(QDialog):
    """Список медиафайлов: добавить, удалить, сортировать и менять порядок."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Объединение файлов")
        self.resize(760, 460)
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        for title, slot in (("Добавить файлы…", self.add_files),
                            ("Добавить папку…", self.add_folder),
                            ("Убрать выбранные", self.remove_selected),
                            ("Очистить", self.clear),
                            ("По имени", self.sort_name),
                            ("По дате", self.sort_date),
                            ("↑", lambda: self.move_selected(-1)),
                            ("↓", lambda: self.move_selected(1))):
            button = QPushButton(title)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def add_paths(self, paths):
        existing = {self.list.item(i).text() for i in range(self.list.count())}
        for path in paths:
            p = str(Path(path).resolve())
            if p not in existing and Path(p).suffix.lower() in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
                self.list.addItem(QListWidgetItem(p)); existing.add(p)

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Добавить медиафайлы", "",
            "Медиа (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.mp4 *.webm *.mov *.mkv *.avi *.m4v)")
        self.add_paths(paths)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Добавить файлы из папки")
        if folder:
            paths = [str(x) for x in Path(folder).iterdir()
                     if x.is_file() and x.suffix.lower() in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS]
            self.add_paths(paths)

    def remove_selected(self):
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))

    def clear(self):
        self.list.clear()

    def sort_name(self):
        paths = sorted(self.paths(), key=lambda x: Path(x).name.casefold())
        self.set_paths(paths)

    def sort_date(self):
        paths = sorted(self.paths(), key=lambda x: Path(x).stat().st_mtime)
        self.set_paths(paths)

    def move_selected(self, direction: int):
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        if not rows: return
        if direction < 0:
            for row in rows:
                if row <= 0: continue
                item = self.list.takeItem(row)
                self.list.insertItem(row - 1, item); item.setSelected(True)
        else:
            for row in reversed(rows):
                if row >= self.list.count() - 1: continue
                item = self.list.takeItem(row)
                self.list.insertItem(row + 1, item); item.setSelected(True)

    def paths(self) -> list[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    def set_paths(self, paths: list[str]):
        self.list.clear(); self.add_paths(paths)


# ---------------------------------------------------------------------------
# Главное окно
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    replacementRequested = Signal(dict)
    fragmentChanged = Signal(dict)
    mediaOpened = Signal(str)
    mediaClosed = Signal()

    def __init__(self, settings_store: SettingsStore | None = None):
        super().__init__()
        self._voice_client: VoiceClient | None = None
        self._voice_text = ""
        self.settings_store = settings_store or SettingsStore()
        self.settings = self.settings_store.load()
        self._base_window_title = "VideoEditor"
        self._project_path: Path | None = None
        self._saved_project_fingerprint = None
        self._pause_display_threshold_fraction: float | None = None
        self._pause_rms_profile: np.ndarray | None = None
        # Тихие участки для показа уровня паузы: (начало, конец в с, длинная ли).
        self._pause_quiet_ranges: list[tuple[float, float, bool]] = []
        self.setWindowTitle(self._base_window_title)
        self._fit_startup_geometry()

        self.media_path: str | None = None
        self.media_duration_ms = 0.0
        self.cursor_ms = 0.0
        self.base_fragments: list[Fragment] = []
        self.layers = [_default_layer(i) for i in range(10)]
        self.current_class = 0
        # Глубина undo/redo не ограничена (см. history.py).
        self.history = History(self._capture_state, self._restore_state,
                               self._history_key, self._update_undo_actions)
        self.subtitles_hidden = False      # только вид: в проект и историю не входит
        self._smooth_cancelled = False
        self._burner: Burner | None = None
        self._subs_jobs: dict = {}
        self._subs_failed: set = set()
        self._subs_building = False
        self._replacement_provider: Callable[[dict], Any] | None = None
        self._replacement_provider = self._smoothing_provider
        self._audio_cache: tuple[np.ndarray, int] | None = None
        self._embedding_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.cluster_report: ClusterReport | None = None
        self.similar_group = None
        self.cluster_cursor = 0
        self.show_clusters = True
        self.visible_cluster_id: str | None = None
        self.groups_visible = True
        # Видимость модулей управляет и соответствующей панелью, и её
        # визуальными слоями на таймлайне. Внутренние настройки модулей сохраняются.
        self.view_modules_visible = {"Кластеры": True, "Паузы": True, "Уровни": True}
        self._last_pauses: list[PauseInterval] = []
        self._last_pause_markings: list[PauseMarking] = []
        self._export_worker: ExportWorker | None = None
        self._progress: QProgressDialog | None = None
        self._merge_after_export = False
        self._fragment_clipboard: dict | None = None
        self._last_mouse_ms: float | None = None
        self.show_pause_level = False
        self.show_level_display = False
        self._base_waveform: WaveformData | None = None
        self._cues: list[dict] = []          # субтитры во времени исходной последовательности
        self._cue_view: list[dict] = []      # они же во времени текущего уровня
        self.view_fragments: list[Fragment] = []   # вход текущего уровня
        self._anchors: list[list[dict]] = []       # привязки входов всех уровней
        self._view_signature = None
        self._derive_pieces = None
        self._syncing = False
        self._burned_pieces: set = set()
        self._lost_fragments = 0
        self._fragment_export = False
        self._export_cues: list[dict] = []
        self.subtitle_style = dict(DEFAULT_STYLE)
        self.style_dialog = None
        self._level_audio: dict[str, tuple[np.ndarray, int]] = {}
        self._source_peaks: dict[str, float] = {}
        self._fit_jobs: dict = {}
        self._mark_drag_history = False

        self.timeline = Timeline()
        central = QWidget(self); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(5, 5, 5, 5); root.setSpacing(4)

        # Строка выбора класса.
        class_row = QHBoxLayout()
        class_row.addWidget(QLabel("Класс (уровень):"))
        self.class_combo = QComboBox()
        for i in range(10): self.class_combo.addItem(f"Класс {i + 1}", i)
        self.class_name = QLineEdit("Класс 1"); self.class_name.setMaximumWidth(260)
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        self.class_name.editingFinished.connect(self._rename_class)
        class_row.addWidget(self.class_combo); class_row.addWidget(self.class_name)
        class_row.addStretch(1)
        root.addLayout(class_row)

        # Видео + волна в вертикальном разделителе.
        self.video_widget = VideoWidget()
        self.video_placeholder = QLabel("Видеодорожка отсутствует — открыт аудиофайл")
        self.video_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_placeholder.setStyleSheet("background:#151515; color:#aaaaaa; padding:4px")
        self.video_container = QWidget()
        video_layout = QVBoxLayout(self.video_container); video_layout.setContentsMargins(0, 0, 0, 0); video_layout.setSpacing(1)
        video_layout.addWidget(self.video_placeholder)
        video_layout.addWidget(self.video_widget, 1)
        self.timeline_widget = AnnotationTimelineWidget(self, self.timeline)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.transcript = TranscriptPanel(self)
        self.video_split = QSplitter(Qt.Orientation.Horizontal)
        self.video_split.addWidget(self.video_container)
        self.video_split.addWidget(self.transcript)
        self.video_split.setStretchFactor(0, 1)
        self.video_split.setSizes([900, 300])
        self.splitter.addWidget(self.video_split)
        self.splitter.addWidget(self.timeline_widget)
        self.splitter.setStretchFactor(0, 3); self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([self.settings.video_height, 230])
        root.addWidget(self.splitter, 1)

        self.engine = VideoEngine(self.video_widget, self.timeline, self)
        self.engine.positionChanged.connect(self._on_engine_position)
        self.engine.playingChanged.connect(self._on_playing_changed)
        self.engine.preparingChanged.connect(self._on_engine_preparing_changed)
        self.engine.errorOccurred.connect(self._on_engine_error)
        if self.engine.audio_init_error:
            QTimer.singleShot(0, lambda message=self.engine.audio_init_error: self._on_engine_error(message))
        self.timeline_widget.seekRequested.connect(self._on_seek_requested)
        self.timeline_widget.clickWhilePlaying.connect(self._on_click_while_playing)

        self.cursor_label = QLabel("позиция: --:--:--.--- | курсор: --:--:--.---")
        self.cursor_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cursor_label.setStyleSheet("font-family: Consolas, monospace; font-size: 15px; font-weight: bold; background:#efefef; color:#202020; padding:5px")
        root.addWidget(self.cursor_label)

        self._build_transport_controls(root)
        self._build_transition_controls(root)
        self.cluster_panel = ClustersPanel(self, self.settings.clusters_k)
        if self.cluster_panel is not None:
            self.cluster_panel.clusterRequested.connect(self.run_clustering)
            self.cluster_panel.previousRequested.connect(self.navigate_cluster)
            self.cluster_panel.markRequested.connect(self.mark_cluster)
            self.cluster_panel.displayToggled.connect(self._set_cluster_display)
            self.cluster_panel.set_embedding_available(False)
            root.addWidget(self.cluster_panel)
        self.pause_panel = PausesPanel(self, self.settings.pause_level_pct,
                                        self.settings.pause_keep_ms, self.settings.pause_mode,
                                        self.settings.pause_safety_margin_ms)
        if self.pause_panel is not None:
            self.pause_panel.markRequested.connect(self.mark_pauses)
            self.pause_panel.previousRequested.connect(self.navigate_pause)
            self.pause_panel.detectRequested.connect(self._pause_settings_changed)
            self.pause_panel.displayLevelToggled.connect(self._pause_level_display_changed)
            root.addWidget(self.pause_panel)
        self._build_fragment_panel(root)

        self.statusBar().showMessage("Файл не открыт: Файл → Открыть…")
        self._build_menu()
        self._set_file_enabled(False)
        self._update_undo_actions()
        if hasattr(self, "btn_paste_fragment"):
            self.btn_paste_fragment.setEnabled(bool(self._fragment_clipboard))
        self.api = EditorAPI(self)

        self.autosave_timer = QTimer(self); self.autosave_timer.setInterval(self.settings.autosave_interval_ms)
        self.autosave_timer.timeout.connect(self._autosave); self.autosave_timer.start()
        self.playhead_timer = QTimer(self); self.playhead_timer.setInterval(50)
        self.playhead_timer.timeout.connect(self._refresh_cursor_readout)
        self.playhead_timer.start()
        self.splitter.splitterMoved.connect(self._remember_splitter)

        if self.settings.reopen_last_file:
            startup_path = ""
            candidates = [self.settings.last_file, *self.settings.recent_files]
            for candidate in candidates:
                if candidate and Path(candidate).exists():
                    startup_path = str(Path(candidate).resolve())
                    break
            if startup_path:
                self.statusBar().showMessage(f"Загрузка: {Path(startup_path).name}…")
                # Сначала окно отрисовывается, затем волна считается в фоне.
                QTimer.singleShot(100, lambda path=startup_path: self._open_startup_file(path))

    def _open_startup_file(self, path: str):
        def prepare():
            try:
                WaveformData.from_file(path, max_points=150_000)  # заполняет кэш
            except Exception:
                pass  # ошибку покажет open_media

        worker = threading.Thread(target=prepare, daemon=True)
        worker.start()

        def finish():
            if worker.is_alive():
                QTimer.singleShot(50, finish)
            elif not self.media_path:  # пользователь мог уже открыть другой файл
                self.open_media(path, ask_prepare=False)

        finish()

    def _fit_startup_geometry(self):
        """Place the initial window fully inside the primary screen.

        Older Windows multi-monitor/DPI configurations can restore a Qt window
        with part of its frame outside the current desktop.  The application
        does not persist a window position, so use the current screen's
        available work area and center the window on every fresh start.
        """
        # Clear a stale maximized/full-screen state before applying a known
        # normal-window rectangle.
        if self.isMaximized() or self.isFullScreen():
            self.showNormal()

        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is None:
            self.resize(self.settings.window_width, self.settings.window_height)
            return

        area = screen.availableGeometry()
        # Leave a small margin for the native frame/taskbar and account for
        # logical (Qt) rather than physical pixels on high-DPI displays.
        max_width = max(320, int(area.width()) - 24)
        max_height = max(320, int(area.height()) - 32)
        width = min(max(900, int(self.settings.window_width)), max_width)
        height = min(max(650, int(self.settings.window_height)), max_height)

        # Keep a sensible minimum, but do not set a maximum size: a maximum
        # smaller than the available work area disables the native maximize
        # button on Windows/Qt. The window manager handles maximized geometry.
        self.setMinimumSize(min(900, max_width), min(600, max_height))
        self.setMaximumSize(16777215, 16777215)
        x = int(area.x()) + max(0, (int(area.width()) - width) // 2)
        y = int(area.y()) + max(0, (int(area.height()) - height) // 2)
        self.setGeometry(x, y, width, height)

    # --- UI build ----------------------------------------------------------
    def _build_transport_controls(self, root):
        row = QHBoxLayout()
        self.btn_start = QPushButton("⏮ В начало")
        self.btn_play = QPushButton("▶")
        self.btn_fragment = QPushButton("▶ Фрагмент")
        self.speed_combo = QComboBox()
        self.speed_combo.setMinimumContentsLength(6)
        self.speed_combo.setMinimumWidth(104)
        self.speed_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for value in SPEED_VALUES: self.speed_combo.addItem(f"{value:g}×", value)
        # Программа всегда стартует на 1×: это значение и показываем.
        self.settings.playback_speed = 1.0
        self.speed_combo.setCurrentIndex(self.speed_combo.findData(1.0))
        self.btn_start.clicked.connect(self.jump_to_start)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_fragment.clicked.connect(self.play_fragment)
        self.speed_combo.currentIndexChanged.connect(self._speed_changed)
        for w in (self.btn_start, self.btn_play, self.btn_fragment, QLabel("Скорость:"), self.speed_combo):
            row.addWidget(w)
        row.addStretch(1); root.addLayout(row)

    def _build_transition_controls(self, root):
        row = QHBoxLayout()
        self.btn_prev_fragment = QPushButton("← фрагмент")
        self.btn_start_fragment = QPushButton("◀ начало фрагм.")
        self.btn_end_fragment = QPushButton("конец фрагм. ▶")
        self.btn_next_fragment = QPushButton("фрагмент →")
        self.btn_add_mark = QPushButton("🏷 Отметить")
        self.btn_delete_selected = QPushButton("🗑 Пометить выбранные на удаление")
        self.btn_clear_marks = QPushButton("Убрать все фрагменты")
        self.btn_restore_all = QPushButton("Отменить все пометки на удаление")
        self.btn_prev_fragment.clicked.connect(lambda: self.navigate_fragment(-1))
        self.btn_next_fragment.clicked.connect(lambda: self.navigate_fragment(+1))
        self.btn_start_fragment.clicked.connect(self.jump_fragment_start)
        self.btn_end_fragment.clicked.connect(self.jump_fragment_end)
        self.btn_add_mark.clicked.connect(self.add_mark)
        self.btn_delete_selected.clicked.connect(self.delete_selected_fragments)
        self.btn_clear_marks.clicked.connect(self.clear_class_marks)
        self.btn_restore_all.clicked.connect(self.restore_all_deletions)
        for w in (self.btn_prev_fragment, self.btn_start_fragment, self.btn_end_fragment,
                  self.btn_next_fragment, self.btn_add_mark, self.btn_delete_selected,
                  self.btn_clear_marks, self.btn_restore_all):
            row.addWidget(w)
        root.addLayout(row)

    def _build_fragment_panel(self, root):
        group = QGroupBox("Фрагмент")
        layout = QHBoxLayout(group)
        self.fragment_info = OneLineElidedLabel("Нет фрагмента под курсором")
        self.btn_delete = QPushButton("Удалить")
        self.btn_restore = QPushButton("Вернуть")
        self.flag_selected = QCheckBox("Выбран")
        self.flag_pause = QCheckBox("pause")
        self.delete_mode = QComboBox()
        self.delete_mode.addItem("Вырезка", "cut")
        self.delete_mode.addItem("Ускорение", "accelerate")
        self.delete_mode.addItem("По движению", "motion")
        self.delete_mode.addItem("RIFE / оптический поток", "rife")
        self.duration_spin = QDoubleSpinBox(); self.duration_spin.setRange(30, 600000)
        self.duration_spin.setDecimals(0); self.duration_spin.setSuffix(" мс")
        self.duration_spin.setValue(self.settings.pause_keep_ms)
        self.btn_apply_duration = QPushButton("Изменить длительность")
        self.btn_source_duration = QPushButton("Исходная длительность")
        self.btn_replace_file = QPushButton("Замена фрагмента на файл…")
        self.btn_cut_fragment = QPushButton("Вырезать")
        self.btn_copy_fragment = QPushButton("Копировать")
        self.btn_paste_fragment = QPushButton("Вставить")
        for w in (self.fragment_info, self.btn_delete, self.btn_restore, self.flag_selected,
                  self.flag_pause, self.delete_mode, self.duration_spin, self.btn_apply_duration,
                  self.btn_source_duration, self.btn_replace_file, self.btn_cut_fragment,
                  self.btn_copy_fragment, self.btn_paste_fragment):
            layout.addWidget(w)
        self.btn_delete.clicked.connect(lambda: self.set_fragment_flags(deleted=True, delete_mode=str(self.delete_mode.currentData())))
        self.btn_restore.clicked.connect(lambda: self.set_fragment_flags(deleted=False))
        self.delete_mode.activated.connect(lambda _i: self.set_fragment_flags(deleted=True, delete_mode=str(self.delete_mode.currentData())))
        self.duration_spin.setKeyboardTracking(False)  # применять после Enter / стрелок
        self.duration_spin.valueChanged.connect(lambda _v: self.change_fragment_duration())
        self.flag_selected.toggled.connect(lambda v: self.set_fragment_flags(selected=v, _from_panel=True))
        self.flag_pause.toggled.connect(lambda v: self.set_fragment_flags(pause=v, _from_panel=True))
        self.btn_apply_duration.clicked.connect(self.change_fragment_duration)
        self.btn_source_duration.clicked.connect(self.restore_source_duration)
        self.btn_replace_file.clicked.connect(self._choose_replacement_file)
        self.btn_cut_fragment.clicked.connect(self.cut_fragment)
        self.btn_copy_fragment.clicked.connect(self.copy_fragment)
        self.btn_paste_fragment.clicked.connect(self.paste_fragment)
        self.duration_spin.setVisible(False); self.btn_source_duration.setVisible(False)
        root.addWidget(group)
        self.fragment_group = group

        self.level_panel = LevelPanel(self, self.settings.level_default_pct)
        if self.level_panel is not None:
            self.level_panel.applyRequested.connect(self.apply_fragment_level)
            self.level_panel.showChanged.connect(self._show_level_changed)
            self.level_panel.target.valueChanged.connect(lambda _v: self.timeline_widget.update())
            self.level_panel.recordRequested.connect(self.record_replace)
            root.addWidget(self.level_panel)

    def _build_menu(self):
        bar = self.menuBar()
        file_menu = bar.addMenu("Файл")
        self._action(file_menu, "Открыть…", self.open_dialog, "Ctrl+O", file_only=False)
        read_action = self._action(file_menu, "Прочитать текст из файла…",
                                   lambda: self.read_text_aloud(), file_only=False)
        self.recent_menu = file_menu.addMenu("Последние открытые файлы")
        self._refresh_recent_files_menu()
        self._action(file_menu, "Переоткрыть файл…", self.reopen_file)
        self._action(file_menu, "Объединить файлы…", self.merge_files, file_only=False)
        file_menu.addSeparator()
        self._action(file_menu, "Открыть проект…", self.open_project_dialog, "Ctrl+Shift+O", file_only=False)
        file_menu.addSeparator()
        self._action(file_menu, "Сохранить проект…", self.save_project_dialog, "Ctrl+S")
        save_fragment_action = self._action(file_menu, "Сохранить фрагмент как файл…",
                                            self.save_fragment_dialog)
        self._action(file_menu, "Сохранить метки…", self.save_marks_csv, "Ctrl+Shift+S")
        self._action(file_menu, "Импорт меток…", self.import_marks)
        file_menu.addSeparator()
        self.reopen_action = QAction("Открывать последний файл при запуске программы", self, checkable=True)
        self.reopen_action.setChecked(self.settings.reopen_last_file)
        self.reopen_action.toggled.connect(self._reopen_last_toggled)
        file_menu.addAction(self.reopen_action)
        file_menu.addSeparator()
        self._action(file_menu, "Выход", self.close, "Ctrl+Q", file_only=False)

        edit_menu = bar.addMenu("Правка")
        self.undo_action = self._action(edit_menu, "↶ Отменить", self.undo, "Ctrl+Z")
        self.redo_action = self._action(edit_menu, "↷ Вернуть", self.redo, "Ctrl+Y")
        self.redo_action.setShortcuts(["Ctrl+Y", "Ctrl+Shift+Z"])
        self._action(edit_menu, "✖ Снять все пометки класса", self.clear_class_marks)

        playback_menu = bar.addMenu("Воспроизведение")
        self._action(playback_menu, "В начало", self.jump_to_start)
        self._action(playback_menu, "Пуск / пауза", self.toggle_play, "Space")
        self._action(playback_menu, "Воспроизвести фрагмент", self.play_fragment)

        fragment_menu = bar.addMenu("Фрагмент")
        self.fragment_actions = {}
        self._action(fragment_menu, "Отметить начало файла", self.mark_file_start)
        self._action(fragment_menu, "Отметить конец файла", self.mark_file_end)
        fragment_menu.addSeparator()
        delete_mode_menu = fragment_menu.addMenu("Режим удаления")
        self.fragment_actions["delete"] = delete_mode_menu.menuAction()
        self.delete_mode_actions = {}
        for mode, spec in DELETE_MODES.items():
            action = self._action(
                delete_mode_menu, spec["title"],
                lambda checked=False, selected_mode=mode: self._menu_delete(selected_mode)
            )
            action.setCheckable(True)
            self.delete_mode_actions[mode] = action
        delete_mode_menu.addSeparator()
        self.menu_duration = QDoubleSpinBox()
        self.menu_duration.setRange(30, 600000)
        self.menu_duration.setDecimals(0); self.menu_duration.setSuffix(" мс")
        self._menu_duration_initial = self.menu_duration.value()
        apply_button = QPushButton("Применить")
        apply_button.clicked.connect(lambda: (fragment_menu.close(), self._menu_apply_duration()))
        self._add_menu_row(delete_mode_menu, "Длительность", self.menu_duration, apply_button)
        delete_mode_menu.aboutToShow.connect(self._prepare_menu_duration)
        self.fragment_actions["mark_delete"] = self._action(
            fragment_menu, "Пометить на удаление",
            lambda: self.set_fragment_flags(deleted=True, delete_mode="cut")
        )
        self.fragment_actions["restore"] = self._action(
            fragment_menu, "Вернуть", lambda: self.set_fragment_flags(deleted=False)
        )
        self.fragment_actions["replace_file"] = self._action(
            fragment_menu, "Заменить файлом…", self._choose_replacement_file
        )
        self.fragment_actions["record"] = self._action(
            fragment_menu, "Заменить записью…", self.record_replace
        )
        insert_speech_action = self._action(
            fragment_menu, "Вставить прочитанный текст…", lambda: self.insert_read_text()
        )
        self.fragment_actions["save"] = save_fragment_action
        fragment_menu.addAction(save_fragment_action)
        fragment_menu.addSeparator()
        self.fragment_actions["cut"] = self._action(
            fragment_menu, "Вырезать фрагмент", self.cut_fragment, "Ctrl+X"
        )
        self.fragment_actions["copy"] = self._action(
            fragment_menu, "Копировать фрагмент", self.copy_fragment, "Ctrl+C"
        )
        self.fragment_actions["paste"] = self._action(
            fragment_menu, "Вставить фрагмент", self.paste_fragment, "Ctrl+V"
        )

        embedding_menu = bar.addMenu("Эмбеддинг")
        self._action(embedding_menu, "Настройки / пересчёт эмбеддингов…", self.embedding_settings, file_only=False)

        subs_menu = bar.addMenu("Субтитры")
        self._action(subs_menu, "Добавить субтитр…", self.transcript.add)
        self._action(subs_menu, "Распознать речь", self.transcript.recognize)
        embed = QAction("Вшитые субтитры (копии видео)", self, checkable=True)
        embed.triggered.connect(self.set_subtitle_embed)
        subs_menu.addAction(embed)
        subs_menu.aboutToShow.connect(lambda: embed.setChecked(bool(self.subtitle_style.get("embed"))))
        self._action(subs_menu, "Впечатать в текущий фрагмент / убрать", self.toggle_fragment_subtitles)
        self._action(subs_menu, "Пересчитать", self.recompute_subtitles)
        self._action(subs_menu, "Настройка…", self.subtitle_settings)
        self._action(subs_menu, "Импорт SRT…", self.import_srt)
        self._action(subs_menu, "Экспорт SRT…", self.export_srt)

        voice_menu = bar.addMenu("Голос")
        self._action(voice_menu, "Настройка и обучение голоса…",
                     lambda: self.voice_settings(), file_only=False)
        voice_menu.addSeparator()
        voice_menu.addAction(read_action)
        voice_menu.addAction(insert_speech_action)

        settings_menu = bar.addMenu("Настройки")
        auto = QAction("Автовыбор режима для каждой паузы", self, checkable=True)
        auto.setChecked(self.settings.pause_auto_mode)
        auto.toggled.connect(self._set_pause_auto)
        settings_menu.addAction(auto)

        view_menu = bar.addMenu("Вид")
        subs_view = QAction("Субтитры", self, checkable=True, checked=True)
        subs_view.toggled.connect(lambda on: (self.transcript.setVisible(on),
                                              self.transcript.timer.start(100) if on else
                                              (self.transcript.timer.stop(), self.transcript.overlay.hide())))
        view_menu.addAction(subs_view)
        self.view_actions = {}
        for title, slot in (
            ("Кластеры", self.set_cluster_module_visibility),
            ("Паузы", self.set_pause_module_visibility),
            ("Уровни", self.set_level_module_visibility),
        ):
            action = QAction(title, self, checkable=True)
            action.setChecked(self.view_modules_visible[title])
            action.toggled.connect(slot)
            view_menu.addAction(action)
            self.view_actions[title] = action

    def _action(self, menu, text, slot, shortcut=None, file_only=True):
        act = QAction(text, self)
        if shortcut: act.setShortcut(shortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
        if file_only:
            self._file_actions.append(act) if hasattr(self, "_file_actions") else setattr(self, "_file_actions", [act])
        return act

    def _set_file_enabled(self, enabled: bool):
        for widget in (self.class_combo, self.class_name, self.btn_start, self.btn_play,
                       self.btn_fragment, self.speed_combo, self.btn_prev_fragment,
                       self.btn_start_fragment, self.btn_end_fragment, self.btn_next_fragment,
                       self.btn_add_mark, self.btn_delete_selected, self.btn_clear_marks,
                       self.btn_restore_all, self.fragment_group):
            widget.setEnabled(enabled)
        for panel in (self.cluster_panel, self.pause_panel, self.level_panel):
            if panel is not None: panel.setEnabled(enabled)
        for act in getattr(self, "_file_actions", []): act.setEnabled(enabled)
        if hasattr(self, "btn_paste_fragment"):
            self.btn_paste_fragment.setEnabled(bool(enabled and self._fragment_clipboard))
        if hasattr(self, "fragment_actions"):
            for name, action in self.fragment_actions.items():
                action.setEnabled(bool(enabled and (name == "paste" and self._fragment_clipboard)))
        if hasattr(self, "_last_panel_fragment_key"):
            self._sync_fragment_controls(self.get_fragment_info() if enabled else None)
        # Открытие, переключатель автозагрузки и выход остаются доступны.

    # --- project lifecycle -------------------------------------------------
    def _update_window_title(self):
        if self.media_path:
            self.setWindowTitle(f"{self._base_window_title} — {Path(self.media_path).name}")
        else:
            self.setWindowTitle(self._base_window_title)

    def open_dialog(self):
        start_dir = ""
        previous = self.settings.last_file
        if previous:
            previous_path = Path(previous).expanduser()
            if previous_path.exists():
                start_dir = str(previous_path.parent)
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть аудио / видео", start_dir,
            "Медиа (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.mp4 *.webm *.mov *.mkv *.avi);;Все файлы (*.*)")
        if path:
            self.open_media(path)

    def open_media(self, path: str, ask_prepare: bool = True):
        p = Path(path).expanduser().resolve()
        if not p.exists():
            QMessageBox.warning(self, "Открытие файла", f"Файл не найден:\n{p}"); return False
        try:
            kind = _infer_media_kind(str(p))
            temp_tl = Timeline()
            duration = temp_tl.probe_duration(str(p))
            if duration <= 0:
                wf = WaveformData.from_file(str(p))
                duration = wf.duration
            if duration <= 0 and kind == "image": duration = 1.0
            if duration <= 0:
                raise RuntimeError("Не удалось определить длительность файла. Проверьте FFmpeg/ffprobe.")

            # Автовосстановление последнего/недавно открытого файла не должно
            # запускать тяжёлую загрузку модели без явного выбора пользователя.
            # Для нового файла состояние флажка задаётся диалогом (по умолчанию OFF).
            calculate_embeddings = bool(self.settings.compute_embeddings_on_open) if ask_prepare else False
            if ask_prepare:
                prepare = PrepareFileDialog(self.settings, self)
                if prepare.exec() != QDialog.DialogCode.Accepted:
                    return False
                old_params = (self.settings.embedding_model, self.settings.embedding_layer,
                              self.settings.embedding_window_ms, self.settings.embedding_step_ms)
                try:
                    prepare.apply_to(self.settings)
                except Exception as exc:
                    QMessageBox.warning(self, "Подготовка файла", str(exc))
                    return False
                new_params = (self.settings.embedding_model, self.settings.embedding_layer,
                              self.settings.embedding_window_ms, self.settings.embedding_step_ms)
                if old_params != new_params:
                    self._embedding_cache = None
                    self.cluster_report = None
                    self.visible_cluster_id = None
                calculate_embeddings = self.settings.compute_embeddings_on_open

            if not self._save_before_switch():
                return False
            self.engine.stop()
            self.history.clear()
            self._project_path = None
            self._saved_project_fingerprint = None
            self.media_path = str(p)
            self._update_window_title()
            self.media_duration_ms = duration * 1000.0
            self.cursor_ms = 0.0
            self.base_fragments = [Fragment(str(p), 0.0, duration)]
            self._audio_cache = None; self._pause_display_threshold_fraction = None; self._pause_rms_profile = None; self._embedding_cache = None
            self._last_pauses = []; self._last_pause_markings = []
            self.cluster_report = None; self.similar_group = None; self.visible_cluster_id = None
            self._load_or_reset_project()
            self._saved_state_fingerprint = self._state_fingerprint()
            self._rebuild_engine_timeline()
            duration = self.timeline.visual_duration()
            wf = self._build_project_waveform()
            if wf.duration <= 0: wf.duration = duration
            self.timeline_widget.set_waveform(wf)
            self.timeline_widget.view_start = min(max(0.0, self.settings.last_zoom_start_ms / 1000.0), max(0.0, duration - 0.2))
            saved_end = max(self.timeline_widget.view_start + 0.2, self.settings.last_zoom_end_ms / 1000.0)
            self.timeline_widget.view_end = min(duration, saved_end) if duration > self.timeline_widget.view_start else duration
            has_video = any(Path(f.source).suffix.lower() in VIDEO_EXTENSIONS or
                            Path(f.source).suffix.lower() in IMAGE_EXTENSIONS
                            for f in self.base_fragments)
            self.video_placeholder.setVisible(not has_video)
            self.engine.show_frame_at_vis(0.0)
            self.set_cursor_ms(float(self._project_playhead_ms()), center=False)
            self._record_recent_file(str(p))
            cache_file = self._embedding_cache_path()
            self._set_embedding_available(cache_file.exists())
            self._set_file_enabled(True)
            self._hide_levels()
            self._update_undo_actions()
            self.mediaOpened.emit(str(p))
            self._update_fragment_panel()
            self._update_status()
            self.statusBar().showMessage(f"Открыт: {p.name}", 5000)
            if calculate_embeddings:
                self._calculate_embeddings_with_progress()
            return True
        except Exception as exc:
            self.media_path = None
            self._update_window_title()
            QMessageBox.critical(self, "Открытие файла", str(exc))
            self._set_file_enabled(False)
            return False

    def _record_recent_file(self, path: str):
        """Store the latest file and refresh the persistent recent-file menu."""
        canonical = str(Path(path).expanduser().resolve())
        key = canonical.casefold()
        recent = [canonical]
        for item in self.settings.recent_files:
            try:
                value = str(Path(item).expanduser().resolve())
            except Exception:
                continue
            if value.casefold() != key:
                recent.append(value)
        self.settings.last_file = canonical
        self.settings.recent_files = recent[:self.settings.recent_files_limit]
        self.settings_store.save(self.settings)
        self._refresh_recent_files_menu()

    def _refresh_recent_files_menu(self):
        menu = getattr(self, "recent_menu", None)
        if menu is None:
            return
        menu.clear()
        recent = list(self.settings.recent_files[:self.settings.recent_files_limit])
        if not recent:
            empty = QAction("(список пуст)", menu)
            empty.setEnabled(False)
            menu.addAction(empty)
            return
        for index, item in enumerate(recent):
            path = str(item)
            p = Path(path)
            exists = p.exists()
            display_name = p.name or path
            label = f"&{index + 1}  {display_name}"
            if not exists:
                label += "  (не найден)"
            action = QAction(label, menu)
            action.setToolTip(path)
            action.setStatusTip(path)
            action.setEnabled(exists)
            action.triggered.connect(
                lambda checked=False, selected=path: self._open_recent_file(selected)
            )
            menu.addAction(action)
        menu.addSeparator()
        clear_action = QAction("Очистить список", menu)
        clear_action.triggered.connect(self._clear_recent_files)
        menu.addAction(clear_action)

    def _open_recent_file(self, path: str):
        if not Path(path).exists():
            QMessageBox.warning(self, "Последние файлы", f"Файл не найден:\n{path}")
            self.settings.recent_files = [x for x in self.settings.recent_files
                                          if str(x).casefold() != str(path).casefold()]
            self.settings_store.save(self.settings)
            self._refresh_recent_files_menu()
            return False
        return self.open_media(path, ask_prepare=False)

    def _clear_recent_files(self):
        self.settings.recent_files = []
        # Последний открытый путь сохраняется как отдельная настройка автозапуска.
        self.settings_store.save(self.settings)
        self._refresh_recent_files_menu()

    def _load_or_reset_project(self):
        assert self.media_path
        path = project_state_path(self.media_path)
        self._load_subtitles({})
        if not path.exists():
            self.layers = [_default_layer(i) for i in range(10)]
            self.current_class = 0
            self.settings.last_position_ms = 0.0
            self.settings.last_zoom_start_ms = 0.0
            self.settings.last_zoom_end_ms = min(10000.0, self.media_duration_ms)
            self._sync_class_header()
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            sig = raw.get("source", {})
            now = _file_signature(self.media_path)
            if sig.get("size") != now["size"] or sig.get("mtime_ns") != now["mtime_ns"]:
                backup = path.with_name(path.stem + f".source_changed_{int(time.time())}.json")
                shutil.copy2(path, backup)
                self.layers = [_default_layer(i) for i in range(10)]
                self.current_class = 0
                self.settings.last_position_ms = 0.0
                self.settings.last_zoom_start_ms = 0.0
                self.settings.last_zoom_end_ms = min(10000.0, self.media_duration_ms)
                self.statusBar().showMessage("Исходный файл изменился: разметка сброшена, копия сохранена.", 8000)
                self._sync_class_header()
                return
            # Восстанавливаем монтажную последовательность (в том числе вставки).
            if "base_fragments" in raw:
                saved_base = raw.get("base_fragments") or []
                restored = [self._fragment_from_json(x) for x in saved_base if isinstance(x, dict)]
                missing = [f.source for f in restored if not Path(f.source).exists()]
                missing += [f.playback_source for f in restored if f.playback_source and not Path(f.playback_source).exists()]
                missing += [f.audio_source for f in restored if f.audio_source and not Path(f.audio_source).exists()]
                for class_item in raw.get("classes") or []:
                    for fragment_meta in (class_item.get("fragments") or {}).values():
                        level_path = fragment_meta.get("level_audio_path") if isinstance(fragment_meta, dict) else None
                        if level_path and not Path(level_path).exists():
                            missing.append(level_path)
                if missing:
                    raise RuntimeError("Не найдены файлы из монтажной последовательности: " + ", ".join(dict.fromkeys(missing)))
                self.base_fragments = restored
                self.media_duration_ms = self._base_duration() * 1000.0
            self._load_subtitles(raw)
            imported = raw.get("classes") or []
            layers = []
            for i in range(10):
                item = imported[i] if i < len(imported) and isinstance(imported[i], dict) else _default_layer(i)
                marks = sorted(float(x) for x in item.get("marks_ms", []))
                marks = [max(0.0, x if i else min(self.media_duration_ms, x)) for x in marks]
                meta = {str(k): _copy_meta(v) for k, v in (item.get("fragments") or {}).items()}
                clean = {"name": str(item.get("name") or f"Класс {i+1}"),
                         "marks_ms": marks,
                         "fragments": meta}
                self._restore_anchor(clean, item, i, marks)
                layers.append(clean)
                self._reconcile_layer(clean, marks, meta)
            self.layers = layers
            self.current_class = max(0, min(9, int(raw.get("current_class", 0))))
            self.settings.last_position_ms = float(raw.get("playhead_ms", 0.0))
            self.settings.last_zoom_start_ms = float(raw.get("zoom_start_ms", 0.0))
            self.settings.last_zoom_end_ms = float(raw.get("zoom_end_ms", self.settings.last_zoom_end_ms))
        except Exception:
            # Повреждённую разметку не заменяем автоматически; оставляем файл backup.
            backup = path.with_suffix(path.suffix + ".bad")
            try: shutil.copy2(path, backup)
            except Exception: pass
            self.layers = [_default_layer(i) for i in range(10)]
            self.current_class = 0

        self._sync_class_header()

    def _restore_anchor(self, layer: dict, saved: dict, index: int, marks: list):
        if not index:
            return
        if saved.get("anchor"):
            layer["anchor"] = [dict(e) for e in saved["anchor"]]
        elif marks:     # проект без уровней: метки этого класса заданы по исходнику
            layer["anchor"] = levels.from_pieces(self.base_fragments)

    def _sync_class_header(self):
        self.class_combo.blockSignals(True)
        self.class_combo.setCurrentIndex(self.current_class)
        for i, layer in enumerate(self.layers):
            self.class_combo.setItemText(i, layer["name"])
        self.class_combo.blockSignals(False)
        self.class_name.setText(self.layers[self.current_class]["name"])

    def _build_project_waveform(self) -> WaveformData:
        """Склеить огибающие всех исходников в порядке входа текущего уровня."""
        if not self.view_fragments:
            return WaveformData(np.zeros(100, dtype=np.float32), 0.0)
        cache: dict[str, WaveformData] = {}
        parts: list[np.ndarray] = []
        total_duration = sum(f.duration for f in self.view_fragments)
        for fragment in self.view_fragments:
            if fragment.source not in cache:
                cache[fragment.source] = WaveformData.from_file(fragment.source, max_points=150_000)
            wf = cache[fragment.source]
            source_duration = wf.duration
            if source_duration <= 0 or wf.samples.size == 0:
                count = max(8, int(round(12000 * fragment.duration / max(total_duration, 1e-6))))
                part = np.zeros(count, dtype=np.float32)
            else:
                lo = int(np.floor(max(0.0, fragment.start) / source_duration * len(wf.samples)))
                hi = int(np.ceil(min(source_duration, fragment.end) / source_duration * len(wf.samples)))
                lo = min(max(0, lo), len(wf.samples) - 1)
                hi = min(max(lo + 1, hi), len(wf.samples))
                part = np.asarray(wf.samples[lo:hi], dtype=np.float32)
                if fragment.duration < source_duration * 0.001 or not len(part):
                    part = np.zeros(8, dtype=np.float32)
            parts.append(part)
        samples = np.concatenate(parts) if parts else np.zeros(100, dtype=np.float32)
        if len(samples) > 200_000:
            hop = int(np.ceil(len(samples) / 200_000))
            n = int(np.ceil(len(samples) / hop))
            samples = np.pad(samples, (0, n * hop - len(samples))).reshape(n, hop).max(axis=1)
        return WaveformData(samples.astype(np.float32), total_duration)

    def _sync_waveform_duration(self):
        """Keep the waveform time scale aligned with the rebuilt playback timeline."""
        waveform = getattr(self.timeline_widget, "waveform", None)
        duration = float(self.timeline.visual_duration())
        if waveform is not None and duration > 0:
            waveform.duration = duration
            self.timeline_widget.update()

    def _project_playhead_ms(self) -> float:
        return max(0.0, min(self.media_duration_ms, float(self.settings.last_position_ms)))

    def close_media(self):
        if self.media_path:
            self.save_annotations()
        self.engine.stop()
        self.history.clear()
        self.timeline.clear(); self.timeline_widget.set_waveform(None)
        self.media_path = None; self.media_duration_ms = 0.0; self.cursor_ms = 0.0
        self._project_path = None; self._saved_project_fingerprint = None
        self._update_window_title()
        self.base_fragments.clear(); self._audio_cache = None; self._pause_display_threshold_fraction = None; self._pause_rms_profile = None; self._embedding_cache = None
        self._last_pauses = []; self._last_pause_markings = []
        self._set_file_enabled(False)
        self.cursor_label.setText("позиция: --:--:--.--- | курсор: --:--:--.---")
        self.fragment_info.setText("Нет фрагмента под курсором")
        self.statusBar().showMessage("Файл не открыт")
        self.mediaClosed.emit()

    def reopen_file(self):
        if not self.media_path: return
        path = self.media_path
        self.save_annotations()
        state = project_state_path(path)
        if state.exists():
            backup = state.with_suffix(state.suffix + f".reopen_{int(time.time())}.bak")
            shutil.copy2(state, backup)
            state.unlink()
        # Отвязываем текущий проект до open_media: иначе _save_before_switch()
        # повторно запишет только что удалённую sidecar-разметку.
        self.engine.stop()
        self.media_path = None
        self.layers = [_default_layer(i) for i in range(10)]
        self.base_fragments = []
        self.current_class = 0; self.settings.last_position_ms = 0.0
        self.history.clear()
        self.open_media(path, ask_prepare=True)

    def _state_fingerprint(self):
        if not self.media_path:
            return None
        # Служебные поля уровней (привязки, отпечатки) — не правки пользователя.
        classes = [{"name": layer["name"], "marks": layer["marks_ms"],
                    "fragments": {k: {n: v for n, v in m.items() if n not in ("level_key", "smooth_key")}
                                  for k, m in layer["fragments"].items() if m != _default_meta()}}
                   for layer in self.layers]
        payload = {
            "classes": classes, "subtitles": self._cues,
            "subtitle_style": self.subtitle_style,
            "base_fragments": [self._fragment_to_json(f) for f in self.base_fragments],
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

    def _project_fingerprint(self):
        if not self.media_path:
            return None
        payload = self._state_dict()
        payload["settings"] = self._project_settings_dict()
        payload["cluster_report"] = self._project_cluster_to_dict(self.cluster_report)
        payload["visible_cluster_id"] = self.visible_cluster_id
        payload["show_clusters"] = self.show_clusters
        payload["show_pause_level"] = False
        payload["view_modules_visible"] = dict(self.view_modules_visible)
        try:
            cache = self._embedding_cache_path()
            st = cache.stat() if cache.exists() else None
            payload["embedding_cache_signature"] = ([st.st_size, st.st_mtime_ns] if st else None)
        except Exception:
            payload["embedding_cache_signature"] = None
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

    def _save_before_switch(self):
        if not self.media_path:
            return True
        current = self._state_fingerprint()
        if self._saved_state_fingerprint is None:
            self._saved_state_fingerprint = current
        if current == self._saved_state_fingerprint:
            if self._project_path is not None:
                project_fp = self._project_fingerprint()
                if project_fp != self._saved_project_fingerprint:
                    self._write_project_archive(self._project_path)
                    self._saved_project_fingerprint = project_fp
            return True

        box = QMessageBox(self)
        box.setWindowTitle("Несохранённые изменения")
        box.setText("В текущем файле есть изменения. Что сохранить?")
        markup_button = box.addButton("Только разметку всех классов", QMessageBox.ButtonRole.AcceptRole)
        video_button = box.addButton("Разметку и готовое видео", QMessageBox.ButtonRole.YesRole)
        discard_button = box.addButton("Не сохранять", QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(markup_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel_button:
            return False
        if clicked is discard_button:
            return True
        try:
            self.save_annotations()
            if self._project_path is not None:
                self._write_project_archive(self._project_path)
                self._saved_project_fingerprint = self._project_fingerprint()
            if clicked is video_button:
                if not self._choose_export():
                    return False
            self._saved_state_fingerprint = self._state_fingerprint()
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Сохранение", str(exc))
            return False

    def _reopen_last_toggled(self, checked: bool):
        self.settings.reopen_last_file = bool(checked)
        self.settings_store.save(self.settings)

    # --- annotations model -------------------------------------------------
    def _reconcile_layer(self, layer: dict, old_marks: list[float], old_meta: dict):
        """Сохраняет флаги при разбиении/слиянии соседних фрагментов."""
        new_meta = {}
        marks = sorted(float(x) for x in layer.get("marks_ms", []))
        for a, b in zip(marks[:-1], marks[1:]):
            key = _fragment_key(a, b)
            if key in old_meta:
                new_meta[key] = _copy_meta(old_meta[key]); continue
            covering, e_of = [], {}
            for (s, e), meta in self._unpack_meta(old_meta).items():
                if s <= a + 0.01 and e >= b - 0.01:
                    covering.append((s, meta)); e_of[s] = e
            if covering:
                s, meta = covering[0]
                new_meta[key] = _copy_meta(meta)
                self._slice_meta(new_meta[key], (a - s) / (e_of[s] - s), (b - s) / (e_of[s] - s))
                if meta.get("level_audio_path"):
                    new_meta[key]["level_offset_ms"] = float(meta.get("level_offset_ms") or 0.0) + a - s
            else:
                overlapping = [m for (s, e), m in self._unpack_meta(old_meta).items() if e > a and s < b]
                if overlapping:
                    merged = _default_meta()
                    merged["selected"] = any(x.get("selected") for x in overlapping)
                    merged["pause"] = any(x.get("pause") for x in overlapping)
                    modes = [x.get("delete_mode") for x in overlapping if x.get("delete_mode")]
                    merged["delete_mode"] = "cut" if "cut" in modes else next((x for x in modes if x in SMOOTH_MODES), "accelerate" if modes else None)
                    gains = [float(x.get("gain_db", 0.0)) for x in overlapping]
                    merged["gain_db"] = float(np.mean(gains)) if gains else 0.0
                    new_meta[key] = merged
                else:
                    new_meta[key] = _default_meta()
        layer["fragments"] = new_meta

    @staticmethod
    def _slice_meta(meta: dict, q0: float, q1: float):
        """Оставить фрагменту долю [q0, q1] того, что было назначено целому."""
        q0, q1 = max(0.0, q0), min(1.0, q1)
        if q1 - q0 > 0.999999:
            return
        for source, start, end in (("audio_source", "audio_start", "audio_end"),
                                   ("replacement_path", "replacement_start", "replacement_end")):
            if meta.get(source) and meta.get(end) is not None and not meta.get("smooth_replacement"):
                lo, hi = float(meta.get(start) or 0.0), float(meta[end])
                meta[start], meta[end] = lo + q0 * (hi - lo), lo + q1 * (hi - lo)
        if meta.get("target_duration_ms"):
            meta["target_duration_ms"] = float(meta["target_duration_ms"]) * (q1 - q0)

    @staticmethod
    def _unpack_meta(meta: dict) -> dict[tuple[float, float], dict]:
        out = {}
        for key, value in (meta or {}).items():
            try:
                a, b = key.split(":", 1)
                out[(float(a), float(b))] = value
            except Exception:
                continue
        return out

    def _sync_marks_to_timeline(self):
        self.timeline.markers = [Marker(m / 1000.0, "", "#F0C33C")
                                 for m in self.layers[self.current_class]["marks_ms"]]
        self.timeline_widget.update()

    # --- повторные изменения: действует последнее ---------------------------
    @staticmethod
    def _supersede(meta: dict, new: str):
        """Убрать прежнюю обработку фрагмента, несовместимую с новой.

        new: "audio" | "picture" — замена материалом, "level" — громкость,
        "squeeze" — ускорение или переход. «Вырезка» ничего не стирает:
        «Вернуть» показывает фрагмент таким, каким он был.
        """
        def drop_transition():
            if meta.get("smooth_replacement"):
                meta.update(replacement_path=None, replacement_kind="", replacement_start=0.0,
                            replacement_end=None, audio_source=None, audio_start=0.0,
                            audio_end=None, smooth_replacement=False, smooth_key=None)
            meta.pop("smooth_dirty", None)
        if new in ("audio", "picture", "level"):
            meta["delete_mode"] = None; meta["target_duration_ms"] = None
            drop_transition()
        if new in ("audio", "squeeze"):
            meta.update(level_audio_path=None, level_pct=None, level_offset_ms=0.0,
                        level_key=None, gain_db=0.0)
        if new == "squeeze":
            meta.pop("fit", None)
            if not meta.get("smooth_replacement"):
                meta.update(replacement_path=None, replacement_kind="",
                            replacement_start=0.0, replacement_end=None)
            meta.update(audio_source=None, audio_start=0.0, audio_end=None)

    def _reject_operation(self, message: str):
        QTimer.singleShot(0, lambda: QMessageBox.warning(self, "Замена фрагмента", message))

    # --- вшитые субтитры ---------------------------------------------------
    def _burn(self) -> Burner:
        if self._burner is None:
            self._burner = Burner(Path(CACHE_DIR) / "burned")
        return self._burner

    def _is_picture(self, path: str) -> bool:
        return Path(path).suffix.lower() in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS

    def _burn_piece(self, f, base, base_a: float, a: float, b: float, all_cues: list, embed: bool):
        """Подменить картинку куска копией с надписями (звук не трогается)."""
        if f.playback_source:                     # уже заменён: копия только этого куска
            media, start = f.playback_source, float(f.playback_start or 0.0)
            end = float(f.playback_end or (start + (b - a) / 1000.0))
            va, vb, offset = a, b, 0.0
        else:                                     # копия всего базового фрагмента
            media, start, end = base.source, base.start, base.end
            va, vb, offset = base_a, base_a + base.duration * 1000.0, f.start - base.start
        if not self._is_picture(media): return
        if not embed:
            va, vb, start, offset = a, b, f.start if not f.playback_source else start, 0.0
            if not f.playback_source: end = f.end
        k = (end - start) * 1000.0 / max(vb - va, 1e-9)
        cues = [{"start_ms": (max(c["start_ms"], va) - va) * k, "end_ms": (min(c["end_ms"], vb) - va) * k,
                 "text": c["text"]} for c in all_cues if c["start_ms"] < vb and c["end_ms"] > va]
        made = self._burn().job(media, start, end, cues, self.subtitle_style)
        if not made: return
        output, job = made
        if not Path(output).exists():
            if output not in self._subs_failed:
                self._subs_jobs[output] = job
            return
        length = (f.end - f.start) if not f.playback_source else end - start
        f.playback_source, f.replacement_kind = output, "video"
        f.playback_start, f.playback_end = offset, offset + length

    def _smoothing_provider(self, payload: dict):
        """Встроенный поставщик замены: переход на место паузы."""
        a, b = float(payload["start_ms"]), float(payload["end_ms"])
        meta = self._get_meta(int(payload["class_index"]), a, b)
        ends = []
        for t in (a, b):
            acc = 0.0
            sequence = self._derive_pieces or self.view_fragments
            for base in sequence:
                length = base.duration * 1000.0
                if t < acc + length or base is sequence[-1]:
                    break
                acc += length
            if not self._is_picture(base.source): return None
            ends.append((base.source, base.start + min((t - acc) / 1000.0, base.duration)))
        size = self._burn().size(ends[0][0])
        if not size or self._smooth_cancelled: return None
        method = "rife" if meta["delete_mode"] == "rife" else "motion"
        target = float(meta.get("target_duration_ms") or self._target_duration_for(meta)) / 1000.0
        dialog = QProgressDialog("Строю переход вместо паузы…", "Отмена", 0, 0, self)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal); dialog.setMinimumDuration(0)
        dialog.show()

        def cancelled():
            if dialog.wasCanceled():          # отменяет и остальные паузы этой операции
                self._smooth_cancelled = True
                QTimer.singleShot(0, lambda: setattr(self, "_smooth_cancelled", False))
            return self._smooth_cancelled
        try:
            with _busy_cursor():
                path = smoother.make(Path(CACHE_DIR) / "smooth", method, *ends, target, size, cancelled)
            return {"path": path, "kind": "video"}
        except Exception as exc:
            if not self._smooth_cancelled:
                self._reject_operation(f"Переход не построен, картинка только ускорена.\n\n{exc}")
            return None
        finally:
            dialog.close()

    def _rebuild_missing_transitions(self):
        for li, layer in ((self.current_class, self.layers[self.current_class]),):
            for (a, b), meta in list(self._unpack_meta(layer["fragments"]).items()):
                path = meta.get("replacement_path")
                if meta.get("delete_mode") in SMOOTH_MODES and not (path and Path(path).exists()):
                    self._request_smoothing_replacement({"class_index": li, "start_ms": a, "end_ms": b})

    def _build_subtitle_clips(self):
        if self._subs_building or not self._subs_jobs: return
        self._subs_building = True
        jobs, self._subs_jobs = dict(self._subs_jobs), {}
        dialog = QProgressDialog("Готовлю видеофрагменты…", "Отмена", 0, len(jobs), self)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal); dialog.setMinimumDuration(0)
        dialog.show()
        errors = ""
        try:
            with _busy_cursor():
                for i, (output, job) in enumerate(jobs.items()):
                    dialog.setValue(i)
                    try:
                        self._burn().build(output, job, dialog.wasCanceled)
                    except Exception as exc:
                        errors = str(exc); self._subs_failed.add(output)
        finally:
            dialog.close(); self._subs_building = False
        self._rebuild_engine_timeline()
        self._refresh_frame()
        if errors:
            QMessageBox.warning(self, "Видеофрагменты", "Не всё создано. Повторить: «Субтитры → Пересчитать».\n\n" + errors)

    def set_subtitle_embed(self, on: bool):
        if not self.media_path or bool(self.subtitle_style.get("embed")) == on: return
        with self.history.record("Вшитые субтитры"):
            self.subtitle_style["embed"] = on
        self._subs_failed.clear(); self._rebuild_engine_timeline(); self._refresh_frame(); self._autosave()

    def recompute_subtitles(self):
        self._rebuild_missing_transitions()
        self._subs_failed.clear(); self._rebuild_engine_timeline(); self._refresh_frame()

    def toggle_fragment_subtitles(self):
        info = self.get_fragment_info()
        if not info: return
        with self.history.record("Субтитры в фрагменте"):
            meta = self._get_meta(self.current_class, info["start_ms"], info["end_ms"])
            meta["burn_subtitles"] = not meta.get("burn_subtitles")
        self._subs_failed.clear(); self._rebuild_engine_timeline(); self._refresh_frame(); self._autosave()

    def frame_size(self):
        return self._burn().size(self.media_path) if self.media_path else None

    def _refresh_frame(self):
        """Перечитать кадр под курсором: после смены копий плеер сам этого не делает."""
        if self.media_path:
            self.set_cursor_ms(self.cursor_ms)
            self.timeline_widget.update()

    def frame_rect(self) -> QRect:
        """Глобальный прямоугольник самого кадра, без чёрных полей."""
        video = self.video_widget
        area = QRect(video.mapToGlobal(QPoint(0, 0)), video.size())
        size = self.frame_size()
        if not size: return area
        k = min(area.width() / size[0], area.height() / size[1])
        rect = QRect(0, 0, round(size[0] * k), round(size[1] * k))
        rect.moveCenter(area.center())
        return rect

    def set_subtitles_hidden(self, hidden: bool):
        """Убрать субтитры с экрана, ничего не удаляя."""
        self.subtitles_hidden = bool(hidden)
        if hidden:
            self.transcript.overlay.hide()
        self._rebuild_engine_timeline()
        self._refresh_frame()

    def overlay_needed(self) -> bool:
        if self.subtitles_hidden: return False
        info = self.get_fragment_info()
        return not (self.subtitle_style.get("embed") or (info and info["meta"].get("burn_subtitles")))

    # --- subtitles ---------------------------------------------------------
    def set_subtitles(self, cues: list[dict], label: str):
        with self.history.record(label):
            self.subtitles = sorted(cues, key=lambda c: c["start_ms"])
        self._rebuild_engine_timeline()
        self._refresh_frame()
        self._autosave()

    def _load_subtitles(self, state: dict):
        self._cues = [dict(c) for c in state.get("subtitles") or []]
        self.subtitle_style = {**DEFAULT_STYLE, **(state.get("subtitle_style") or {})}

    def subtitle_settings(self):
        if not self.media_path: return
        old = dict(self.subtitle_style)
        with self.history.record("Настройка субтитров"):
            self.style_dialog = StyleDialog(self)
            if not self.style_dialog.exec():
                self.subtitle_style.update(old)
            self.style_dialog = None
        self._rebuild_engine_timeline()
        self._refresh_frame()
        self._autosave()

    def import_srt(self):
        if not self.media_path: return
        path, _ = QFileDialog.getOpenFileName(self, "Импорт SRT", "", "Субтитры (*.srt)")
        if not path: return
        try:
            raw = Path(path).read_bytes()
            try: text = raw.decode("utf-8-sig")
            except UnicodeDecodeError: text = raw.decode("cp1251")
            cues = parse_srt(text)
            if not cues: raise RuntimeError("В файле нет субтитров")
            self.set_subtitles(cues, "Импорт SRT")
        except Exception as exc:
            QMessageBox.warning(self, "Импорт SRT", str(exc))

    def _output_cues(self) -> list[dict]:
        """Фразы в шкале готового файла; целиком вырезанные пропускаются."""
        out = []
        for c in self.subtitles:
            a = self._visual_to_output_ms(c["start_ms"])
            b = self._visual_to_output_ms(min(c["end_ms"], self.media_duration_ms - 1))
            if b - a >= 50:
                out.append({"start_ms": a, "end_ms": b, "text": c["text"]})
        return out

    def export_srt(self):
        if not self.media_path: return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт SRT (по времени результата)", "", "Субтитры (*.srt)")
        if path:
            try:
                with self._final_view():
                    text = to_srt(self._output_cues())
                Path(path).write_text(text, encoding="utf-8")
            except (OSError, RuntimeError) as exc: QMessageBox.warning(self, "Экспорт SRT", str(exc))

    # --- undo / redo -------------------------------------------------------
    def _capture_state(self) -> dict:
        return {"classes": self.layers, "current_class": self.current_class,
                "base_fragments": self.base_fragments,
                "cluster_report": self.cluster_report,
                "visible_cluster_id": self.visible_cluster_id,
                "similar_group": self.similar_group,
                "subtitles": self._cues, "subtitle_style": self.subtitle_style}

    def _history_key(self, state: dict) -> str:
        """Только то, изменение чего считается операцией."""
        default = _default_meta()
        classes = [{"name": layer["name"], "marks": layer["marks_ms"],
                    # Пустые metadata создаются простым чтением — это не правка.
                    "fragments": {k: v for k, v in layer["fragments"].items() if v != default}}
                   for layer in state["classes"]]
        return json.dumps([classes, [self._fragment_to_json(f) for f in state["base_fragments"]],
                           repr(state["cluster_report"]), repr(state["similar_group"]),
                           state["subtitles"], state["subtitle_style"]],
                          ensure_ascii=False, sort_keys=True, default=str)

    def _restore_state(self, state: dict):
        sequence_changed = ([self._fragment_to_json(f) for f in state["base_fragments"]] !=
                            [self._fragment_to_json(f) for f in self.base_fragments])
        self.layers = state["classes"]; self.current_class = state["current_class"]
        self.base_fragments = state["base_fragments"]
        self.cluster_report = state["cluster_report"]
        self.visible_cluster_id = state["visible_cluster_id"]
        self.similar_group = state["similar_group"]
        self._load_subtitles(state)
        self.timeline.highlights = [h for h in self.timeline.highlights if h.label != "similar"]
        if self.similar_group:
            for p in self.similar_group.pieces:
                self.timeline.add_highlight(p.start_ms / 1000.0, p.end_ms / 1000.0,
                                            self.similar_group.color, False, "similar")
        if self.cluster_panel:
            report = self.cluster_report
            self.cluster_panel.set_report(f"Кластеров: {len(report.clusters)}" if report else "")
        self._sync_class_header()
        self._rebuild_engine_timeline()
        if sequence_changed:
            self._audio_cache = None; self._pause_display_threshold_fraction = None; self._embedding_cache = None
            self.timeline_widget.set_waveform(self._build_project_waveform())
            self.video_placeholder.setVisible(not any(
                Path(f.source).suffix.lower() in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
                for f in self.base_fragments))
            self.set_cursor_ms(self.cursor_ms)
        self.timeline_widget.update()
        self._update_fragment_panel(); self._update_status()

    def undo(self):
        self.end_mark_drag()
        label = self.history.undo()
        if label:
            self._refresh_frame()
            self._autosave()
            self.statusBar().showMessage(f"Отменено: {label}", 3000)

    def redo(self):
        self.end_mark_drag()
        label = self.history.redo()
        if label:
            self._refresh_frame()
            self._autosave()
            self.statusBar().showMessage(f"Возвращено: {label}", 3000)

    def _update_undo_actions(self):
        if not hasattr(self, "undo_action"):
            return
        for action, title, label in ((self.undo_action, "↶ Отменить", self.history.undo_label),
                                     (self.redo_action, "↷ Вернуть", self.history.redo_label)):
            action.setText(f"{title}: {label}" if label else title)
            action.setEnabled(label is not None)

    def _on_class_changed(self, index: int):
        if index < 0 or index >= 10: return
        if not self.media_path:
            self.current_class = index
            self.class_name.setText(self.layers[index]["name"])
            return
        self.end_mark_drag()
        self.engine.pause()
        at = self._to_base(self.cursor_ms)
        before = self._view_signature
        self.current_class = index
        self.class_name.setText(self.layers[index]["name"])
        self._rebuild_engine_timeline()
        if before != self._view_signature:      # другой материал: прежний анализ не годится
            self.cluster_report = None; self.similar_group = None; self.visible_cluster_id = None
            self._last_pauses = []; self._last_pause_markings = []
            self.timeline.highlights = [h for h in self.timeline.highlights if h.label != "similar"]
            if self.cluster_panel: self.cluster_panel.set_report("")
            self._hide_levels()
            self._set_embedding_available(self._embedding_cache_path().exists())
        view, base = self._anchors[self.current_class], self._anchors[0]
        self.set_cursor_ms(levels.move_point(base, view, at))
        self._update_fragment_panel(); self._update_status()
        marks = self.layers[self.current_class]["marks_ms"]
        with self.history.record("Укладка замен"):
            self._ask_fits(list(zip(marks, marks[1:])), adopt=False)
            self._rebuild_engine_timeline()

    @undoable("Переименовать класс")
    def _rename_class(self):
        text = self.class_name.text().strip()
        if not text: text = f"Класс {self.current_class + 1}"
        self.layers[self.current_class]["name"] = text
        self.class_combo.setItemText(self.current_class, text)
        self.class_name.setText(text)
        self._autosave()

    @undoable("Добавить метку")
    def add_mark(self):
        if not self.media_path: return
        marks = self.layers[self.current_class]["marks_ms"]
        t = self.cursor_ms
        eps = self.settings.mark_deduplicate_ms
        if any(abs(m - t) < eps for m in marks):
            self.statusBar().showMessage("Рядом уже есть метка (минимальный интервал 20 мс).", 3000); return
        layer = self.layers[self.current_class]
        old_marks = list(layer["marks_ms"]); old_meta = copy.deepcopy(layer["fragments"])
        layer["marks_ms"].append(float(t)); layer["marks_ms"].sort()
        layer["marks_ms"] = [m for m in layer["marks_ms"] if 0 <= m <= self.media_duration_ms]
        self._reconcile_layer(layer, old_marks, old_meta)
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()

    @undoable("Отметить начало файла")
    def mark_file_start(self):
        """Метка в нуле: участок до первой метки становится фрагментом."""
        self._add_file_edge_mark(0.0, "Начало файла")

    @undoable("Отметить конец файла")
    def mark_file_end(self):
        """Метка в конце: участок после последней метки становится фрагментом."""
        # Округление вниз: разметка пауз и кластеров округляет метки до 0,01 мс,
        # и конец не должен при этом выйти за длительность файла.
        self._add_file_edge_mark(math.floor(self.media_duration_ms * 100.0) / 100.0, "Конец файла")

    def _add_file_edge_mark(self, t: float, title: str):
        if not self.media_path: return
        layer = self.layers[self.current_class]
        eps = self.settings.mark_deduplicate_ms
        if any(abs(m - t) < eps for m in layer["marks_ms"]):
            self.statusBar().showMessage(f"{title} уже отмечено.", 3000); return
        old_marks = list(layer["marks_ms"]); old_meta = copy.deepcopy(layer["fragments"])
        layer["marks_ms"] = sorted(layer["marks_ms"] + [float(t)])
        self._reconcile_layer(layer, old_marks, old_meta)
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()
        self.statusBar().showMessage(f"{title} отмечено.", 3000)

    @undoable("Выделить фрагмент мышью")
    def create_fragment_from_selection(self, start_ms: float, end_ms: float) -> bool:
        """Create a fragment by adding the two mouse-selection boundaries.

        Existing marks are retained. The timeline widget already clamps the
        moving endpoint to the first mark crossed, so a drag cannot silently
        pass through an existing fragment boundary.
        """
        if not self.media_path:
            return False
        a = min(max(0.0, float(start_ms)), self.media_duration_ms)
        b = min(max(0.0, float(end_ms)), self.media_duration_ms)
        if b < a:
            a, b = b, a

        minimum = max(
            float(self.settings.mark_deduplicate_ms),
            float(self.settings.mark_min_gap_ms),
        )
        if b - a < minimum:
            self.statusBar().showMessage(
                f"Выделение слишком короткое: минимум {minimum:.0f} мс.", 3500
            )
            self.set_cursor_ms(a)
            return False

        layer = self.layers[self.current_class]
        old_marks = list(layer["marks_ms"])
        old_meta = copy.deepcopy(layer["fragments"])
        prepared = snap_fragment_boundaries(
            a, b, old_marks,
            deduplicate_ms=self.settings.mark_deduplicate_ms,
            min_gap_ms=self.settings.mark_min_gap_ms,
        )
        if prepared is None:
            self.statusBar().showMessage(
                "Не удалось создать фрагмент: выбранные границы расположены слишком близко.", 3500
            )
            return False
        a, b, marks, added = prepared
        # If both endpoints already existed, the drag selected an already
        # delimited interval. Keep the model intact and focus that fragment.
        if not added:
            self.set_cursor_ms(a, center=False)
            self.statusBar().showMessage("Выделенный участок уже ограничен метками.", 3000)
            return True

        # Verify the nearest enclosing pair is the selected interval. The
        # active mouse-drag endpoint is clamped at the first crossed mark.
        left = max((m for m in marks if m <= a + 0.001), default=None)
        right = min((m for m in marks if m >= b - 0.001), default=None)
        if left is None or right is None or right - left < minimum:
            self.statusBar().showMessage(
                "Не удалось создать фрагмент: метки расположены слишком близко.", 4000
            )
            return False

        layer["marks_ms"] = marks
        self._reconcile_layer(layer, old_marks, old_meta)
        self._rebuild_engine_timeline()
        self._update_fragment_panel()
        self._update_status()
        self.set_cursor_ms(left, center=False)
        self.statusBar().showMessage(
            f"Создан фрагмент: {_hms(left)} – {_hms(right)}", 3500
        )
        self._autosave()
        return True

    def move_mark(self, index: int, new_ms: float):
        layer = self.layers[self.current_class]
        marks = layer["marks_ms"]
        if not 0 <= index < len(marks): return
        left = marks[index - 1] + self.settings.mark_min_gap_ms if index > 0 else 0.0
        right = marks[index + 1] - self.settings.mark_min_gap_ms if index + 1 < len(marks) else self.media_duration_ms
        value = min(max(float(new_ms), left), right)
        if abs(marks[index] - value) < 0.1: return
        if not getattr(self, "_mark_drag_history", False):
            self.history.begin("Переместить метку")
            self._mark_drag_history = True
            # Считаем всегда от начала перетаскивания: ход туда-обратно ничего не теряет.
            self._drag_start = (list(marks), copy.deepcopy(layer["fragments"]))
        old, meta = self._drag_start[0], copy.deepcopy(self._drag_start[1])
        marks[index] = value
        # Фрагменты остаются теми же: назначенное им укладывается в новые границы.
        # Длина результата сжатой паузы не меняется — меняется сжимаемый участок.
        moved = {}
        for (a, b), (na, nb) in zip(zip(old, old[1:]), zip(marks, marks[1:])):
            item = meta.get(_fragment_key(a, b))
            if item is None:
                continue
            if abs(a - na) > 0.001 or abs(b - nb) > 0.001:
                item["level_offset_ms"] = 0.0
            moved[_fragment_key(na, nb)] = item
        layer["fragments"] = moved
        self._rebuild_engine_timeline()
        # Update panel/label but don't force the video player to seek while dragging.
        self.timeline_widget.set_cursor_vis(self.cursor_ms / 1000.0)
        self._update_fragment_panel(); self._update_status()

    def end_mark_drag(self):
        if not self._mark_drag_history:
            return
        layer = self.layers[self.current_class]
        old, now = self._drag_start[0], layer["marks_ms"]
        changed = [(na, nb) for (a, b), (na, nb) in zip(zip(old, old[1:]), zip(now, now[1:]))
                   if abs(a - na) > 0.001 or abs(b - nb) > 0.001]
        try:
            # Спрашиваем до переноса верхних уровней, чтобы отмена ничего не задела.
            if not self._ask_fits(changed, adopt=True):
                layer["marks_ms"] = list(self._drag_start[0])
                layer["fragments"] = copy.deepcopy(self._drag_start[1])
        finally:
            self._mark_drag_history = False
            self._rebuild_engine_timeline()     # перенести верхние уровни в тот же шаг
            self.history.commit()
            self._update_fragment_panel(); self._update_status()

    # --- укладка замены в изменённые границы --------------------------------
    def _media_length(self, meta: dict, source: str, start: str, end: str) -> float:
        last = meta.get(end)
        if last is None:
            last = self.timeline.probe_duration(str(meta[source]))
        return max(0.0, float(last) - float(meta.get(start) or 0.0))

    def _input_segments(self, pieces: list, a_ms: float, b_ms: float) -> list:
        """Прежнее содержимое участка: [(файл, начало, конец)]."""
        return [(e["source"], e["a"], e["b"])
                for e in levels.cut_out(levels.from_pieces(pieces), a_ms, b_ms)]

    def _has_sound(self, path: str) -> bool:
        cache = self.__dict__.setdefault("_sound_cache", {})
        if path not in cache:
            cache[path] = _has_audio_stream(path)
        return cache[path]

    def _fit_plan(self, meta: dict, pieces: list, a_ms: float, b_ms: float) -> dict:
        segments = self._input_segments(pieces, a_ms, b_ms)
        video_path = meta.get("replacement_path")
        image = bool(video_path) and meta.get("replacement_kind") == "image"
        video_len = (self._media_length(meta, "replacement_path", "replacement_start", "replacement_end")
                     if video_path and not image else None)
        audio_len = (self._media_length(meta, "audio_source", "audio_start", "audio_end")
                     if meta.get("audio_source") else None)
        return fit.plan((b_ms - a_ms) / 1000.0, video_len, audio_len,
                        any(self._is_picture(x[0]) for x in segments),
                        any(self._has_sound(x[0]) for x in segments), image,
                        bool(video_path) and video_path == meta.get("audio_source"), meta.get("fit"))

    def _ask_fit(self, case: str, stretch: bool, a_ms: float, b_ms: float) -> str | None:
        """Как уложить замену другой длины. None — отмена."""
        box = QMessageBox(QMessageBox.Icon.Question, "Замена фрагмента", "", parent=self)
        span = f"Фрагмент {_hms(a_ms)} – {_hms(b_ms)}."
        if case == "short":
            box.setText(f"{span}\nЗамена короче фрагмента. Куда её поставить?")
            box.setInformativeText("Остальное время — пауза для звука, замирание для видео.")
            titles = [("start", "В начало"), ("center", "В середину"), ("end", "В конец")]
            if stretch:
                titles.append(("stretch", "Ускорить видео"))
        else:
            box.setText(f"{span}\nЗамена длиннее фрагмента. Где оставить прежнее содержимое?")
            box.setInformativeText("Остальное время — пауза для звука, замирание для видео.")
            titles = [("start", "В начале"), ("center", "В середине"), ("end", "В конце")]
            if stretch:
                titles.append(("stretch", "Замедлить видео"))
        buttons = {box.addButton(title, QMessageBox.ButtonRole.AcceptRole): mode for mode, title in titles}
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return buttons.get(box.clickedButton())

    def _ask_fits(self, bounds: list, adopt: bool) -> bool:
        """Спросить про ещё не выбранные случаи. adopt — перевести на новые
        правила и замены из старых проектов. False — пользователь отменил."""
        layer = self.layers[self.current_class]
        for a, b in bounds:
            meta = layer["fragments"].get(_fragment_key(a, b))
            if (not meta or meta.get("delete_mode") or meta.get("smooth_replacement")
                    or not (meta.get("replacement_path") or meta.get("audio_source"))
                    or (meta.get("fit") is None and not adopt)):
                continue
            choices = dict(meta.get("fit") or {})
            layout = self._fit_plan(meta, self.view_fragments, a, b)
            case = layout["case"]
            if case and case not in choices:
                mode = self._ask_fit(case, layout["stretch_allowed"], a, b)
                if mode is None:
                    return False
                choices[case] = mode
            meta["fit"] = choices
        return True

    def _fit_layout(self, meta: dict, pieces: list, a_ms: float, b_ms: float) -> dict:
        """Файлы каналов на всю длину результата фрагмента. Чего ещё нет в кэше,
        попадает в self._fit_jobs и строится перед воспроизведением."""
        layout = self._fit_plan(meta, pieces, a_ms, b_ms)
        total, slot = layout["total"], (b_ms - a_ms) / 1000.0
        result = {"total": total, "video": None, "audio": None}
        for name in ("video", "audio"):
            channel = layout["channels"][name]
            source, start = (("replacement_path", "replacement_start") if name == "video"
                             else ("audio_source", "audio_start"))
            own = None                      # (файл, начало, конец) или прежнее содержимое
            if meta.get(source):
                first = float(meta.get(start) or 0.0)
                own = (str(meta[source]), first, first + channel["length"])
            if name == "audio" and meta.get("level_audio_path"):
                first = 0.0 if own else float(meta.get("level_offset_ms") or 0.0) / 1000.0
                own = (str(meta["level_audio_path"]), first, first + (channel["length"] if own else slot))
            if name == "video" and own and meta.get("replacement_kind") == "image":
                own = (own[0], 0.0, total)
            if not channel["pad"]:
                result[name] = own
                continue
            segments = [own] if own else self._input_segments(pieces, a_ms, b_ms)
            if name == "video" and not own and not any(self._is_picture(x[0]) for x in segments):
                continue
            spec = fit.job(name, segments, channel["lead"], total,
                           self._output_format() if name == "video" else {})
            output = fit.output_path(CACHE_DIR / "fit", spec)
            if Path(output).is_file():
                result[name] = (output, 0.0, total)
            else:                           # пока не построен — показываем без пауз
                self._fit_jobs[output] = (spec, a_ms, b_ms)
                result[name] = own
        return result

    @staticmethod
    def _apply_layout(f: Fragment, layout: dict, p0: float, p1: float):
        """Отдать куску долю [p0, p1] уложенной замены."""
        length = max(0.001, (p1 - p0) * layout["total"])
        f.play_duration_override = length
        f.speed = (f.end - f.start) / length
        video, audio = layout["video"], layout["audio"]
        if video:
            path, a, b = video
            f.playback_source = path
            f.playback_start, f.playback_end = a + p0 * (b - a), a + p1 * (b - a)
            f.speed = (f.playback_end - f.playback_start) / length
            f.replacement_kind = "image" if _infer_media_kind(path) == "image" else "video"
        if audio:
            path, a, b = audio
            f.audio_source = path
            f.audio_start, f.audio_end = a + p0 * (b - a), a + p1 * (b - a)
            f.audio_muted = False

    def _build_fits(self, jobs: dict) -> bool:
        if not jobs:
            return True
        dialog = QProgressDialog("Пересчитываю изменённые фрагменты…", "Отмена", 0, len(jobs), self)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal); dialog.setMinimumDuration(0)
        dialog.show()
        try:
            with _busy_cursor():
                for number, (output, (spec, _a, _b)) in enumerate(jobs.items()):
                    dialog.setValue(number); QApplication.processEvents()
                    if dialog.wasCanceled():
                        return False
                    fit.build(output, spec)
        except Exception as exc:
            self._reject_operation(str(exc))
            return False
        finally:
            dialog.close()
        return True

    def _ensure_derived(self, start_ms: float = 0.0, end_ms: float = float("inf")) -> bool:
        """Пересчитать изменённое на участке перед воспроизведением или экспортом."""
        def hit(a, b):
            return a < end_ms - 0.5 and b > start_ms + 0.5
        layer = self.layers[self.current_class]
        dirty = [(a, b, meta) for (a, b), meta in self._unpack_meta(layer["fragments"]).items()
                 if meta.get("smooth_dirty") and meta.get("delete_mode") in SMOOTH_MODES and hit(a, b)]
        jobs = {out: job for out, job in self._fit_jobs.items() if hit(job[1], job[2])}
        if not dirty and not jobs:
            return True
        for a, b, _meta in dirty:
            self._build_transition(self.current_class, a, b, self.view_fragments)
        done = self._build_fits(jobs)
        self._rebuild_engine_timeline()
        return done

    def _build_transition(self, index: int, a: float, b: float, pieces: list):
        meta = self.layers[index]["fragments"][_fragment_key(a, b)]
        meta.pop("smooth_dirty", None)
        self._derive_pieces = pieces
        try:
            self._request_smoothing_replacement({"class_index": index, "start_ms": a, "end_ms": b})
        finally:
            self._derive_pieces = None
        if self._smooth_cancelled:
            meta["smooth_dirty"] = True

    @undoable("Удалить метку")
    def _delete_mark(self, index: int):
        layer = self.layers[self.current_class]
        if not 0 <= index < len(layer["marks_ms"]): return
        old = list(layer["marks_ms"]); meta = copy.deepcopy(layer["fragments"])
        del layer["marks_ms"][index]
        self._reconcile_layer(layer, old, meta)
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()

    def _fragment_range_at(self, position_ms: float | None = None):
        if not self.media_path: return None
        t = self.cursor_ms if position_ms is None else float(position_ms)
        marks = self.layers[self.current_class]["marks_ms"]
        for i, (a, b) in enumerate(zip(marks[:-1], marks[1:])):
            if a <= t < b or (i == len(marks) - 2 and abs(t - b) < 0.01):
                return i, float(a), float(b)
        return None

    def _get_meta(self, index: int, start_ms: float, end_ms: float) -> dict:
        layer = self.layers[index]
        key = _fragment_key(start_ms, end_ms)
        if key not in layer["fragments"]: layer["fragments"][key] = _default_meta()
        return layer["fragments"][key]

    def get_fragment_info(self, position_ms: float | None = None) -> dict | None:
        found = self._fragment_range_at(position_ms)
        if found is None: return None
        idx, a, b = found
        meta = _copy_meta(self._get_meta(self.current_class, a, b))
        deleted_elsewhere = []   # уровни независимы: чужие пометки не действуют здесь
        return {"class_index": self.current_class, "class_name": self.layers[self.current_class]["name"],
                "index": idx, "start_ms": a, "end_ms": b, "duration_ms": b-a,
                "meta": meta, "deleted_elsewhere": deleted_elsewhere}

    @undoable("Изменить фрагмент")
    def set_fragment_flags(self, selected: bool | None = None, pause: bool | None = None,
                           deleted: bool | None = None, delete_mode: str | None = None,
                           _from_panel: bool = False):
        info = self.get_fragment_info()
        if not info: return
        meta = self._get_meta(self.current_class, info["start_ms"], info["end_ms"])
        if selected is not None: meta["selected"] = bool(selected)
        if pause is not None: meta["pause"] = bool(pause)
        if deleted is not None:
            if deleted:
                mode = delete_mode or str(self.delete_mode.currentData())
                if mode not in DELETE_MODES: mode = "cut"
                target = self._target_duration_for(meta)
                meta["delete_mode"] = mode
                if mode in {"accelerate", *SMOOTH_MODES}:
                    self._supersede(meta, "squeeze")
                    meta["target_duration_ms"] = min(target, float(info["duration_ms"]))
                if mode in SMOOTH_MODES: self._request_smoothing_replacement(info)
            else:
                meta["delete_mode"] = None
                meta["target_duration_ms"] = None
                if meta.get("smooth_replacement"):
                    meta["replacement_path"] = None
                    meta["replacement_kind"] = ""
                    meta["replacement_start"] = 0.0
                    meta["replacement_end"] = None
                    meta["audio_source"] = None
                    meta["audio_start"] = 0.0
                    meta["audio_end"] = None
                    meta["smooth_replacement"] = False
        if delete_mode is not None and meta.get("delete_mode"):
            if delete_mode != "cut":
                self._supersede(meta, "squeeze")
                meta["target_duration_ms"] = (meta.get("target_duration_ms") or
                                              min(self._target_duration_for(meta), float(info["duration_ms"])))
            meta["delete_mode"] = delete_mode
            if delete_mode in SMOOTH_MODES: self._request_smoothing_replacement(info)
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()
        self.fragmentChanged.emit(self.get_fragment_info() or {})

    def _target_duration_for(self, meta: dict) -> float:
        """Цель ускорения: для паузы — чтобы вместе с полями вышла макс. пауза."""
        keep = float(self.settings.pause_keep_ms)
        if not meta.get("pause"):
            return keep
        if meta.get("delete_mode") in {"accelerate", *SMOOTH_MODES} and meta.get("target_duration_ms"):
            return float(meta["target_duration_ms"])  # уже рассчитана при разметке
        return max(30.0, keep - 2.0 * float(self.settings.pause_safety_margin_ms))

    @undoable("Удалить выбранные фрагменты")
    def delete_selected_fragments(self):
        layer = self.layers[self.current_class]
        intervals = list(zip(layer["marks_ms"][:-1], layer["marks_ms"][1:]))
        selected = [(a, b) for a, b in intervals
                    if layer["fragments"].get(_fragment_key(a, b), {}).get("selected")]
        if not selected:
            QMessageBox.information(self, "Удаление", "В текущем классе нет выбранных фрагментов."); return
        mode = str(self.delete_mode.currentData())
        for a, b in selected:
            meta = self._get_meta(self.current_class, a, b)
            target = self._target_duration_for(meta)
            if mode != "cut": self._supersede(meta, "squeeze")
            meta["delete_mode"] = mode
            if mode in {"accelerate", *SMOOTH_MODES}: meta["target_duration_ms"] = target
            if mode in SMOOTH_MODES: self._request_smoothing_replacement({"start_ms": a, "end_ms": b, "meta": copy.deepcopy(meta)})
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()

    @undoable("Удалить все метки класса")
    def clear_class_marks(self):
        if not self.media_path: return
        if QMessageBox.question(self, "Убрать все фрагменты", "Удалить все метки и фрагменты текущего класса?") != QMessageBox.StandardButton.Yes:
            return
        self.layers[self.current_class] = _default_layer(self.current_class)
        self.class_name.setText(self.layers[self.current_class]["name"])
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()

    @undoable("Вернуть все фрагменты")
    def restore_all_deletions(self):
        if not self.media_path: return
        for layer in self.layers:
            for meta in layer["fragments"].values():
                meta["delete_mode"] = None; meta["target_duration_ms"] = None
                if meta.get("smooth_replacement"):
                    meta["replacement_path"] = None; meta["replacement_kind"] = ""
                    meta["replacement_start"] = 0.0; meta["replacement_end"] = None
                    meta["audio_source"] = None; meta["audio_start"] = 0.0; meta["audio_end"] = None
                    meta["smooth_replacement"] = False
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()

    # --- монтажный буфер CUT / COPY / PASTE -------------------------------
    @staticmethod
    def _slice_fragment(fragment: Fragment, local_start: float, local_end: float) -> Fragment:
        """Вернуть копию части базового фрагмента с корректными source offsets."""
        start = min(max(0.0, float(local_start)), fragment.duration)
        end = min(max(start, float(local_end)), fragment.duration)
        result = fragment.copy()
        if start > 1e-8:
            _, result = MainWindow._split_fragment(result, start)
        wanted = end - start
        if wanted < result.duration - 1e-8:
            result, _ = MainWindow._split_fragment(result, wanted)
        return result

    def _capture_clipboard_package(self, start_ms: float, end_ms: float) -> dict:
        """Снять монтажный участок и разметку первого уровня в относительных координатах.

        start_ms/end_ms — во времени исходной последовательности.
        """
        start_s, end_s = start_ms / 1000.0, end_ms / 1000.0
        fragments: list[Fragment] = []
        acc = 0.0
        for base in self.base_fragments:
            fs, fe = acc, acc + base.duration
            lo, hi = max(fs, start_s), min(fe, end_s)
            if hi > lo + 1e-8:
                fragments.append(self._slice_fragment(base, lo - fs, hi - fs))
            acc = fe
        layer = self.layers[0]
        offsets = [float(m - start_ms) for m in layer["marks_ms"]
                   if start_ms - 0.01 <= m <= end_ms + 0.01]
        metadata = {}
        for (a, b), meta in self._unpack_meta(layer["fragments"]).items():
            if a >= start_ms - 0.01 and b <= end_ms + 0.01:
                metadata[_fragment_key(a - start_ms, b - start_ms)] = _copy_meta(meta)
        return {"duration_ms": end_ms - start_ms, "fragments": fragments,
                "classes": [{"marks": offsets, "fragments": metadata}],
                "source_start_ms": start_ms, "source_end_ms": end_ms}

    def _remove_visual_range(self, start_ms: float, end_ms: float) -> list[Fragment]:
        """Удалить участок из montage sequence, вернув его физические фрагменты."""
        start_s, end_s = start_ms / 1000.0, end_ms / 1000.0
        removed: list[Fragment] = []
        kept: list[Fragment] = []
        acc = 0.0
        for base in self.base_fragments:
            fs, fe = acc, acc + base.duration
            lo, hi = max(fs, start_s), min(fe, end_s)
            if hi <= lo + 1e-8:
                kept.append(base.copy())
            else:
                if lo > fs + 1e-8:
                    kept.append(self._slice_fragment(base, 0.0, lo - fs))
                removed.append(self._slice_fragment(base, lo - fs, hi - fs))
                if hi < fe - 1e-8:
                    kept.append(self._slice_fragment(base, hi - fs, fe - fs))
            acc = fe
        self.base_fragments = kept
        self._shift_marks(start_ms, -(end_ms - start_ms), inside_end_ms=end_ms)
        return removed

    def _insert_clipboard_package(self, package: dict, at_ms: float) -> float:
        duration_ms = float(package.get("duration_ms", 0.0))
        fragments = [f.copy() for f in package.get("fragments", [])]
        if duration_ms <= 0 or not fragments:
            raise RuntimeError("Буфер фрагментов пуст или повреждён")
        at_ms = min(max(0.0, float(at_ms)), self._base_duration() * 1000.0)
        if self.current_class:
            here = self._anchors[self.current_class]
            self._split_for_insert(self.layers[self.current_class],
                                   levels.move_point(self._anchors[0], here, at_ms))
        self._split_base_at(at_ms / 1000.0)
        insert_at = len(self.base_fragments)
        acc = 0.0
        for i, f in enumerate(self.base_fragments):
            if abs(acc - at_ms / 1000.0) < 0.002:
                insert_at = i; break
            acc += f.duration
            if abs(acc - at_ms / 1000.0) < 0.002:
                insert_at = i + 1; break
        self._shift_marks(at_ms, duration_ms)
        self.base_fragments[insert_at:insert_at] = fragments
        for class_index, class_data in enumerate(package.get("classes", [])):
            if class_index >= len(self.layers): break
            layer = self.layers[class_index]
            old_marks = list(layer["marks_ms"])
            old_meta = copy.deepcopy(layer["fragments"])
            for offset in class_data.get("marks", []):
                layer["marks_ms"].append(float(at_ms + offset))
            layer["marks_ms"] = sorted(set(round(x, 3) for x in layer["marks_ms"]))
            self._reconcile_layer(layer, old_marks, old_meta)
            for relative_key, meta in class_data.get("fragments", {}).items():
                try:
                    rel_a, rel_b = (float(x) for x in relative_key.split(":", 1))
                except Exception:
                    continue
                layer["fragments"][_fragment_key(at_ms + rel_a, at_ms + rel_b)] = _copy_meta(meta)
        self._rebuild_engine_timeline()       # сначала переносим уровни на новый материал
        # Вставка всегда получает явные границы на текущем уровне, чтобы
        # новый участок можно было тут же выбирать, удалять и переименовывать.
        view, base = self._anchors[self.current_class], self._anchors[0]
        edges = [levels.move_point(base, view, at_ms),
                 levels.move_point(base, view, at_ms + duration_ms)]
        active = self.layers[self.current_class]
        if self.current_class:
            self._free_inserted(active, *edges)
        old_marks, old_meta = list(active["marks_ms"]), copy.deepcopy(active["fragments"])
        active["marks_ms"] = sorted(set(active["marks_ms"] + [round(x, 3) for x in edges]))
        self._reconcile_layer(active, old_marks, old_meta)
        self._rebuild_engine_timeline()
        self._update_fragment_panel(); self._update_status()
        return at_ms + duration_ms

    def copy_fragment(self):
        if not self.media_path: return
        info = self.get_fragment_info()
        if not info:
            QMessageBox.information(self, "Копирование", "Поставьте курсор внутрь размеченного фрагмента.")
            return
        self._fragment_clipboard = self._capture_clipboard_package(
            self._to_base(info["start_ms"]), self._to_base(info["end_ms"], left=True))
        self.btn_paste_fragment.setEnabled(True)
        self._sync_fragment_controls(info)
        self.statusBar().showMessage(f"Фрагмент скопирован в буфер ({info['duration_ms']:.0f} мс)", 4000)

    @undoable("Вырезать фрагмент")
    def cut_fragment(self):
        if not self.media_path: return
        info = self.get_fragment_info()
        if not info:
            QMessageBox.information(self, "Вырезание", "Поставьте курсор внутрь размеченного фрагмента.")
            return
        view_start = info["start_ms"]
        start_ms, end_ms = self._to_base(info["start_ms"]), self._to_base(info["end_ms"], left=True)
        package = self._capture_clipboard_package(start_ms, end_ms)
        self._fragment_clipboard = package
        self._remove_visual_range(start_ms, end_ms)
        self._rebuild_engine_timeline()
        self.set_cursor_ms(min(view_start, self.media_duration_ms))
        self.btn_paste_fragment.setEnabled(True)
        self._sync_fragment_controls(self.get_fragment_info())
        self._update_status()

    @undoable("Вставить фрагмент")
    def paste_fragment(self):
        if not self.media_path: return
        if not self._fragment_clipboard:
            QMessageBox.information(self, "Вставка", "Буфер фрагментов пуст. Сначала скопируйте или вырежьте фрагмент.")
            return
        try:
            at = self._to_base(self.cursor_ms)
            level = self._lower_fragment_at(at)
            if level is not None:
                raise RuntimeError(f"Здесь на уровне {level + 1} изменённый фрагмент. "
                                   "Вставляйте на его границе или на том уровне.")
            end = self._insert_clipboard_package(self._fragment_clipboard, at)
            self.set_cursor_ms(levels.move_point(self._anchors[0], self._anchors[self.current_class], end))
        except Exception as exc:
            QMessageBox.warning(self, "Вставка фрагмента", str(exc))

    # --- timeline composition ---------------------------------------------
    def _base_duration(self) -> float:
        return sum(f.duration for f in self.base_fragments)

    @staticmethod
    def _split_fragment(fragment: Fragment, local: float) -> tuple[Fragment, Fragment]:
        left, right = fragment.copy(), fragment.copy()
        cut = fragment.start + local
        left.end = cut; right.start = cut
        if fragment.play_duration_override is not None:
            r = local / max(fragment.duration, 1e-9)
            left.play_duration_override = fragment.play_duration_override * r
            right.play_duration_override = fragment.play_duration_override * (1-r)
        q = local / max(fragment.duration, 1e-9)
        if fragment.playback_start is not None and fragment.playback_end is not None:
            media_cut = fragment.playback_start + (fragment.playback_end-fragment.playback_start)*q
            left.playback_end = media_cut; right.playback_start = media_cut
        if fragment.audio_start is not None and fragment.audio_end is not None:
            audio_cut = fragment.audio_start + (fragment.audio_end-fragment.audio_start)*q
            left.audio_end = audio_cut; right.audio_start = audio_cut
        return left, right

    def _split_base_at(self, visual_s: float):
        acc = 0.0
        for i, f in enumerate(self.base_fragments):
            if acc + 0.001 < visual_s < acc + f.duration - 0.001:
                left, right = self._split_fragment(f, visual_s - acc)
                self.base_fragments[i:i+1] = [left, right]
                return
            acc += f.duration

    @staticmethod
    def _has_work(meta: dict | None) -> bool:
        return bool(meta) and any(meta.get(k) for k in (
            "delete_mode", "audio_source", "replacement_path", "level_audio_path", "burn_subtitles"))

    def _split_for_insert(self, layer: dict, at: float):
        """Перед вставкой разрезать обработанный фрагмент, внутрь которого она попадает."""
        marks = layer["marks_ms"]
        for a, b in zip(marks[:-1], marks[1:]):
            if a + 0.5 < at < b - 0.5 and self._has_work(layer["fragments"].get(_fragment_key(a, b))):
                old_marks, old_meta = list(marks), copy.deepcopy(layer["fragments"])
                layer["marks_ms"] = sorted(old_marks + [at])
                self._reconcile_layer(layer, old_marks, old_meta)
                return

    def _free_inserted(self, layer: dict, a: float, b: float):
        """После вставки участка [a, b]: предыдущий фрагмент не растягивается на неё."""
        marks = layer["marks_ms"]
        for s, e in zip(marks[:-1], marks[1:]):
            if s + 0.5 < a and abs(e - b) < 0.5 and self._has_work(layer["fragments"].get(_fragment_key(s, e))):
                layer["fragments"][_fragment_key(s, a)] = layer["fragments"].pop(_fragment_key(s, e))
                layer["fragments"][_fragment_key(a, e)] = _default_meta()
                layer["marks_ms"] = sorted(marks + [a])
                return

    def _shift_marks(self, after_ms: float, delta_ms: float, inside_end_ms: float | None = None):
        """Сдвиг субтитров и разметки первого уровня после вставки или вырезки.

        Метки внутри вырезанного переходят на место стыка: начатые там фрагменты
        сокращаются, целиком вырезанные исчезают. Верхние уровни переезжают сами
        по привязке к содержимому.
        """
        edge = inside_end_ms if inside_end_ms is not None else after_ms
        def moved(t):
            if t >= edge - 0.001: return t + delta_ms
            return min(t, after_ms) if inside_end_ms is not None else t
        cues = [dict(c, start_ms=moved(c["start_ms"]), end_ms=moved(c["end_ms"])) for c in self._cues]
        self._cues = [c for c in cues if c["end_ms"] - c["start_ms"] >= 1]
        layer = self.layers[0]
        if inside_end_ms is None:
            self._split_for_insert(layer, after_ms)
        old = sorted(layer["marks_ms"])
        new = [float(moved(m)) for m in old]
        fragments = {}
        for (a, b), (na, nb) in zip(zip(old, old[1:]), zip(new, new[1:])):
            meta = layer["fragments"].get(_fragment_key(a, b))
            if meta is None or nb - na < 0.001:
                continue
            if meta.get("target_duration_ms"):
                meta["target_duration_ms"] = min(float(meta["target_duration_ms"]), nb - na)
            fragments[_fragment_key(na, nb)] = meta
        layer["marks_ms"] = sorted(set(new))
        layer["fragments"] = fragments
        if inside_end_ms is None:
            self._free_inserted(layer, after_ms, after_ms + delta_ms)

    @undoable("Вставить файл")
    def insert_file(self, path: str, at_ms: float | None = None,
                    label: str = "", media_kind: str = "auto") -> int:
        """Вставить файл в визуальный таймлайн. Внешнему коду нужен только путь."""
        if not self.media_path: raise RuntimeError("Сначала откройте исходный файл")
        p = str(Path(path).resolve())
        if not Path(p).exists(): raise FileNotFoundError(p)
        kind = _infer_media_kind(p) if media_kind == "auto" else media_kind
        duration = self.timeline.probe_duration(p)
        if duration <= 0:
            if kind == "image": duration = 1.5
            else: raise RuntimeError("Не удалось определить длительность вставляемого файла")
        position = self.cursor_ms if at_ms is None else float(at_ms)
        position = min(max(0.0, position), self.media_duration_ms)
        position = self._to_base(position)
        level = self._lower_fragment_at(position)
        if level is not None:
            raise RuntimeError(f"Здесь на уровне {level + 1} изменённый фрагмент. "
                               "Вставляйте на его границе или на том уровне.")
        if self.current_class:
            here = self._anchors[self.current_class]
            self._split_for_insert(self.layers[self.current_class],
                                   levels.move_point(self._anchors[0], here, position))
        self._split_base_at(position / 1000.0)
        acc, insert_at = 0.0, len(self.base_fragments)
        for i, f in enumerate(self.base_fragments):
            if abs(acc - position / 1000.0) < 0.002:
                insert_at = i; break
            acc += f.duration
            if abs(acc - position / 1000.0) < 0.002:
                insert_at = i + 1; break
        self.base_fragments.insert(insert_at, Fragment(p, 0.0, duration, 1.0, False, label or Path(p).name))
        self._audio_cache = None; self._pause_display_threshold_fraction = None; self._embedding_cache = None
        delta = duration * 1000.0
        self._shift_marks(position, delta)
        if self.current_class:
            self._rebuild_engine_timeline()
            view, base = self._anchors[self.current_class], self._anchors[0]
            self._free_inserted(self.layers[self.current_class],
                                levels.move_point(base, view, position),
                                levels.move_point(base, view, position + delta))
        has_video = any(Path(f.source).suffix.lower() in VIDEO_EXTENSIONS or
                        Path(f.source).suffix.lower() in IMAGE_EXTENSIONS for f in self.base_fragments)
        self.video_placeholder.setVisible(not has_video)
        self._rebuild_engine_timeline()
        self.timeline_widget.set_waveform(self._build_project_waveform())
        self._update_fragment_panel(); self._update_status()
        return insert_at

    def insert_block(self, block: np.ndarray, sample_rate: int,
                     at_ms: float | None = None, label: str = "Audio insert") -> int:
        """Вставить PCM-блок. GUI сам сохранит его во временный WAV."""
        x = np.asarray(block, dtype=np.float32)
        if x.ndim == 2: x = x.mean(axis=1)
        if not len(x): raise ValueError("Пустой аудиоблок")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"insert_{uuid.uuid4().hex}.wav"
        try:
            import soundfile as sf
            sf.write(str(path), x, int(sample_rate), subtype="PCM_16")
        except Exception:
            import wave
            pcm = np.clip(np.rint(x * 32767), -32768, 32767).astype("<i2")
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sample_rate)); w.writeframes(pcm.tobytes())
        return self.insert_file(str(path), at_ms, label, "audio")

    @undoable("Заменить фрагмент файлом")
    def replace_fragment_with_file(self, path: str, start_ms: float | None = None,
                                   end_ms: float | None = None,
                                   media_kind: str = "auto", with_audio: bool = False,
                                   placement: str | None = None):
        """Назначить внешнюю медиа-подмену текущему интервалу разметки.

        Для видео/картинки подменяется изображение; для аудио назначается
        внешняя звуковая дорожка. Сама модель фрагмента и метки остаются на месте.
        with_audio: вместе с картинкой видео взять и его звук; фрагмент тогда
        длится столько же, сколько видео.
        placement: "start" | "center" | "end" | "stretch" для замены другой
        длины; без него спрашиваем пользователя.
        """
        info = self.get_fragment_info(start_ms if start_ms is not None else None)
        if info is None and start_ms is not None and end_ms is not None:
            found = self._find_annotation_interval(float(start_ms), float(end_ms))
            if found: info = found
        if not info: raise RuntimeError("Нужно выбрать размеченный фрагмент")
        p = str(Path(path).resolve())
        if not Path(p).exists(): raise FileNotFoundError(p)
        kind = _infer_media_kind(p) if media_kind == "auto" else media_kind
        dur = self.timeline.probe_duration(p)
        with_audio = with_audio and kind == "video"
        if with_audio and not _has_audio_stream(p):
            raise RuntimeError("В этом видео нет звука")
        stored = self._get_meta(info["class_index"], info["start_ms"], info["end_ms"])
        meta = _copy_meta(stored)       # пока не выбрана укладка, фрагмент не трогаем
        self._supersede(meta, "audio" if kind == "audio" or with_audio else "picture")
        if kind == "audio":
            meta["audio_source"] = p; meta["audio_start"] = 0.0
            meta["audio_end"] = dur if dur > 0 else None
        else:
            meta["replacement_path"] = p; meta["replacement_kind"] = kind
            meta["replacement_start"] = 0.0
            meta["replacement_end"] = dur if dur > 0 else None
            if with_audio:
                meta["audio_source"] = p; meta["audio_start"] = 0.0
                meta["audio_end"] = dur if dur > 0 else None
        meta["fit"] = {}
        layout = self._fit_plan(meta, self.view_fragments, info["start_ms"], info["end_ms"])
        if layout["case"]:
            mode = placement or self._ask_fit(layout["case"], layout["stretch_allowed"],
                                              info["start_ms"], info["end_ms"])
            if mode is None:
                return None
            meta["fit"] = {layout["case"]: mode}
        stored.clear(); stored.update(meta)
        # Явная команда замены устанавливает материал напрямую; callback вызывается
        # только при назначении/изменении параметров режима «Сглаживание».
        self._rebuild_engine_timeline(); self._sync_waveform_duration()
        self._update_fragment_panel(); self._update_status()
        return p

    def replace_fragment_with_block(self, block: np.ndarray, sample_rate: int,
                                    start_ms: float | None = None,
                                    end_ms: float | None = None):
        x = np.asarray(block, dtype=np.float32)
        if x.ndim == 2: x = x.mean(axis=1)
        if not len(x): raise ValueError("Пустой аудиоблок")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"replacement_{uuid.uuid4().hex}.wav"
        try:
            import soundfile as sf
            sf.write(str(path), x, int(sample_rate), subtype="PCM_16")
        except Exception:
            import wave
            pcm = np.clip(np.rint(x*32767), -32768, 32767).astype("<i2")
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sample_rate)); w.writeframes(pcm.tobytes())
        return self.replace_fragment_with_file(str(path), start_ms, end_ms, "audio")

    def _find_annotation_interval(self, start_ms: float, end_ms: float):
        layer = self.layers[self.current_class]
        for i, (a, b) in enumerate(zip(layer["marks_ms"][:-1], layer["marks_ms"][1:])):
            if abs(a - start_ms) < 1 and abs(b - end_ms) < 1:
                return {"class_index": self.current_class, "index": i,
                        "start_ms": a, "end_ms": b, "duration_ms": b-a,
                        "meta": _copy_meta(layer["fragments"].get(_fragment_key(a, b)))}
        return None

    def _metadata_covering(self, visual_a_ms: float, visual_b_ms: float):
        found = []
        mid = (visual_a_ms + visual_b_ms) / 2.0
        for li, layer in enumerate(self.layers):
            marks = layer["marks_ms"]
            for a, b in zip(marks[:-1], marks[1:]):
                if a - 0.001 <= mid <= b + 0.001:
                    meta = layer["fragments"].get(_fragment_key(a, b), {})
                    found.append((li, a, b, meta))
                    break
        return found

    # --- уровни -----------------------------------------------------------
    @property
    def subtitles(self) -> list[dict]:
        """Фразы во времени текущего уровня (на первом уровне — сами исходные)."""
        if getattr(self, "current_class", 0) == 0 or not self._anchors:
            return self._cues
        return self._cue_view

    @subtitles.setter
    def subtitles(self, cues: list[dict]):
        if getattr(self, "current_class", 0) == 0 or not self._anchors:
            self._cues = [{k: v for k, v in c.items() if k != "_base"} for c in cues]
            return
        base, view = self._anchors[0], self._anchors[self.current_class]
        result = []
        for cue in cues:
            kept = cue.get("_base")
            item = {k: v for k, v in cue.items() if k != "_base"}
            if kept and kept[2:] == (cue["start_ms"], cue["end_ms"]):
                item["start_ms"], item["end_ms"] = kept[:2]   # время не меняли
            else:
                item["start_ms"] = levels.move_point(view, base, cue["start_ms"])
                item["end_ms"] = levels.move_point(view, base, cue["end_ms"])
            result.append(item)
        # фразы из вырезанного ниже материала на этом уровне не видны, но сохраняются
        shown = {c["_base"][:2] for c in self._cue_view if c.get("_base")}
        result += [c for c in self._cues
                   if (c["start_ms"], c["end_ms"]) not in shown and self._map_cue(c) is None]
        self._cues = sorted(result, key=lambda c: c["start_ms"])
        self._refresh_cue_view()

    def _map_cue(self, cue: dict) -> dict | None:
        base, view = self._anchors[0], self._anchors[self.current_class]
        a = levels.move_point(base, view, cue["start_ms"])
        b = levels.move_point(base, view, cue["end_ms"])
        if b - a < 1:
            return None
        return dict(cue, start_ms=a, end_ms=b, _base=(cue["start_ms"], cue["end_ms"], a, b))

    def _refresh_cue_view(self):
        if self._anchors and self.current_class:
            self._cue_view = [m for m in map(self._map_cue, self._cues) if m]

    def _level_has_work(self, index: int) -> bool:
        default = _default_meta()
        return (any(m != default for m in self.layers[index]["fragments"].values())
                and len(self.layers[index]["marks_ms"]) > 1)

    def _output_format(self) -> dict:
        """Общий формат промежуточных кусков — по первому исходнику с картинкой."""
        for f in self.base_fragments:
            if Path(f.source).suffix.lower() in AUDIO_EXTENSIONS:
                continue
            info = _ffprobe(f.source)
            if info["has_video"]:
                return {k: info[k] for k in ("has_video", "fps", "width", "height")}
        return {"has_video": False, "fps": 25.0, "width": 1280, "height": 720}

    def _materialize(self, jobs: dict, fmt: dict, level: int):
        """Отрендерить изменённые куски уровня (те, которых ещё нет в кэше)."""
        if not jobs:
            return
        dialog = QProgressDialog(f"Пересчитываю результат уровня {level + 1}…", "Отмена",
                                 0, len(jobs), self)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(300)
        try:
            with _busy_cursor():
                for number, (path, row) in enumerate(jobs.items()):
                    dialog.setValue(number)
                    _render(row["source"], path, [row], lambda *_: QApplication.processEvents(),
                            dialog.wasCanceled, fmt)
        finally:
            dialog.close()

    def _compose(self, pieces: list, index: int, cues: list | None = None) -> list:
        """Применить фрагменты уровня index к его входу.

        Возвращает пары (фрагмент, длина во входе, мс). Вырезанные остаются с muted.
        cues — субтитры во времени этого уровня, если их надо впечатывать.
        """
        layer = self.layers[index]
        marks = layer["marks_ms"]
        intervals = [(a, b, layer["fragments"].get(_fragment_key(a, b), {}))
                     for a, b in zip(marks[:-1], marks[1:])]
        embed = index == self.current_class and self.subtitle_style.get("embed")
        composed = []
        layouts: dict = {}
        visual_acc = 0.0
        number = 0
        for base in pieces:
            start_vis_ms = visual_acc * 1000.0
            end_vis_ms = (visual_acc + base.duration) * 1000.0
            inner = marks[bisect.bisect_right(marks, start_vis_ms + 0.01):
                          bisect.bisect_left(marks, end_vis_ms - 0.01)]
            cuts = [start_vis_ms] + list(inner) + [end_vis_ms]
            for a_ms, b_ms in zip(cuts[:-1], cuts[1:]):
                if b_ms <= a_ms: continue
                mid = (a_ms + b_ms) / 2.0
                while number < len(intervals) and intervals[number][1] + 0.001 < mid:
                    number += 1
                metadata = []
                if number < len(intervals) and intervals[number][0] - 0.001 <= mid:
                    ia, ib, meta = intervals[number]
                    metadata = [(index, ia, ib, meta)]
                placed = None
                if metadata and meta.get("fit") is not None and not meta.get("delete_mode") and (
                        meta.get("replacement_path") or meta.get("audio_source")):
                    if (ia, ib) not in layouts:
                        layouts[(ia, ib)] = self._fit_layout(meta, pieces, ia, ib)
                    placed = layouts[(ia, ib)]
                    metadata = [(index, ia, ib, dict(meta, replacement_path=None,
                                                     audio_source=None, level_audio_path=None))]
                f = self._compose_piece(base, metadata, start_vis_ms, end_vis_ms, a_ms, b_ms)
                if placed:
                    self._apply_layout(f, placed, (a_ms - ia) / (ib - ia), (b_ms - ia) / (ib - ia))
                if (cues and not f.muted and base.source not in self._burned_pieces and (embed or any(x[3].get("burn_subtitles") for x in metadata))):
                    self._burn_piece(f, base, start_vis_ms, a_ms, b_ms, cues, embed)
                composed.append((f, b_ms - a_ms))
            visual_acc += base.duration
        return composed

    def _compose_piece(self, base, metadata, start_vis_ms, end_vis_ms, a_ms, b_ms) -> Fragment:
        def part(m, lo, hi):
            """Доля [lo, hi] замены, приходящаяся на этот кусок."""
            ia, ib = next((x[1], x[2]) for x in metadata if x[3] is m)
            p0, p1 = (a_ms - ia) / (ib - ia), (b_ms - ia) / (ib - ia)
            return lo + p0 * (hi - lo), lo + p1 * (hi - lo), p1 - p0, (ib - ia) / 1000.0
        q0 = (a_ms - start_vis_ms) / max(end_vis_ms - start_vis_ms, 1e-9)
        q1 = (b_ms - start_vis_ms) / max(end_vis_ms - start_vis_ms, 1e-9)
        src_a = base.start + q0 * base.duration
        src_b = base.start + q1 * base.duration
        f = Fragment(base.source, src_a, src_b, base.speed, base.muted, base.label,
                     base.audio_muted, base.playback_source, None, None,
                     base.replacement_kind, base.audio_source, base.audio_start,
                     base.audio_end, base.audio_gain_db, None)
        # Пересчитать части внешних источников, если base уже заменён.
        if base.playback_start is not None and base.playback_end is not None:
            f.playback_start = base.playback_start + q0 * (base.playback_end - base.playback_start)
            f.playback_end = base.playback_start + q1 * (base.playback_end - base.playback_start)
        if base.audio_start is not None and base.audio_end is not None:
            f.audio_start = base.audio_start + q0 * (base.audio_end - base.audio_start)
            f.audio_end = base.audio_start + q1 * (base.audio_end - base.audio_start)
        deleted = [x for x in metadata if x[3].get("delete_mode")]
        if deleted:
            chosen = deleted[0]
            meta = chosen[3]
            mode = meta.get("delete_mode")
            if mode == "cut":
                f.muted = True
            else:
                target_ms = float(meta.get("target_duration_ms") or self.settings.pause_keep_ms)
                share = (b_ms - a_ms) / max(chosen[2] - chosen[1], 1e-9)
                target_ms = min(target_ms, chosen[2] - chosen[1])   # не длиннее участка
                target_ms = max(1.0, target_ms * min(1.0, share))
                f.speed = max(1.0, (b_ms - a_ms) / target_ms)
                f.audio_muted = True
                f.play_duration_override = target_ms / 1000.0
                if mode in SMOOTH_MODES and meta.get("replacement_path") and not meta.get("smooth_dirty"):
                    replacement = str(meta["replacement_path"])
                    repl_dur = self.timeline.probe_duration(replacement)
                    if repl_dur > 0:
                        f.playback_source = replacement
                        f.playback_start = float(meta.get("replacement_start") or 0.0)
                        f.playback_end = float(meta.get("replacement_end") or repl_dur)
                        # Скорость внешнего видео задаётся отношением его длительности к target.
                        f.playback_start, f.playback_end = part(meta, f.playback_start, f.playback_end)[:2]
                        media_len = max(0.01, f.playback_end - f.playback_start)
                        f.speed = media_len / (target_ms / 1000.0)
                if meta.get("audio_source"):
                    f.audio_source = str(meta["audio_source"])
                    f.audio_start = float(meta.get("audio_start") or 0.0)
                    f.audio_end = meta.get("audio_end")
                    if f.audio_end is not None:
                        f.audio_start, f.audio_end = part(meta, f.audio_start, float(f.audio_end))[:2]
                    f.audio_muted = False
        # Обычные замены и уровни вне режима удаления.
        for _, _, _, meta in metadata:
            if (not f.playback_source and meta.get("replacement_path")
                    and not meta.get("smooth_replacement")):
                rp = str(meta["replacement_path"])
                if meta.get("replacement_kind") in {"video", "image"}:
                    f.playback_source = rp
                    f.playback_start = float(meta.get("replacement_start") or 0.0)
                    f.playback_end = meta.get("replacement_end")
                    repl_dur = self.timeline.probe_duration(rp)
                    if f.playback_end is None: f.playback_end = repl_dur
                    if repl_dur > 0 and f.play_duration_override is None:
                        f.playback_start, f.playback_end, share, slot = part(
                            meta, f.playback_start, float(f.playback_end))
                        f.play_duration_override = max(slot, repl_dur) * share
                        f.speed = (f.playback_end - f.playback_start) / f.play_duration_override
                    f.replacement_kind = str(meta.get("replacement_kind"))
            if meta.get("audio_source"):
                f.audio_source = str(meta["audio_source"])
                f.audio_start = float(meta.get("audio_start") or 0.0)
                f.audio_end = meta.get("audio_end")
                f.audio_muted = False
                audio_duration = (float(f.audio_end) - f.audio_start) if f.audio_end is not None else self.timeline.probe_duration(f.audio_source)
                first, last, share, whole = part(meta, f.audio_start, f.audio_start + audio_duration)
                f.audio_start, f.audio_end = first, last
                slot = max(0.01, b_ms - a_ms) / 1000.0
                if (meta.get("replacement_kind") == "video" and audio_duration > 0
                        and meta.get("replacement_path") == meta.get("audio_source")):
                    # Видео со своим звуком идёт в обычном темпе, даже если оно
                    # короче фрагмента: иначе картинка разойдётся со звуком.
                    f.play_duration_override = audio_duration * share
                    f.speed = 1.0
                elif audio_duration > whole:
                    f.play_duration_override = max(f.play_duration_override or slot, audio_duration * share)
                    f.speed = slot / f.play_duration_override
            # Выравнивание сохраняется отдельным WAV с динамической кривой.
            # При удалении/ускорении звук всё равно должен оставаться нулевым.
            if (meta.get("level_audio_path") and
                    meta.get("delete_mode") not in {"cut", "accelerate", *SMOOTH_MODES}):
                f.audio_source = str(meta["level_audio_path"])
                level_duration = self.timeline.probe_duration(f.audio_source)
                if meta.get("audio_source"):   # выровнена звуковая замена
                    f.audio_start, f.audio_end = part(meta, 0.0, level_duration)[:2]
                else:   # часть фрагмента берёт свой участок WAV
                    interval_a = next(x[1] for x in metadata if x[3] is meta)
                    f.audio_start = (float(meta.get("level_offset_ms") or 0.0)
                                     + a_ms - interval_a) / 1000.0
                    f.audio_end = f.audio_start + (b_ms - a_ms) / 1000.0
                f.audio_muted = False
            if meta.get("gain_db") is not None:
                f.audio_gain_db = float(meta.get("gain_db", 0.0))
        return f

    def _refresh_derived(self, index: int, pieces: list):
        """Пересчитать выровненный звук и переходы, если изменилось то, из чего они сделаны."""
        layer = self.layers[index]
        marks = layer["marks_ms"]
        audio = None
        for a, b in zip(marks[:-1], marks[1:]):
            meta = layer["fragments"].get(_fragment_key(a, b))
            if not meta:
                continue
            smooth = meta.get("delete_mode") in SMOOTH_MODES
            if not (smooth or meta.get("level_audio_path")):
                continue
            content = levels.signature(pieces, a, b)
            if meta.get("level_audio_path"):
                key = (f"audio:{meta['audio_source']}:{meta.get('audio_start')}:{meta.get('audio_end')}"
                       if meta.get("audio_source") else content)
                if meta.get("level_key") and meta["level_key"] != key:
                    audio = audio or self._sequence_audio(pieces)
                    meta["level_audio_path"] = self._make_level_wav(*audio, meta, a, b, meta["level_pct"])[0]
                    meta["level_offset_ms"] = 0.0
                meta["level_key"] = key
            if smooth:
                path = meta.get("replacement_path")
                stale = meta.get("smooth_key") and meta["smooth_key"] != content
                meta["smooth_key"] = content
                if stale or (meta.get("smooth_replacement") and not (path and Path(path).exists())):
                    meta["smooth_dirty"] = True     # построим перед воспроизведением
                if meta.get("smooth_dirty") and index < self.current_class:
                    self._build_transition(index, a, b, pieces)     # нужен уровню выше

    def _sync_levels(self):
        """Пройти уровни снизу вверх: перенести метки и получить вход текущего."""
        pieces = [f.copy() for f in self.base_fragments]
        anchor = levels.from_pieces(pieces)
        fmt = None
        anchors = []
        self._burned_pieces: set = set()    # куски, где надписи уже в картинке
        for index, layer in enumerate(self.layers):
            anchors.append(anchor)
            if index:       # метки первого уровня ведут сами операции монтажа
                old = layer.get("anchor")
                if old and layer["marks_ms"] and not levels.same(old, anchor):
                    lost = levels.remap_layer(layer, old, anchor, _default_meta())
                    if index != self.current_class:
                        self._lost_fragments += lost
                if layer["marks_ms"]:
                    layer["anchor"] = [dict(e) for e in anchor]
                else:
                    layer.pop("anchor", None)
            if index <= self.current_class:
                self._refresh_derived(index, pieces)
            if index == self.current_class:
                self.view_fragments = pieces
            if index == len(self.layers) - 1 or not self._level_has_work(index):
                continue
            real = index < self.current_class      # нужны файлы, а не только длительности
            cues = None
            if real and not self.subtitles_hidden and self._cues:
                cues = [dict(c, start_ms=levels.move_point(anchors[0], anchor, c["start_ms"]),
                             end_ms=levels.move_point(anchors[0], anchor, c["end_ms"]))
                        for c in self._cues]
            self._fit_jobs = {}
            composed = self._compose(pieces, index, cues)
            if real and self._fit_jobs:
                if not self._build_fits(self._fit_jobs):
                    raise RuntimeError("Пересчёт замен отменён")
                self._fit_jobs = {}
                composed = self._compose(pieces, index, cues)
            if real and self._subs_jobs:
                for output, job in list(self._subs_jobs.items()):
                    self._burn().build(output, job, lambda: False)
                self._subs_jobs = {}
                composed = self._compose(pieces, index, cues)
            anchor = levels.through(anchor, composed)
            jobs: dict = {}
            if real:
                fmt = fmt or self._output_format()
            pieces = levels.flatten(composed, CACHE_DIR / "levels",
                                    fmt or {"has_video": False}, _infer_media_kind, jobs,
                                    self._burned_pieces)
            if real:
                (CACHE_DIR / "levels").mkdir(parents=True, exist_ok=True)
                self._materialize(jobs, fmt, index)
        self._anchors = anchors

    def _rebuild_engine_timeline(self):
        if not self.media_path and not self.base_fragments:
            return
        if self._syncing:
            return
        self._syncing = True
        try:
            if self._mark_drag_history and self.view_fragments:
                pass        # пока метку тащат, верхние уровни не трогаем
            else:
                try:
                    self._sync_levels()
                except Exception as exc:
                    failed = self.current_class + 1
                    self.current_class = 0
                    self._sync_class_header()
                    self._sync_levels()
                    self._reject_operation(f"Не удалось построить уровень {failed}, открыт первый.\n\n{exc}")
        finally:
            self._syncing = False
        if self._lost_fragments:
            count, self._lost_fragments = self._lost_fragments, 0
            self._notify_lost(count)
        self._refresh_cue_view()
        duration_ms = sum(f.duration for f in self.view_fragments) * 1000.0
        self.media_duration_ms = duration_ms
        old_cursor = min(self.cursor_ms, duration_ms) / 1000.0
        signature = tuple((f.source, round(f.start, 6), round(f.end, 6)) for f in self.view_fragments)
        changed = signature != self._view_signature
        if changed:
            self._view_signature = signature
            self._audio_cache = None; self._pause_display_threshold_fraction = None
            self._pause_rms_profile = None; self._embedding_cache = None
        widget = self.timeline_widget
        # Была видна вся запись — после изменения длины она должна остаться видна вся.
        whole_view = (widget.view_end > widget.view_start and widget.view_start <= 1e-3
                      and widget.view_end >= self.timeline.visual_duration() - 1e-3 > 0)
        self.timeline.clear()
        self._subs_jobs = {}
        cues = None if self.subtitles_hidden else self.subtitles
        self._fit_jobs = {}
        for f, _length in self._compose(self.view_fragments, self.current_class, cues):
            self.timeline.add_fragment(f)
        self.timeline.markers = [Marker(m/1000.0, "", "#F0C33C")
                                 for m in self.layers[self.current_class]["marks_ms"]]
        self.timeline._source_durations = {f.source: max(f.end, self.timeline._source_durations.get(f.source, 0.0))
                                           for f in self.timeline.fragments}
        if self._subs_jobs and not self._subs_building:
            QTimer.singleShot(0, self._build_subtitle_clips)
        if changed:
            start, end = widget.view_start, widget.view_end
            widget.set_waveform(self._build_project_waveform())
            total = max(self.timeline.visual_duration(), 0.2)
            if end > start:
                widget.view_start = min(start, max(0.0, total - 0.2))
                widget.view_end = min(max(end, widget.view_start + 0.2), total)
        if whole_view:
            widget.view_start, widget.view_end = 0.0, self.timeline.visual_duration()
        self._refresh_level_waveform()
        self.timeline_widget._fit_view_if_needed()
        self.timeline_widget.set_cursor_vis(min(old_cursor, self.timeline.visual_duration()))
        self.timeline_widget.update()
        self._update_status()
        # Декодируем PCM для воспроизведения в фоне уже после перестройки
        # монтажной последовательности, чтобы первое нажатие «Старт» не
        # запускало синхронный FFmpeg из GUI-потока.
        engine = getattr(self, "engine", None)
        if engine is not None:
            # Запускаем после возврата GUI в event loop: не конкурируем с
            # синхронной сборкой огибающей волны при открытии файла.
            QTimer.singleShot(0, engine.prepare_audio_cache)

    def _notify_lost(self, count: int):
        text = (f"На верхних уровнях исчезло фрагментов: {count} — материал под ними "
                "вырезан ниже. «Отменить» вернёт всё.")
        self.statusBar().showMessage(text, 10000)
        QTimer.singleShot(0, lambda: QMessageBox.information(self, "Уровни", text))

    def _work_above(self) -> bool:
        return any(self._level_has_work(i) for i in range(self.current_class + 1, len(self.layers)))

    @contextmanager
    def _final_view(self):
        """Временно открыть верхний уровень: его результат — это готовый файл."""
        if not self._work_above():
            yield
            return
        level, cursor = self.current_class, self.cursor_ms
        zoom = self.timeline_widget.view_start, self.timeline_widget.view_end
        self.current_class = len(self.layers) - 1
        try:
            self._rebuild_engine_timeline()
            if self.current_class != len(self.layers) - 1:
                raise RuntimeError("Не все уровни посчитаны, экспорт остановлен.")
            yield
        finally:
            self.current_class = level
            self._sync_class_header()
            self.cursor_ms = cursor
            self._rebuild_engine_timeline()
            self.timeline_widget.view_start, self.timeline_widget.view_end = zoom
            self._refresh_frame()

    def _to_base(self, view_ms: float, left: bool = False) -> float:
        """Время текущего уровня -> время исходной последовательности."""
        if self.current_class == 0 or not self._anchors:
            return float(view_ms)
        view, base = self._anchors[self.current_class], self._anchors[0]
        found = levels.content_at(view, view_ms, left)
        if found is None:
            return float(view_ms)
        at = levels.place(base, found[1], found[2], view_ms, left)
        return float(view_ms) if at is None else at

    def _lower_fragment_at(self, base_ms: float) -> int | None:
        """Номер нижнего уровня, внутри изменённого фрагмента которого лежит точка."""
        for index in range(1, self.current_class):   # первый уровень разрезаем сами
            t = levels.move_point(self._anchors[0], self._anchors[index], base_ms)
            marks = self.layers[index]["marks_ms"]
            for a, b in zip(marks[:-1], marks[1:]):
                meta = self.layers[index]["fragments"].get(_fragment_key(a, b), {})
                if a + 1 < t < b - 1 and any(meta.get(k) for k in (
                        "delete_mode", "audio_source", "replacement_path", "level_audio_path")):
                    return index
        return None

    def set_replacement_provider(self, callback: Callable[[dict], Any] | None):
        self._replacement_provider = callback

    def _request_smoothing_replacement(self, info: dict):
        payload = {"reason": "smoothing", "start_ms": info.get("start_ms"),
                   "end_ms": info.get("end_ms"), "class_index": info.get("class_index", self.current_class),
                   "fragment": copy.deepcopy(info)}
        old = self._get_meta(int(payload["class_index"]), float(payload["start_ms"]), float(payload["end_ms"]))
        old.pop("smooth_dirty", None)
        if old.get("smooth_replacement"):
            old.update(replacement_path=None, smooth_replacement=False)
        self.replacementRequested.emit(payload)
        if self._replacement_provider is None:
            return None
        try:
            result = self._replacement_provider(payload)
            if result:
                if isinstance(result, (str, Path)):
                    path, kind = str(result), "auto"
                elif isinstance(result, dict) and result.get("path"):
                    path, kind = str(result["path"]), str(result.get("kind", "auto"))
                else:
                    return result
                path = str(Path(path).resolve())
                if not Path(path).exists():
                    raise FileNotFoundError(path)
                kind = _infer_media_kind(path) if kind == "auto" else kind
                meta = self._get_meta(int(payload["class_index"]),
                                      float(payload["start_ms"]), float(payload["end_ms"]))
                if kind == "audio":
                    meta["audio_source"] = path
                    meta["audio_start"] = 0.0
                    dur = self.timeline.probe_duration(path)
                    meta["audio_end"] = dur if dur > 0 else None
                else:
                    meta["replacement_path"] = path
                    meta["replacement_kind"] = kind
                    meta["replacement_start"] = 0.0
                    dur = self.timeline.probe_duration(path)
                    meta["replacement_end"] = dur if dur > 0 else None
                meta["smooth_replacement"] = True
                self._rebuild_engine_timeline()
            return result
        except Exception as exc:
            self.statusBar().showMessage(f"Запрос замены сглаживания не выполнен: {exc}", 6000)
            return None

    # --- playback / cursor / navigation -----------------------------------
    def _on_engine_position(self, t_vis: float):
        # Этот слот вызывается примерно 60 раз/с. Здесь обновляем только
        # графический playhead; тяжёлую панель фрагмента — лишь при переходе
        # через границу размеченного фрагмента. Текстовые поля обновляет
        # отдельный 50-мс таймер.
        self.cursor_ms = t_vis * 1000.0
        self.timeline_widget.set_cursor_vis(t_vis)
        info = self.get_fragment_info(self.cursor_ms)
        key = None if not info else (
            self.current_class,
            round(float(info["start_ms"]), 3),
            round(float(info["end_ms"]), 3),
        )
        # Не обновляем тяжёлую панель фрагмента во время аудиовоспроизведения.
        # При наличии меток переход через каждую из них меняет fragment key;
        # массовое обновление виджетов в том же GUI-потоке, где работает
        # QTimer аудиоподачи, может задержать заполнение буфера QAudioSink.
        if (key != getattr(self, "_last_panel_fragment_key", None)
                and not self.engine.is_playing):
            self._update_fragment_panel()

    def _on_playing_changed(self, playing: bool):
        self.timeline_widget.set_playing(playing)
        self.btn_play.setText("⏸" if playing else ("…" if self.engine.is_preparing else "▶"))
        # После остановки синхронизируем панель с последним положением курсора.
        if not playing:
            self._update_fragment_panel()

    def _on_engine_preparing_changed(self, preparing: bool):
        if not self.engine.is_playing:
            self.btn_play.setText("…" if preparing else "▶")
        if preparing:
            self.statusBar().showMessage("Подготовка аудио к воспроизведению…")
        elif self.statusBar().currentMessage().startswith("Подготовка аудио"):
            self.statusBar().clearMessage()

    def _on_engine_error(self, message: str):
        self.statusBar().showMessage(f"VideoEngine: {message}", 7000)

    def _on_seek_requested(self, t_vis: float):
        self.engine.show_frame_at_vis(t_vis)
        self.cursor_ms = t_vis * 1000.0
        self._refresh_cursor_readout(); self._update_fragment_panel(); self._update_status()

    def _on_click_while_playing(self):
        self.engine.pause()

    def set_cursor_ms(self, value: float, center: bool = False):
        if not self.media_path: return
        value = min(max(0.0, float(value)), self.timeline.visual_duration() * 1000.0)
        self.cursor_ms = value
        self.engine.show_frame_at_vis(value / 1000.0)
        self.timeline_widget.set_cursor_vis(value / 1000.0)
        if not center and (value / 1000.0 < self.timeline_widget.view_start or
                           value / 1000.0 > self.timeline_widget.view_end):
            span = max(0.2, self.timeline_widget.view_end - self.timeline_widget.view_start)
            total = max(span, self.timeline.visual_duration())
            start = min(max(0.0, value / 1000.0 - span * 0.15), max(0.0, total - span))
            self.timeline_widget.view_start = start
            self.timeline_widget.view_end = min(total, start + span)
        if center:
            span = max(0.2, self.timeline_widget.view_end - self.timeline_widget.view_start)
            self.timeline_widget.view_start = max(0.0, value / 1000.0 - span / 2.0)
            self.timeline_widget.view_end = min(self.timeline.visual_duration(), self.timeline_widget.view_start + span)
        self._refresh_cursor_readout(); self._update_fragment_panel(); self._update_status()

    def toggle_play(self):
        if not self.media_path: return
        if self.engine.has_pending_play:
            # Повторное нажатие отменяет ожидающий запуск; фоновое декодирование
            # может завершиться и прогреть кэш для следующего старта.
            self.engine.cancel_pending_play()
            return
        if self.engine.is_playing:
            self.engine.pause()
        else:
            if self.cursor_ms >= self.timeline.visual_duration() * 1000.0 - 1:
                self.set_cursor_ms(0.0)
            if not self._ensure_derived(self.cursor_ms):
                return
            self.engine.play_from_vis(self.cursor_ms / 1000.0)

    def jump_to_start(self):
        if self.media_path:
            self.engine.pause(); self.set_cursor_ms(0.0, True)

    def play_fragment(self):
        """Проиграть целиком фрагмент активного класса под курсором.

        Timeline может содержать дополнительные внутренние границы из других
        классов или из склеенных файлов. Поэтому диапазон берётся из разметки
        активного класса, а движок проигрывает все пересекающиеся сегменты.
        """
        if not self.media_path:
            return
        info = self.get_fragment_info(self.cursor_ms)
        if not info:
            self.statusBar().showMessage("Под курсором нет размеченного фрагмента.", 3000)
            return
        if not self._ensure_derived(float(info["start_ms"]), float(info["end_ms"])):
            return
        started = self.engine.play_visual_range(
            float(info["start_ms"]) / 1000.0,
            float(info["end_ms"]) / 1000.0,
        )
        if not started and not MPV_AVAILABLE:
            self.statusBar().showMessage("Воспроизведение недоступно: не подключён libmpv.", 5000)

    def _speed_changed(self, _index: int):
        if not hasattr(self, "engine"):
            return
        speed = float(self.speed_combo.currentData() or 1.0)
        self.settings.playback_speed = speed
        self.engine.set_speed(speed)
        self.settings_store.save(self.settings)

    def _select_playback_speed(self, speed: float):
        """Синхронизировать экранный выбор скорости, настройки и движок."""
        requested = min(3.0, max(0.1, float(speed)))
        index = self.speed_combo.findData(requested)
        if index < 0:
            # Если внешняя команда передала скорость, которой нет в списке,
            # выбираем ближайший доступный пункт, чтобы UI отражал реальную.
            index = min(
                range(self.speed_combo.count()),
                key=lambda i: abs(float(self.speed_combo.itemData(i)) - requested),
            )
        self.speed_combo.setCurrentIndex(index)
        # currentIndexChanged не вызывается, если пункт уже был выбран.
        self._speed_changed(index)
        return float(self.speed_combo.currentData() or 1.0)

    def _refresh_cursor_readout(self):
        if not self.media_path: return
        # Keep the playhead visible during playback and after button navigation.
        widget = self.timeline_widget
        pos = max(0.0, float(self.cursor_ms) / 1000.0)
        if pos < widget.view_start or pos > widget.view_end:
            span = max(0.2, widget.view_end - widget.view_start)
            total = max(span, self.timeline.visual_duration())
            start = min(max(0.0, pos - span * 0.15), max(0.0, total - span))
            widget.view_start = start
            widget.view_end = min(total, start + span)
            widget.update()
        self.update_cursor_label(self._last_mouse_ms)

    def update_cursor_label(self, mouse_ms: float | None):
        self._last_mouse_ms = mouse_ms
        if not self.media_path:
            self.cursor_label.setText("позиция: --:--:--.--- | курсор: --:--:--.---"); return
        position = self.cursor_ms if mouse_ms is None else mouse_ms
        output_position = self._visual_to_output_ms(position)
        mouse_text = _hms(mouse_ms) if mouse_ms is not None else _hms(position)
        self.cursor_label.setText(f"позиция: {_hms(position)} | курсор: {mouse_text} → {_hms(output_position)}")

    def _visual_to_output_ms(self, visual_ms: float) -> float:
        idx, local, _ = self.timeline.vis_to_fragment(float(visual_ms) / 1000.0)
        if idx < 0: return 0.0
        mapped = self.timeline.fragment_to_playback(idx, local)
        if mapped is not None: return mapped * 1000.0
        total = 0.0
        for i, f in enumerate(self.timeline.fragments[:idx]):
            if not f.muted: total += f.playback_duration
        return total * 1000.0

    def _update_status(self):
        if not self.media_path: return
        output_duration = self.timeline.total_duration() * 1000.0
        cut_ms = max(0.0, self.timeline.visual_duration() * 1000.0 - output_duration)
        model = self.settings.embedding_model.split("/")[-1]
        self.statusBar().showMessage(
            f"Полная длина: {_hms(self.timeline.visual_duration()*1000)} | "
            f"После обработки: {_hms(output_duration)} | Сокращение: {_hms(cut_ms)} | "
            f"Эмбеддинг: {model}, слой {self.settings.embedding_layer}, "
            f"окно {self.settings.embedding_window_ms} мс / шаг {self.settings.embedding_step_ms} мс")

    def _remember_splitter(self, *_):
        try:
            self.settings.video_height = int(self.video_container.height())
        except Exception: pass

    # --- fragment panel / durations ---------------------------------------
    def _update_fragment_panel(self):
        info = self.get_fragment_info()
        self._last_panel_fragment_key = None if not info else (
            self.current_class,
            round(float(info["start_ms"]), 3),
            round(float(info["end_ms"]), 3),
        )
        if not info:
            self.fragment_info.setText("Нет фрагмента под курсором")
            self.flag_selected.blockSignals(True); self.flag_selected.setChecked(False); self.flag_selected.blockSignals(False)
            self.flag_pause.blockSignals(True); self.flag_pause.setChecked(False); self.flag_pause.blockSignals(False)
            self.duration_spin.setVisible(False)
            self.btn_source_duration.setVisible(False)
            if self.level_panel:
                self.level_panel.set_info("Нет фрагмента под курсором")
            self._sync_fragment_controls(None)
            return
        m = info["meta"]
        deleted = m.get("delete_mode")
        elsewhere = info["deleted_elsewhere"]
        flags = []
        if m.get("selected"): flags.append("Выбран")
        if m.get("pause"): flags.append("pause")
        if deleted: flags.append("Удалён / " + DELETE_MODES[deleted]["title"])
        if elsewhere: flags.append("Удалён в другом классе")
        if m.get("level_pct") is not None: flags.append(f"Уровень {m['level_pct']:.1f}%")
        if m.get("replacement_path") or m.get("audio_source"): flags.append("Есть замена")
        self.fragment_info.setText(
            f"Фрагмент {info['index']+1}: {_hms(info['start_ms'])} – {_hms(info['end_ms'])} "
            f"({info['duration_ms']:.0f} мс) | " + (", ".join(flags) if flags else "Без флагов"))
        self.flag_selected.blockSignals(True); self.flag_selected.setChecked(bool(m.get("selected"))); self.flag_selected.blockSignals(False)
        self.flag_pause.blockSignals(True); self.flag_pause.setChecked(bool(m.get("pause"))); self.flag_pause.blockSignals(False)
        target = m.get("target_duration_ms")
        self.duration_spin.setVisible(bool(deleted and deleted != "cut"))
        self.btn_source_duration.setVisible(bool(target))
        if target:
            self.duration_spin.blockSignals(True); self.duration_spin.setValue(float(target)); self.duration_spin.blockSignals(False)
        index = self.delete_mode.findData(deleted or self.settings.pause_mode)
        if index >= 0: self.delete_mode.setCurrentIndex(index)
        if self.level_panel:
            self.level_panel.set_info("Уровень не задан" if m.get("level_pct") is None else f"Целевой уровень: {m['level_pct']:.1f}%")
        self._sync_fragment_controls(info)
        self.timeline_widget.update()

    def _sync_fragment_controls(self, info: dict | None):
        """Enable fragment commands only when the cursor identifies a fragment."""
        available = bool(self.media_path and info)
        meta = info.get("meta", {}) if info else {}
        deleted = bool(meta.get("delete_mode"))

        # A paste operation is position-based and does not require a selected
        # source fragment. All other commands operate on the fragment under
        # the current cursor.
        controls = {
            "btn_delete": available,
            "btn_restore": available and deleted,
            "flag_selected": available,
            "flag_pause": available,
            "delete_mode": available,
            "btn_apply_duration": available and meta.get("delete_mode") in {"accelerate", *SMOOTH_MODES},
            "duration_spin": available and meta.get("delete_mode") in {"accelerate", *SMOOTH_MODES},
            "btn_source_duration": available and meta.get("target_duration_ms") is not None,
            "btn_replace_file": available,
            "btn_cut_fragment": available,
            "btn_copy_fragment": available,
            "btn_paste_fragment": bool(self.media_path and self._fragment_clipboard),
            "btn_fragment": available,
        }
        for name, enabled in controls.items():
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(bool(enabled))

        if self.level_panel is not None:
            for w in (self.level_panel.target, self.level_panel.apply_btn, self.level_panel.record_btn):
                w.setEnabled(available)

        for mode, action in getattr(self, "delete_mode_actions", {}).items():
            action.setChecked(meta.get("delete_mode") == mode)

        if hasattr(self, "fragment_actions"):
            states = {
                "delete": available,  # режим можно сменить и у удалённого
                "restore": available and deleted,
                "replace_file": available,
                "record": available,
                "save": available,
                "cut": available,
                "copy": available,
                "paste": bool(self.media_path and self._fragment_clipboard),
            }
            for name, enabled in states.items():
                action = self.fragment_actions.get(name)
                if action is not None:
                    action.setEnabled(bool(enabled))

    @undoable("Изменить длительность сглаживания")
    def change_fragment_duration(self):
        info = self.get_fragment_info()
        if not info or info["meta"].get("delete_mode") not in {"accelerate", *SMOOTH_MODES}: return
        # Ускорение не может удлинить фрагмент.
        value = min(float(self.duration_spin.value()), float(info["duration_ms"]))
        current = info["meta"].get("target_duration_ms")
        if current is not None and abs(float(current) - value) < 0.5:
            self._update_fragment_panel(); return
        meta = self._get_meta(self.current_class, info["start_ms"], info["end_ms"])
        meta["target_duration_ms"] = value
        if meta.get("delete_mode") in SMOOTH_MODES: self._request_smoothing_replacement(info)
        self._rebuild_engine_timeline(); self._sync_waveform_duration()
        self._update_fragment_panel(); self._update_status()

    @undoable("Исходная длительность")
    def restore_source_duration(self):
        info = self.get_fragment_info()
        if not info: return
        meta = self._get_meta(self.current_class, info["start_ms"], info["end_ms"])
        meta["target_duration_ms"] = float(info["duration_ms"])
        if meta.get("delete_mode") in SMOOTH_MODES: self._request_smoothing_replacement(info)
        self._rebuild_engine_timeline(); self._sync_waveform_duration()
        self._update_fragment_panel(); self._update_status()

    # --- wave context menu -------------------------------------------------
    def show_wave_context_menu(self, time_ms: float, mark_index: int, global_pos):
        menu = QMenu(self)
        if mark_index >= 0:
            act = menu.addAction("Удалить метку")
            act.triggered.connect(lambda: self._delete_mark(mark_index))
        else:
            act_start = menu.addAction("Старт")
            act_start.triggered.connect(lambda: self._start_from_context(time_ms))
            speed = QComboBox()
            for s in SPEED_VALUES:
                speed.addItem(f"{s:g}×", s)
            speed.setCurrentIndex(speed.findData(float(self.speed_combo.currentData() or 1.0)))
            speed.activated.connect(lambda _i: (menu.close(), self._start_at_speed(time_ms, speed.currentData())))
            self._add_menu_row(menu, "Старт со скоростью", speed)
            act_mark = menu.addAction("Пометка")
            act_mark.triggered.connect(lambda: (self.set_cursor_ms(time_ms), self.add_mark()))
        menu.addAction("Отметить начало файла").triggered.connect(lambda: self.mark_file_start())
        menu.addAction("Отметить конец файла").triggered.connect(lambda: self.mark_file_end())

        # Fragment actions are available whenever the right-click position is
        # inside a fragment, including clicks on a boundary marker itself.
        info = self.get_fragment_info(time_ms)
        if info:
            menu.addSeparator()
            act_sel = menu.addAction("Выбран")
            act_sel.setCheckable(True)
            act_sel.setChecked(info["meta"].get("selected", False))
            act_sel.triggered.connect(lambda checked: self._set_flag_at(time_ms, "selected", checked))
            act_pause = menu.addAction("pause")
            act_pause.setCheckable(True)
            act_pause.setChecked(info["meta"].get("pause", False))
            act_pause.triggered.connect(lambda checked: self._set_flag_at(time_ms, "pause", checked))
            mark_delete = menu.addAction("Пометить на удаление")
            mark_delete.triggered.connect(lambda: self._set_delete_at(time_ms, "cut"))
            del_menu = menu.addMenu("Режим удаления")
            current_mode = info["meta"].get("delete_mode")
            duration = QDoubleSpinBox()
            duration.setRange(30, max(30.0, float(info["duration_ms"])))
            duration.setDecimals(0); duration.setSuffix(" мс")
            duration.setValue(float(info["meta"].get("target_duration_ms")
                                    or self._target_duration_for(info["meta"])))
            initial = duration.value()

            def chosen_duration():
                duration.interpretText()  # набранное, но ещё не подтверждённое число
                return duration.value() if duration.value() != initial else None

            for mode, spec in DELETE_MODES.items():
                action = del_menu.addAction(spec["title"])
                action.setCheckable(True)
                action.setChecked(current_mode == mode)
                action.triggered.connect(lambda checked=False, m=mode:
                                         self._set_delete_at(time_ms, m, chosen_duration()))
            del_menu.addSeparator()

            def apply_duration():
                duration.interpretText()
                mode = current_mode if current_mode in {"accelerate", *SMOOTH_MODES} else "accelerate"
                value = duration.value()
                del_menu.close(); menu.close()
                self._set_delete_at(time_ms, mode, value)

            apply_button = QPushButton("Применить")
            apply_button.clicked.connect(apply_duration)
            self._add_menu_row(del_menu, "Длительность", duration, apply_button)
            restore = menu.addAction("Вернуть")
            restore.setEnabled(bool(current_mode))
            restore.triggered.connect(lambda: self._run_fragment_command_at(
                time_ms, lambda: self.set_fragment_flags(deleted=False)))
            menu.addSeparator()
            play = menu.addAction("Воспроизвести фрагмент")
            play.triggered.connect(lambda: self._play_fragment_at(time_ms))
            replace_file = menu.addAction("Заменить файлом…")
            replace_file.triggered.connect(lambda: self._choose_replacement_file_at(time_ms))
            record = menu.addAction("Заменить записью…")
            record.triggered.connect(lambda: self._record_replace_at(time_ms))
            speech = menu.addAction("Вставить прочитанный текст…")
            speech.triggered.connect(lambda: self.insert_read_text(time_ms))
            cut = menu.addAction("Вырезать фрагмент")
            cut.triggered.connect(lambda: self._cut_fragment_at(time_ms))
            copy_action = menu.addAction("Копировать фрагмент")
            copy_action.triggered.connect(lambda: self._copy_fragment_at(time_ms))
            save_action = menu.addAction("Сохранить фрагмент как файл…")
            save_action.triggered.connect(lambda: self._run_fragment_command_at(
                time_ms, self.save_fragment_dialog))
        elif self.media_path:
            menu.addSeparator()
            speech = menu.addAction("Вставить прочитанный текст…")
            speech.triggered.connect(lambda: self.insert_read_text(time_ms))
        menu.exec(global_pos)

    def _start_from_context(self, t_ms: float):
        if not self.media_path:
            return
        # Запуск напрямую с указанной позиции. Не вызываем set_cursor_ms(),
        # поскольку он предварительно загружает кадр в paused-состоянии и
        # может перебить первый loadfile команды воспроизведения.
        if not self._ensure_derived(float(t_ms)):
            return
        self.engine.play_from_vis(float(t_ms) / 1000.0)

    def _start_at_speed(self, t_ms: float, speed: float):
        if not self.media_path:
            return
        self._select_playback_speed(speed)
        if not self._ensure_derived(float(t_ms)):
            return
        self.engine.play_from_vis(float(t_ms) / 1000.0)

    def _set_flag_at(self, t_ms: float, name: str, value: bool):
        return self._run_fragment_command_at(
            t_ms, lambda: self.set_fragment_flags(**{name: value})
        )

    def _add_menu_row(self, menu: QMenu, title: str, *widgets: QWidget):
        """Строка меню с подписью и полями выбора."""
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(12, 3, 12, 3)
        layout.addWidget(QLabel(title))
        for widget in widgets:
            layout.addWidget(widget)
        action = QWidgetAction(menu)
        action.setDefaultWidget(row)
        menu.addAction(action)

    def _prepare_menu_duration(self):
        info = self.get_fragment_info()
        if not info: return
        self.menu_duration.setRange(30, max(30.0, float(info["duration_ms"])))
        self.menu_duration.setValue(float(info["meta"].get("target_duration_ms")
                                          or self._target_duration_for(info["meta"])))
        self._menu_duration_initial = self.menu_duration.value()

    def _menu_delete(self, mode: str):
        self.menu_duration.interpretText()
        value = self.menu_duration.value()
        self._set_delete_at(self.cursor_ms, mode,
                            value if value != self._menu_duration_initial else None)

    def _menu_apply_duration(self):
        info = self.get_fragment_info()
        if not info: return
        self.menu_duration.interpretText()
        mode = info["meta"].get("delete_mode")
        self._set_delete_at(self.cursor_ms, mode if mode in {"accelerate", *SMOOTH_MODES} else "accelerate",
                            self.menu_duration.value())

    @undoable("Удаление фрагмента")
    def _set_delete_at(self, t_ms: float, mode: str, duration_ms: float | None = None):
        def command():
            info = self.get_fragment_info()
            self.set_fragment_flags(deleted=True, delete_mode=mode)
            if info and duration_ms is not None and mode in {"accelerate", *SMOOTH_MODES}:
                # Фрагмент запомнен до перестроения: после сжатия под курсором может быть другой.
                meta = self._get_meta(self.current_class, info["start_ms"], info["end_ms"])
                meta["target_duration_ms"] = min(float(duration_ms), float(info["duration_ms"]))
                if mode in SMOOTH_MODES:
                    self._request_smoothing_replacement({**info, "meta": copy.deepcopy(meta)})
                self._rebuild_engine_timeline(); self._sync_waveform_duration(); self._update_status()

        return self._run_fragment_command_at(t_ms, command)

    def _run_fragment_command_at(self, t_ms: float, callback: Callable[[], Any]):
        old_cursor = self.cursor_ms
        self.cursor_ms = float(t_ms)
        try:
            return callback()
        finally:
            self.cursor_ms = old_cursor
            self._update_fragment_panel()

    def _choose_replacement_file_at(self, t_ms: float):
        return self._run_fragment_command_at(t_ms, self._choose_replacement_file)

    def _record_replace_at(self, t_ms: float):
        return self._run_fragment_command_at(t_ms, self.record_replace)

    def _cut_fragment_at(self, t_ms: float):
        self.cursor_ms = float(t_ms)
        return self.cut_fragment()

    def _copy_fragment_at(self, t_ms: float):
        return self._run_fragment_command_at(t_ms, self.copy_fragment)

    def _play_fragment_at(self, t_ms: float):
        self.cursor_ms = float(t_ms)
        return self.play_fragment()

    # --- navigation --------------------------------------------------------
    def navigate_fragment(self, direction: int):
        layer = self.layers[self.current_class]
        candidates = []
        for i, (a, b) in enumerate(zip(layer["marks_ms"][:-1], layer["marks_ms"][1:])):
            meta = layer["fragments"].get(_fragment_key(a, b), {})
            if meta.get("selected") or meta.get("delete_mode"):
                candidates.append((a, b))
        if not candidates:
            candidates = list(zip(layer["marks_ms"][:-1], layer["marks_ms"][1:]))
        if not candidates: return
        if direction > 0:
            target = next((a for a, b in candidates if a > self.cursor_ms + 1), candidates[0])
        else:
            prev = [a for a, b in candidates if a < self.cursor_ms - 1]
            target = prev[-1] if prev else candidates[-1][0]
        self.set_cursor_ms(target)

    def jump_fragment_start(self):
        info = self.get_fragment_info()
        if info: self.set_cursor_ms(info["start_ms"])
        else:
            marks = self.layers[self.current_class]["marks_ms"]
            prev = [m for m in marks if m <= self.cursor_ms]
            if prev: self.set_cursor_ms(prev[-1])

    def jump_fragment_end(self):
        info = self.get_fragment_info()
        if info: self.set_cursor_ms(info["end_ms"])
        else:
            marks = self.layers[self.current_class]["marks_ms"]
            nxt = [m for m in marks if m >= self.cursor_ms]
            if nxt: self.set_cursor_ms(nxt[0])

    def navigate_pause(self, direction: int):
        if not self._last_pauses: return
        points = [p.start_ms for p in self._last_pauses]
        if direction > 0:
            target = next((x for x in points if x > self.cursor_ms + 1), points[0])
        else:
            prev = [x for x in points if x < self.cursor_ms - 1]
            target = prev[-1] if prev else points[-1]
        self.set_cursor_ms(target)

    # --- pauses ------------------------------------------------------------
    def _pause_settings_changed(self, level: float, keep: float, mode: str):
        old_values = (self.settings.pause_level_pct, self.settings.pause_keep_ms, self.settings.pause_mode)
        new_values = (float(level), float(keep), str(mode))
        self.settings.pause_level_pct = float(level)
        self._pause_display_threshold_fraction = None
        # Новый уровень или длительность: выключаем показ, волна снова обычная.
        if old_values[:2] != new_values[:2] and self.pause_panel:
            self.pause_panel.show_level.setChecked(False)
        if old_values != new_values:
            self._last_pauses = []
            self._last_pause_markings = []
            if self.pause_panel:
                self.pause_panel.status.setText("Параметры изменены — выполните разметку заново")
                self.pause_panel.status.setToolTip(
                    "Предыдущий предпросмотр сброшен, потому что порог или минимальная длительность изменились."
                )
        self.settings.pause_keep_ms = float(keep)
        self.settings.pause_mode = str(mode)
        self._sync_delete_mode()
        self.settings_store.save(self.settings)
        # При изменении параметров повторно запрашиваем внешний материал для
        # уже помеченных сглаживанием интервалов.
        for li, layer in enumerate(self.layers):
            for (a, b), meta in self._unpack_meta(layer["fragments"]).items():
                if meta.get("delete_mode") in SMOOTH_MODES:
                    self._request_smoothing_replacement({"class_index": li, "start_ms": a,
                                                         "end_ms": b, "meta": copy.deepcopy(meta)})
        self._rebuild_engine_timeline(); self._update_status()
        self._refresh_pause_level()

    def _sync_delete_mode(self):
        """«Удалить выбранные» должно применять тот же режим, что выбран для пауз."""
        index = self.delete_mode.findData(self.settings.pause_mode)
        if index >= 0:
            self.delete_mode.setCurrentIndex(index)

    def _compute_pause_display_threshold_fraction(self, samples: np.ndarray, sample_rate: int) -> float:
        """Положение порога в шкале RMS-профиля (0..1), той же, что у детектора."""
        threshold, reference_rms, _peak_amplitude = pause_threshold_info(
            samples, sample_rate, self.settings.pause_level_pct,
            self.settings.pause_frame_ms)
        if reference_rms <= 1e-10:
            return 0.0
        return min(1.0, max(0.0, threshold / reference_rms))

    def _ensure_pause_rms_profile(self, samples: np.ndarray | None = None,
                                  sample_rate: int | None = None):
        if self._pause_rms_profile is not None:
            return
        if samples is None or sample_rate is None:
            samples, sample_rate = self._get_audio_cache()
        self._pause_rms_profile = pause_rms_profile(
            samples, sample_rate, self.settings.pause_frame_ms)

    def _set_pause_auto(self, on: bool):
        self.settings.pause_auto_mode = bool(on)
        self.settings_store.save(self.settings)
        self.statusBar().showMessage("Автовыбор режима пауз " + ("включён" if on else "выключен"), 4000)

    def _auto_pause_mode(self, start_ms: float, end_ms: float, gpu: bool, fallback: str) -> str:
        frames = []
        for t in (start_ms, end_ms):
            acc = 0.0
            for base in self.view_fragments:
                length = base.duration * 1000.0
                if t < acc + length or base is self.view_fragments[-1]:
                    break
                acc += length
            if not self._is_picture(base.source):
                return fallback                      # нет картинки — режим из панели
            frames.append(autopause.frame(base.source, base.start + min((t - acc) / 1000.0, base.duration)))
        QApplication.processEvents()
        return autopause.choose(*frames, gpu)

    @undoable("Пометить паузы")
    def mark_pauses(self):
        if not self.media_path: return
        layer = self.layers[self.current_class]
        replace = False
        if layer["marks_ms"]:
            answer = QMessageBox.question(self, "Метки уже есть",
                "Заменить существующие метки?\nВыберите «Нет», чтобы добавить новые.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Cancel: return
            replace = answer == QMessageBox.StandardButton.Yes
        try:
            self.statusBar().showMessage("Анализ пауз…")
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            audio, sr = self._get_audio_cache()
            pauses = find_pauses(audio, sr, self.settings.pause_level_pct,
                                 min_pause_ms=self.settings.pause_keep_ms,
                                 frame_ms=self.settings.pause_frame_ms,
                                 merge_gap_ms=self.settings.pause_merge_gap_ms)
            duration = len(audio) * 1000.0 / max(1, sr)
            self._last_pauses = pauses
            mode = self.settings.pause_mode
            self._sync_delete_mode()
            auto = self.settings.pause_auto_mode
            gpu = auto and smoother.has_gpu()
            chosen: dict = {}
            markings = make_pause_markings(pauses, "accelerate" if auto else mode, self.settings.pause_keep_ms,
                                           self.settings.pause_safety_margin_ms, duration)
            self._last_pause_markings = list(markings)
            threshold, reference_rms, _peak = pause_threshold_info(
                audio, sr, self.settings.pause_level_pct, self.settings.pause_frame_ms)
            if self.pause_panel:
                self.pause_panel.status.setText(
                    f"Найдено: {len(pauses)} · меток: {len(markings)}")
                self.pause_panel.status.setToolTip(
                    f"Анализ завершён. Порог RMS: {threshold:.6f}; опорный RMS: {reference_rms:.6f}. "
                    "На таймлайне будут видны только интервалы, реально отмеченные как паузы."
                )
            self.timeline_widget.update()
            if not markings:
                self.statusBar().showMessage("Паузы найдены, но после защитных отступов нечего размечать.", 5000)
                return
            old_marks = list(layer["marks_ms"]); old_meta = copy.deepcopy(layer["fragments"])
            if replace:
                layer["marks_ms"] = []; layer["fragments"] = {}
            for item in markings:
                layer["marks_ms"].extend([item.start_ms, item.end_ms])
            layer["marks_ms"] = sorted(set(round(x, 2) for x in layer["marks_ms"]))
            self._reconcile_layer(layer, old_marks, old_meta if not replace else {})
            # «Вырезка»: паузы остаются слышимыми до явной команды удаления.
            # «Ускорение» и «Сглаживание» применяются сразу.
            # Существующие границы могут делить найденную паузу на несколько
            # фрагментов. Отмечаем каждую получившуюся часть внутри диапазона,
            # а не только точную пару start/end — иначе часть пауз терялась.
            smoothing: list[dict] = []
            for a, b in zip(layer["marks_ms"][:-1], layer["marks_ms"][1:]):
                item = next((m for m in markings
                             if a >= m.start_ms - 0.01 and b <= m.end_ms + 0.01), None)
                if item is not None:
                    meta = self._get_meta(self.current_class, a, b)
                    was_pause = bool(meta.get("pause"))
                    meta["selected"] = True
                    meta["pause"] = True
                    # Ручную вырезку обычного фрагмента не трогаем.
                    manual_cut = not was_pause and meta.get("delete_mode") == "cut"
                    fallback = mode
                    if auto:
                        key = (item.start_ms, item.end_ms)
                        if key not in chosen:
                            chosen[key] = self._auto_pause_mode(*key, gpu, fallback)
                        mode = chosen[key]
                    if auto and mode == "cut" and not manual_cut:
                        meta["delete_mode"] = "cut"
                        meta["target_duration_ms"] = None
                    elif mode in {"accelerate", *SMOOTH_MODES} and not manual_cut:
                        self._supersede(meta, "squeeze")
                        # Если паузу делят старые метки, цель делится пропорционально.
                        share = (b - a) / max(1.0, item.end_ms - item.start_ms)
                        meta["delete_mode"] = mode
                        meta["target_duration_ms"] = item.target_duration_ms * share
                        if mode in SMOOTH_MODES:
                            smoothing.append({"class_index": self.current_class, "start_ms": a,
                                              "end_ms": b, "meta": copy.deepcopy(meta)})
                    elif mode == "cut" and meta.get("delete_mode") in {"accelerate", *SMOOTH_MODES}:
                        meta["delete_mode"] = None
                        meta["target_duration_ms"] = None
                    mode = fallback
            for request in smoothing:
                self._request_smoothing_replacement(request)
            self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()
            if self.pause_panel:
                self.pause_panel.status.setText(
                    f"Найдено: {len(pauses)} · меток: {len(markings)}")
            self.timeline_widget.update()
            report = ", ".join(f"{DELETE_MODES[m]['title']}: {list(chosen.values()).count(m)}"
                               for m in dict.fromkeys(chosen.values()))
            self.statusBar().showMessage(f"Паузы размечены: {len(markings)}" + (f" ({report})" if report else ""), 8000)
        except Exception as exc:
            QApplication.changeOverrideCursor(Qt.CursorShape.ArrowCursor)
            QMessageBox.warning(self, "Анализ пауз", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    # --- clusters / similarity groups -------------------------------------
    def _embedding_cache_path(self) -> Path:
        """Уникальный кэш для исходников, монтажной последовательности и параметров модели."""
        if not self.media_path:
            raise RuntimeError("Файл не открыт")
        sources = []
        for fragment in self.view_fragments:
            source = Path(fragment.source)
            try:
                stat = source.stat()
                signature = [stat.st_size, stat.st_mtime_ns]
            except OSError:
                signature = None
            sources.append({"source": str(source.resolve()), "signature": signature,
                            "start": round(float(fragment.start), 6),
                            "end": round(float(fragment.end), 6)})
        payload = {
            "sources": sources,
            "model": self.settings.embedding_model,
            "layer": self.settings.embedding_layer,
            "window": self.settings.embedding_window_ms,
            "step": self.settings.embedding_step_ms,
        }
        token = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return CACHE_DIR / f"embeddings_{token}.npz"

    def _set_embedding_available(self, enabled: bool):
        if self.cluster_panel:
            self.cluster_panel.set_embedding_available(enabled)

    def _embedding_progress_dialog(self, title: str = "Расчёт эмбеддингов") -> QProgressDialog:
        """Создать и немедленно показать окно прогресса до тяжёлой загрузки модели."""
        dlg = QProgressDialog("Подготовка эмбеддингов…", "Отмена", 0, 100, self)
        dlg.setWindowTitle(title)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        QApplication.processEvents()
        return dlg

    def _calculate_embeddings_with_progress(self):
        if not self.media_path:
            return False
        dlg = self._embedding_progress_dialog()
        try:
            self._load_embeddings_or_compute(dlg)
            self._set_embedding_available(True)
            self.statusBar().showMessage("Эмбеддинги рассчитаны и сохранены в кэш.", 6000)
            return True
        except Exception as exc:
            self._set_embedding_available(False)
            if "отменён" in str(exc).lower():
                self.statusBar().showMessage("Расчёт эмбеддингов отменён.", 5000)
            else:
                # Сохраняем полный traceback: короткого текста TypeError из
                # QMessageBox недостаточно, чтобы определить источник ошибки
                # внутри PyTorch / Transformers на машине пользователя.
                log_path = CACHE_DIR / "embedding_error.log"
                try:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write("\n\n===== Ошибка эмбеддингов =====\n")
                        log.write(f"Файл: {self.media_path or '<не открыт>'}\n")
                        log.write(f"Модель: {self.settings.embedding_model}\n")
                        log.write(traceback.format_exc())
                except Exception:
                    log_path = None
                message = str(exc)
                if log_path is not None:
                    message += f"\n\nПодробности записаны в:\n{log_path}"
                QMessageBox.warning(self, "Эмбеддинги", message)
            return False
        finally:
            dlg.close()

    def _load_embeddings_or_compute(self, progress_dialog: QProgressDialog | None = None):
        if self._embedding_cache is not None:
            return self._embedding_cache
        assert self.media_path
        cache = self._embedding_cache_path()
        if cache.exists():
            try:
                with np.load(cache, allow_pickle=False) as data:
                    E = np.asarray(data["embeddings"], dtype=np.float32)
                    rms = np.asarray(data["rms"], dtype=np.float32)
                    centers = np.asarray(data["centers"], dtype=np.float32)
                    model = str(data["model"].item())
                    layer = int(data["layer"].item())
                    window = int(data["window"].item())
                    step = int(data["step"].item())
                expected = (self.settings.embedding_model, self.settings.embedding_layer,
                            self.settings.embedding_window_ms, self.settings.embedding_step_ms)
                if (E.ndim == 2 and len(E) > 0 and len(rms) == len(E) and len(centers) == len(E)
                        and (model, layer, window, step) == expected):
                    self._embedding_cache = (E, rms, centers)
                    self._set_embedding_available(True)
                    if progress_dialog:
                        progress_dialog.setValue(100)
                        progress_dialog.setLabelText("Эмбеддинги загружены из кэша")
                    return self._embedding_cache
            except Exception:
                # Повреждённый или старый кэш безопасно пересчитывается.
                try: cache.unlink()
                except OSError: pass
        x, sr = self._get_audio_cache()
        def progress(frac, text):
            if progress_dialog:
                progress_dialog.setValue(int(frac * 100)); progress_dialog.setLabelText(text)
                QApplication.processEvents()
                if progress_dialog.wasCanceled(): raise RuntimeError("Расчёт эмбеддингов отменён")
        E, rms, centers = compute_embeddings(
            x, sr, self.settings.embedding_model, self.settings.embedding_layer,
            self.settings.embedding_window_ms, self.settings.embedding_step_ms, progress)
        self._embedding_cache = (E, rms, centers)
        np.savez_compressed(cache, embeddings=E, rms=rms, centers=centers,
                            model=self.settings.embedding_model,
                            layer=self.settings.embedding_layer,
                            window=self.settings.embedding_window_ms,
                            step=self.settings.embedding_step_ms)
        return self._embedding_cache

    @undoable("Кластеризация")
    def run_clustering(self, k: int | str = 4):
        if not self.media_path: return
        dlg = self._embedding_progress_dialog("Расчёт эмбеддингов и кластеризация")
        try:
            E, rms, centers = self._load_embeddings_or_compute(dlg)
            dlg.setLabelText("Кластеризация…"); dlg.setValue(95); QApplication.processEvents()
            report = cluster_embeddings(E, rms, centers, self.timeline.visual_duration() * 1000.0,
                                        k, self.settings.embedding_window_ms,
                                        self.settings.cluster_rms_filter,
                                        self.settings.cluster_piece_ms)
            self.cluster_report = report; self.visible_cluster_id = None; self.show_clusters = True
            text = (f"K={report.effective_k}; окон: {report.windows_used}/{report.windows_total}; "
                    f"кластеров: {len(report.clusters)}")
            if self.cluster_panel: self.cluster_panel.set_report(text)
            # Кластеры рисуются AnnotationTimelineWidget отдельным слоем,
            # чтобы флажок отображения и фильтр текущего кластера действовали сразу.
            self.timeline.highlights = [h for h in self.timeline.highlights if h.label == "similar"]
            self.timeline_widget.update(); self.statusBar().showMessage(text, 10000)
        except Exception as exc:
            QMessageBox.warning(self, "Кластеризация", str(exc))
        finally:
            dlg.close()

    def visible_clusters(self):
        if not self.cluster_report: return []
        if self.visible_cluster_id is None: return self.cluster_report.clusters
        return [c for c in self.cluster_report.clusters if c.id == self.visible_cluster_id]

    def _cluster_at(self, time_ms: float):
        if not self.cluster_report: return None
        for cl in self.cluster_report.clusters:
            if self.visible_cluster_id and cl.id != self.visible_cluster_id: continue
            if any(p.start_ms <= time_ms <= p.end_ms for p in cl.pieces): return cl
        return None

    def navigate_cluster(self, direction: int):
        cl = self._cluster_at(self.cursor_ms)
        if cl is None and self.cluster_report and self.cluster_report.clusters:
            cl = self.cluster_report.clusters[0]
        if cl is None: return
        pieces = cl.pieces
        candidates = [p for p in pieces if p.start_ms > self.cursor_ms + 1] if direction > 0 else [p for p in pieces if p.end_ms < self.cursor_ms - 1]
        target = candidates[0].start_ms if direction > 0 and candidates else (candidates[-1].start_ms if candidates else pieces[0].start_ms if direction > 0 else pieces[-1].start_ms)
        self.visible_cluster_id = cl.id
        self.set_cursor_ms(target)
        self.timeline_widget.update()

    @undoable("Пометить кластер")
    def mark_cluster(self):
        cl = self._cluster_at(self.cursor_ms)
        if cl is None:
            QMessageBox.information(self, "Кластер", "Курсор не находится внутри кластера."); return
        layer = self.layers[self.current_class]
        old, old_meta = list(layer["marks_ms"]), copy.deepcopy(layer["fragments"])
        for p in cl.pieces:
            layer["marks_ms"].extend([p.start_ms, p.end_ms])
        layer["marks_ms"] = sorted(set(round(x, 2) for x in layer["marks_ms"]))
        self._reconcile_layer(layer, old, old_meta)
        for p in cl.pieces:
            m = self._get_meta(self.current_class, round(p.start_ms, 2), round(p.end_ms, 2))
            m["selected"] = True
        self.visible_cluster_id = cl.id
        self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()

    @undoable("Группа похожих участков")
    def create_similar_group(self):
        if not self.media_path: return
        try:
            E, rms, centers = self._load_embeddings_or_compute()
            group = find_similar_windows(E, rms, centers,
                self.timeline.visual_duration()*1000.0, self.cursor_ms,
                self.settings.cluster_similarity_distance, self.settings.embedding_window_ms,
                self.settings.cluster_rms_filter)
            if group is None:
                QMessageBox.information(self, "Группа", "Похожих участков не найдено."); return
            self.similar_group = group; self.groups_visible = True
            self.timeline.highlights = [h for h in self.timeline.highlights if h.label != "similar"]
            for p in group.pieces:
                self.timeline.add_highlight(p.start_ms/1000.0, p.end_ms/1000.0, group.color, False, "similar")
            if self.cluster_panel: self.cluster_panel.set_report(f"Группа: {len(group.pieces)} участков / {group.size_windows} окон")
            self.timeline_widget.update()
        except Exception as exc:
            QMessageBox.warning(self, "Группа похожих участков", str(exc))

    def navigate_similar_group(self, direction: int):
        if not self.similar_group or not self.similar_group.pieces:
            return
        pieces = self.similar_group.pieces
        if direction > 0:
            candidates = [p for p in pieces if p.start_ms > self.cursor_ms + 1.0]
            target = candidates[0].start_ms if candidates else pieces[0].start_ms
        else:
            candidates = [p for p in pieces if p.start_ms < self.cursor_ms - 1.0]
            target = candidates[-1].start_ms if candidates else pieces[-1].start_ms
        self.set_cursor_ms(target)
        self.timeline_widget.update()

    @undoable("Очистить группы")
    def clear_groups(self):
        self.similar_group = None
        self.timeline.highlights = [h for h in self.timeline.highlights if h.label != "similar"]
        self.timeline_widget.update()

    def _set_cluster_display(self, checked: bool):
        self.show_clusters = bool(checked); self.timeline_widget.update()

    def toggle_cluster_display(self, checked: bool):
        self.show_clusters = bool(checked)
        self.timeline_widget.update()

    def toggle_group_display(self):
        self.groups_visible = not self.groups_visible
        self.timeline_widget.update()

    def _set_view_module_visibility(self, title: str, checked: bool, panel):
        self.view_modules_visible[title] = bool(checked)
        if not checked and title in ("Паузы", "Уровни"):
            self._hide_levels()
        if panel is not None:
            panel.setVisible(bool(checked))
        if hasattr(self, "timeline_widget"):
            self.timeline_widget.update()

    def set_cluster_module_visibility(self, checked: bool):
        self._set_view_module_visibility("Кластеры", checked, self.cluster_panel)

    def set_pause_module_visibility(self, checked: bool):
        self._set_view_module_visibility("Паузы", checked, self.pause_panel)

    def set_level_module_visibility(self, checked: bool):
        self._set_view_module_visibility("Уровни", checked, self.level_panel)

    def toggle_pause_display(self, checked: bool):
        """Совместимый переключатель только пороговой линии внутри модуля."""
        self._pause_level_display_changed(bool(checked))
        if self.pause_panel:
            self.pause_panel.show_level.blockSignals(True)
            self.pause_panel.show_level.setChecked(bool(checked))
            self.pause_panel.show_level.blockSignals(False)

    # --- level / replacement recording ------------------------------------
    def _get_audio_cache(self):
        """Аудио всей монтажной последовательности в общей частоте 16 кГц.

        Учитывает все источники и их обрезанные диапазоны. Сегменты без
        аудиодорожки заменяются тишиной, чтобы временная шкала не смещалась.
        """
        if self._audio_cache is None:
            if not self.media_path: raise RuntimeError("Файл не открыт")
            self._audio_cache = self._sequence_audio(self.view_fragments)
        return self._audio_cache

    def _sequence_audio(self, sequence: list) -> tuple[np.ndarray, int]:
            target_sr = 16000
            parts: list[np.ndarray] = []
            cache: dict[str, tuple[np.ndarray, int] | None] = {}
            for fragment in sequence:
                if fragment.source not in cache:
                    try:
                        cache[fragment.source] = _read_media_audio(fragment.source)
                    except Exception:
                        cache[fragment.source] = None
                found = cache[fragment.source]
                n_target = max(0, int(round(fragment.duration * target_sr)))
                if found is None:
                    parts.append(np.zeros(n_target, dtype=np.float32))
                    continue
                samples, source_sr = found
                a = max(0, int(round(fragment.start * source_sr)))
                b = min(len(samples), int(round(fragment.end * source_sr)))
                clip = np.asarray(samples[a:b], dtype=np.float32)
                if source_sr != target_sr and len(clip):
                    try:
                        from scipy.signal import resample_poly
                        import math as _math
                        g = _math.gcd(int(source_sr), target_sr)
                        clip = resample_poly(clip, target_sr // g, source_sr // g).astype(np.float32)
                    except Exception:
                        new_n = int(round(len(clip) * target_sr / source_sr))
                        old_t = np.arange(len(clip), dtype=np.float64) / source_sr
                        new_t = np.arange(new_n, dtype=np.float64) / target_sr
                        clip = np.interp(new_t, old_t, clip).astype(np.float32) if new_n else np.zeros(0, np.float32)
                if len(clip) < n_target:
                    clip = np.pad(clip, (0, n_target - len(clip)))
                elif len(clip) > n_target:
                    clip = clip[:n_target]
                parts.append(clip)
            merged = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            return merged, target_sr

    @undoable("Выровнять уровень")
    def apply_fragment_level(self, target_pct: float):
        info = self.get_fragment_info()
        if not info: return
        try:
            with _busy_cursor():
                project_audio, sr = self._get_audio_cache()
                meta = self._get_meta(self.current_class, info["start_ms"], info["end_ms"])
                self._supersede(meta, "level")
                output, curve = self._make_level_wav(project_audio, sr, meta,
                                                     info["start_ms"], info["end_ms"], target_pct)
                meta["level_pct"] = float(target_pct)
                meta["gain_db"] = 0.0  # сама кривая уже применена к WAV
                meta["level_audio_path"] = output
                meta["level_offset_ms"] = 0.0
                meta["level_key"] = None
                self._rebuild_engine_timeline(); self._sync_waveform_duration(); self._update_fragment_panel()
                mean_gain = float(np.mean(20.0 * np.log10(np.maximum(curve, 1e-6)))) if len(curve) else 0.0
                if self.level_panel:
                    self.level_panel.set_info(f"Цель {target_pct:.1f}% · среднее усиление {mean_gain:+.1f} dB")
        except Exception as exc:
            QMessageBox.warning(self, "Выравнивание громкости", str(exc))

    def _make_level_wav(self, project_audio, sr, meta: dict, start_ms: float, end_ms: float,
                        target_pct: float):
        """WAV с выровненной громкостью участка [start_ms, end_ms] входа уровня."""
        project_peak = estimate_peak(project_audio)
        if project_peak <= 1e-8:
            raise RuntimeError("В проекте не найден звуковой сигнал для выравнивания")
        # Если у фрагмента уже есть отдельная звуковая замена, выравниваем её;
        # иначе берём соответствующий диапазон объединённой исходной дорожки.
        if meta.get("audio_source") and Path(meta["audio_source"]).exists():
            raw, raw_sr = _read_media_audio(str(meta["audio_source"]))
            if raw_sr != sr and len(raw):
                from scipy.signal import resample_poly
                import math as _math
                g = _math.gcd(int(raw_sr), int(sr))
                raw = resample_poly(raw, sr // g, raw_sr // g).astype(np.float32)
            a = max(0, int(round(float(meta.get("audio_start") or 0.0) * sr)))
            audio_end = meta.get("audio_end")
            b = len(raw) if audio_end is None else min(len(raw), int(round(float(audio_end) * sr)))
            fragment_audio = np.asarray(raw[a:b], dtype=np.float32)
        else:
            a = max(0, int(start_ms * sr / 1000.0))
            b = min(len(project_audio), int(end_ms * sr / 1000.0))
            fragment_audio = np.asarray(project_audio[a:b], dtype=np.float32)
        if len(fragment_audio) == 0:
            raise RuntimeError("Выбранный фрагмент не содержит аудиоданных")
        cfg = LevelSettings(target_pct=float(target_pct),
                            pause_floor_pct=self.settings.pause_level_floor_pct,
                            max_gain_db=self.settings.max_gain_db,
                            reference_peak=project_peak)
        processed, curve = apply_level(fragment_audio, sr, cfg)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        output = CACHE_DIR / f"level_{uuid.uuid4().hex}.wav"
        try:
            import soundfile as sf
            sf.write(str(output), processed, int(sr), subtype="PCM_16")
        except Exception:
            import wave
            pcm = np.clip(np.rint(processed * 32767), -32768, 32767).astype("<i2")
            with wave.open(str(output), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sr))
                w.writeframes(pcm.tobytes())
        return str(output), curve

    def toggle_level_display(self, checked: bool):
        self.show_level_display = bool(checked)
        if self.level_panel:
            self.level_panel.show.blockSignals(True)
            self.level_panel.show.setChecked(bool(checked))
            self.level_panel.show.blockSignals(False)
        self._show_level_changed(bool(checked))
        self.timeline_widget.update()

    def _pause_level_display_changed(self, checked: bool):
        self.show_pause_level = bool(checked)
        if checked and self.level_panel:
            self.level_panel.show.setChecked(False)
        self._refresh_pause_level()

    def _refresh_pause_level(self):
        if self.show_pause_level and self.media_path:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                samples, sample_rate = self._get_audio_cache()
                self._ensure_pause_rms_profile(samples, sample_rate)
                self._pause_display_threshold_fraction = self._compute_pause_display_threshold_fraction(samples, sample_rate)
                # Все тихие участки, с тем же объединением, что и при разметке.
                quiet = find_pauses(samples, sample_rate, self.settings.pause_level_pct,
                                    min_pause_ms=0.0, frame_ms=self.settings.pause_frame_ms,
                                    merge_gap_ms=self.settings.pause_merge_gap_ms)
                self._pause_quiet_ranges = [
                    (a / 1000.0, b / 1000.0,
                     sum(qb - qa for qa, qb in item.quiet_ranges_ms) >= self.settings.pause_keep_ms)
                    for item in quiet for a, b in item.quiet_ranges_ms]
            except Exception as exc:
                self.statusBar().showMessage(f"Не удалось рассчитать порог паузы: {exc}", 5000)
            finally:
                QApplication.restoreOverrideCursor()
        self.timeline_widget.update()

    def _show_level_changed(self, checked: bool):
        self.show_level_display = bool(checked)
        # Уровень громкости и уровень паузы взаимоисключающие.
        if checked and self.pause_panel:
            self.pause_panel.show_level.setChecked(False)
        if checked and self.media_path:
            with _busy_cursor():
                for f in self.view_fragments:
                    self._source_peak(f.source)
        self.timeline_widget.update()

    def _hide_levels(self):
        """Снять обе галочки отображения уровня."""
        self.show_level_display = self.show_pause_level = False
        for box in (self.level_panel.show if self.level_panel else None,
                    self.pause_panel.show_level if self.pause_panel else None):
            if box is not None:
                box.blockSignals(True); box.setChecked(False); box.blockSignals(False)
        self.timeline_widget.update()

    def _source_peak(self, path: str) -> float:
        """Пик файла: по нему нормирована его часть волны."""
        if path not in self._source_peaks:
            try:
                with _busy_cursor():
                    self._source_peaks[path] = estimate_peak(_read_media_audio(path)[0])
            except Exception:
                self._source_peaks[path] = 0.0
        return self._source_peaks[path]

    def _level_wave_fraction(self, pct: float, position_ms: float) -> float:
        """Уровень АРУ (% от пика проекта) в шкале волны под данной позицией."""
        project = max((self._source_peak(f.source) for f in self.view_fragments), default=0.0)
        acc, own = 0.0, 0.0
        for f in self.view_fragments:
            acc += f.duration * 1000.0
            if position_ms < acc:
                own = self._source_peak(f.source); break
        return pct / 100.0 * (project / own if own > 1e-9 else 1.0)

    def _refresh_level_waveform(self):
        """Показать на волне то, что звучит: замены звука и выравнивание."""
        base = self._base_waveform
        if base is None:
            return
        paths = {f.audio_source for f in self.timeline.fragments
                 if f.audio_source and not f.muted}
        samples, total = base.samples, base.duration
        if paths and samples.size and total > 0:
            samples = samples.copy()
            visual = 0.0
            for f in self.timeline.fragments:
                lo = int(round(visual / total * len(samples)))
                visual += f.duration
                hi = min(len(samples), int(round(visual / total * len(samples))))
                if f.audio_source not in paths or hi <= lo:
                    continue
                if f.audio_source not in self._level_audio:
                    try:
                        with _busy_cursor():
                            self._level_audio[f.audio_source] = _read_media_audio(f.audio_source)
                    except Exception:
                        continue
                audio, sr = self._level_audio[f.audio_source]
                end = len(audio) if f.audio_end is None else int(round(f.audio_end * sr))
                clip = np.abs(audio[int(round((f.audio_start or 0.0) * sr)):end])
                clip = np.minimum(clip / max(self._source_peak(f.source), 1e-9), 1.35)  # не выше поля
                if not clip.size:
                    continue
                # замена короче фрагмента: дальше тишина
                clip = np.pad(clip, (0, max(0, int(round(f.playback_duration * sr)) - clip.size)))
                edges = np.linspace(0, clip.size, hi - lo + 1).astype(int)
                samples[lo:hi] = [clip[min(a, clip.size - 1):max(a + 1, b)].max()
                                  for a, b in zip(edges[:-1], edges[1:])]
        self.timeline_widget.waveform = WaveformData(samples, total)
        self.timeline_widget.update()

    def _choose_replacement_file(self):
        info = self.get_fragment_info()
        if not info: return
        path, _ = QFileDialog.getOpenFileName(self, "Файл для замены фрагмента", "",
            "Медиа и изображения (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.mp4 *.webm *.mov *.mkv *.avi *.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        with_audio = False
        if _infer_media_kind(path) == "video" and _has_audio_stream(path):
            with_audio = self._ask_video_sound(path)
            if with_audio is None:
                return
        try: self.replace_fragment_with_file(path, with_audio=with_audio)
        except Exception as exc: QMessageBox.warning(self, "Замена фрагмента", str(exc))

    def _ask_video_sound(self, path: str) -> bool | None:
        """True — взять звук из видео, False — оставить прежний, None — отмена."""
        box = QMessageBox(QMessageBox.Icon.Question, "Замена фрагмента",
                          f"В видео «{Path(path).name}» есть звук. Вставить его вместе с картинкой?",
                          parent=self)
        box.setInformativeText("Со звуком из видео фрагмент будет длиться столько же, сколько видео.")
        with_sound = box.addButton("Вставить со звуком", QMessageBox.ButtonRole.YesRole)
        keep = box.addButton("Только картинку", QMessageBox.ButtonRole.NoRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(with_sound)
        box.exec()
        clicked = box.clickedButton()
        return True if clicked is with_sound else False if clicked is keep else None

    def record_replace(self):
        info = self.get_fragment_info()
        if not info:
            QMessageBox.information(self, "Запись", "Сначала выберите фрагмент."); return
        if RecordDialog is None:
            QMessageBox.warning(self, "Запись", "Qt Multimedia недоступен в текущей установке PySide6."); return
        try:
            with _busy_cursor():
                x, sr = self._get_audio_cache()
            before_a = max(0, int((info["start_ms"] - 1500) * sr / 1000.0))
            before_b = max(0, min(len(x), int(info["start_ms"] * sr / 1000.0)))
            after_a = max(0, min(len(x), int(info["end_ms"] * sr / 1000.0)))
            after_b = min(len(x), int((info["end_ms"] + 1500) * sr / 1000.0))
            context = (x[before_a:before_b], x[after_a:after_b])
            dlg = RecordDialog(self, info["duration_ms"], self.settings.recording_sample_rate,
                               context, sr, self.settings.recording_trim_silence,
                               self.settings.recording_match_level)
            if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_audio is not None:
                self.replace_fragment_with_block(dlg.result_audio, dlg.result_sample_rate,
                                                  info["start_ms"], info["end_ms"])
        except Exception as exc:
            QMessageBox.warning(self, "Запись", str(exc))

    # --- voice --------------------------------------------------------------
    def _voice(self) -> VoiceClient:
        if self._voice_client is None:
            self._voice_client = VoiceClient(self)
        return self._voice_client

    def voice_settings(self):
        if self.media_path: self.engine.pause()
        dialog = VoiceSettingsDialog(self, self.settings.voice_name,
                                     self.settings.recording_sample_rate)
        dialog.exec()
        self.settings.voice_name = dialog.voice()
        self.settings_store.save(self.settings)

    def read_text_aloud(self):
        """«Прочитать текст из файла»: результат по умолчанию открывается как файл."""
        self._speak("new", None)

    def insert_read_text(self, at_ms: float | None = None):
        """«Вставить прочитанный текст»: в позицию курсора или вместо фрагмента."""
        if not self.media_path:
            self.read_text_aloud(); return
        self._speak("insert", self.cursor_ms if at_ms is None else float(at_ms))

    def _speak(self, default_target: str, at_ms: float | None):
        if self.media_path:
            self.engine.pause()
            if at_ms is None: at_ms = self.cursor_ms
        info = self.get_fragment_info(at_ms) if self.media_path else None
        dialog = SpeakDialog(
            self._voice(), self, text=self._voice_text, voice=self.settings.voice_name,
            language=self.settings.voice_language, can_insert=bool(self.media_path),
            can_replace=info is not None, default_target=default_target,
            sample_rate=self.settings.recording_sample_rate)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._voice_text = dialog.text()
        self.settings.voice_name = dialog.voice_combo.currentText()
        self.settings.voice_language = dialog.language_combo.currentText()
        self.settings_store.save(self.settings)
        if accepted:
            self._apply_speech(dialog.result_path, dialog.target, at_ms, info)
        dialog.deleteLater()

    def _apply_speech(self, path: str, target: str, at_ms: float | None, info: dict | None):
        try:
            if target == "insert":
                self.insert_file(path, at_ms, "Озвученный текст", "audio")
                self.set_cursor_ms(at_ms, center=True)
            elif target == "replace":
                self.replace_fragment_with_file(path, info["start_ms"], info["end_ms"], "audio")
            elif not self.open_media(path, ask_prepare=False):
                QMessageBox.information(self, "Озвучивание", f"Запись сохранена в файле:\n{path}")
                return
            self.statusBar().showMessage(f"Озвученный текст: {Path(path).name}", 5000)
        except Exception as exc:
            QMessageBox.warning(self, "Озвучивание",
                                f"{exc}\n\nЗапись сохранена в файле:\n{path}")

    # --- persistence / export ---------------------------------------------
    def _state_dict(self):
        if not self.media_path: return {}
        self.settings.last_zoom_start_ms = self.timeline_widget.view_start * 1000.0
        self.settings.last_zoom_end_ms = self.timeline_widget.view_end * 1000.0
        return {"version": 3, "source": _file_signature(self.media_path),
                "classes": self.layers, "current_class": self.current_class,
                "subtitles": self._cues, "subtitle_style": self.subtitle_style,
                "playhead_ms": self.cursor_ms,
                "zoom_start_ms": self.timeline_widget.view_start * 1000.0,
                "zoom_end_ms": self.timeline_widget.view_end * 1000.0,
                "base_fragments": [self._fragment_to_json(f) for f in self.base_fragments],
                "embedding_model": self.settings.embedding_model,
                "embedding_layer": self.settings.embedding_layer,
                "embedding_window_ms": self.settings.embedding_window_ms,
                "embedding_step_ms": self.settings.embedding_step_ms}

    @staticmethod
    def _fragment_to_json(f: Fragment):
        return {"source": f.source, "start": f.start, "end": f.end, "speed": f.speed,
                "muted": f.muted, "label": f.label, "audio_muted": f.audio_muted,
                "playback_source": f.playback_source, "playback_start": f.playback_start,
                "playback_end": f.playback_end, "replacement_kind": f.replacement_kind,
                "audio_source": f.audio_source, "audio_start": f.audio_start,
                "audio_end": f.audio_end, "audio_gain_db": f.audio_gain_db,
                "play_duration_override": f.play_duration_override}

    @staticmethod
    def _fragment_from_json(raw):
        allowed = {"source", "start", "end", "speed", "muted", "label", "audio_muted",
                   "playback_source", "playback_start", "playback_end", "replacement_kind",
                   "audio_source", "audio_start", "audio_end", "audio_gain_db", "play_duration_override"}
        v = {k: raw[k] for k in raw if k in allowed}
        return Fragment(**v)

    def save_annotations(self, path: str | None = None):
        if not self.media_path: return None
        target = Path(path) if path else project_state_path(self.media_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = self._state_dict()
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return str(target)

    _PVE_SOURCE_TOKEN = "__PVE_SOURCE__"
    _PVE_ASSET_PREFIX = "__PVE_ASSET__/"
    _PVE_PATH_FIELDS = {"source", "playback_source", "audio_source", "replacement_path", "level_audio_path"}
    _PVE_SETTING_FIELDS = (
        "playback_speed", "mark_min_gap_ms", "mark_deduplicate_ms", "mark_hit_pixels",
        "pause_safety_margin_ms", "pause_level_pct", "pause_keep_ms", "pause_frame_ms",
        "pause_merge_gap_ms", "pause_mode", "embedding_model", "embedding_layer",
        "embedding_window_ms", "embedding_step_ms", "compute_embeddings_on_open",
        "clusters_k", "cluster_rms_filter", "cluster_piece_ms", "cluster_similarity_distance",
        "level_default_pct", "pause_level_floor_pct", "max_gain_db", "output_audio_codec",
        "output_video_codec", "recording_sample_rate", "recording_channels",
        "recording_context_ms", "recording_trim_silence", "recording_match_level",
    )

    def _project_settings_dict(self) -> dict:
        return {name: getattr(self.settings, name) for name in self._PVE_SETTING_FIELDS
                if hasattr(self.settings, name)}

    def _project_cluster_to_dict(self, report: ClusterReport | None):
        if report is None:
            return None
        return {
            "requested_k": report.requested_k,
            "effective_k": report.effective_k,
            "windows_total": report.windows_total,
            "windows_used": report.windows_used,
            "diagnostics": report.diagnostics,
            "clusters": [
                {"id": c.id, "color": c.color, "cluster_id": c.cluster_id,
                 "size_windows": c.size_windows, "kind": c.kind, "seed_ms": c.seed_ms,
                 "pieces": [{"start_ms": p.start_ms, "end_ms": p.end_ms} for p in c.pieces]}
                for c in report.clusters
            ],
        }

    @staticmethod
    def _project_cluster_from_dict(raw):
        if not isinstance(raw, dict):
            return None
        clusters = []
        for item in raw.get("clusters", []):
            pieces = [ClusterPiece(float(p["start_ms"]), float(p["end_ms"]))
                      for p in item.get("pieces", [])]
            clusters.append(Cluster(str(item["id"]), str(item["color"]), pieces,
                                    item.get("cluster_id", 0), int(item.get("size_windows", 0)),
                                    str(item.get("kind", "cluster")), item.get("seed_ms")))
        return ClusterReport(raw.get("requested_k", 0), int(raw.get("effective_k", 0)),
                             int(raw.get("windows_total", 0)), int(raw.get("windows_used", 0)),
                             clusters, raw.get("diagnostics", {}))

    def _project_payload(self) -> tuple[dict, dict[str, Path], bytes | None]:
        if not self.media_path:
            raise RuntimeError("Сначала откройте исходный файл")
        state = copy.deepcopy(self._state_dict())
        source_path = Path(self.media_path).expanduser().resolve()
        assets: dict[str, Path] = {}

        def collect(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if key in self._PVE_PATH_FIELDS and isinstance(value, str) and value:
                        try:
                            candidate = Path(value).expanduser().resolve()
                            if candidate != source_path and candidate.is_file():
                                assets[str(candidate)] = candidate
                        except (OSError, ValueError):
                            pass
                    collect(value)
            elif isinstance(obj, list):
                for value in obj:
                    collect(value)

        collect(state)
        asset_names: dict[str, str] = {}
        for old_path in sorted(assets):
            file_path = assets[old_path]
            digest = hashlib.sha256(old_path.encode("utf-8", errors="replace")).hexdigest()[:12]
            safe_name = file_path.name.replace("\\", "_").replace("/", "_")
            asset_names[old_path] = f"assets/{digest}_{safe_name}"

        def rewrite_paths(obj):
            if isinstance(obj, dict):
                for key, value in list(obj.items()):
                    if key in self._PVE_PATH_FIELDS and isinstance(value, str) and value:
                        try:
                            resolved = str(Path(value).expanduser().resolve())
                        except (OSError, ValueError):
                            resolved = value
                        if resolved == str(source_path):
                            obj[key] = self._PVE_SOURCE_TOKEN
                        elif resolved in asset_names:
                            obj[key] = self._PVE_ASSET_PREFIX + asset_names[resolved]
                    else:
                        rewrite_paths(value)
            elif isinstance(obj, list):
                for value in obj:
                    rewrite_paths(value)

        rewrite_paths(state)
        source_signature = _file_signature(str(source_path))
        manifest = {
            "format": "VideoEditor.PVE",
            "format_version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "source": {**source_signature, "name": source_path.name},
            "state": state,
            "settings": self._project_settings_dict(),
            "assets": asset_names,
            "cluster_report": self._project_cluster_to_dict(self.cluster_report),
            "visible_cluster_id": self.visible_cluster_id,
            "cluster_cursor": int(self.cluster_cursor),
            "show_clusters": bool(self.show_clusters),
            "show_pause_level": False,
            "view_modules_visible": dict(self.view_modules_visible),
        }
        embedding_bytes = None
        cache = self._embedding_cache_path()
        if self._embedding_cache is not None:
            E, rms, centers = self._embedding_cache
            buffer = io.BytesIO()
            np.savez_compressed(buffer, embeddings=E, rms=rms, centers=centers,
                                model=self.settings.embedding_model, layer=self.settings.embedding_layer,
                                window=self.settings.embedding_window_ms, step=self.settings.embedding_step_ms)
            embedding_bytes = buffer.getvalue()
        elif cache.exists():
            embedding_bytes = cache.read_bytes()
        return manifest, assets, embedding_bytes

    def _write_project_archive(self, path: str | Path) -> str:
        target = Path(path).expanduser().resolve()
        if target.suffix.lower() != ".pve":
            target = target.with_suffix(".pve")
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest, assets, embedding_bytes = self._project_payload()
        temp = target.with_name(target.name + ".tmp")
        try:
            with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
                archive.writestr("project.json", json.dumps(
                    manifest, ensure_ascii=False, indent=2,
                    default=lambda value: value.item() if isinstance(value, np.generic) else str(value)
                ).encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED, compresslevel=5)
                for old_path, file_path in assets.items():
                    archive.write(file_path, manifest["assets"][old_path], compress_type=zipfile.ZIP_STORED)
                if embedding_bytes is not None:
                    archive.writestr("embeddings/cache.npz", embedding_bytes, compress_type=zipfile.ZIP_STORED)
            temp.replace(target)
        except Exception:
            try: temp.unlink()
            except OSError: pass
            raise
        return str(target)

    def save_project_dialog(self):
        if not self.media_path:
            return
        if self._project_path is not None:
            target = str(self._project_path)
        else:
            src = Path(self.media_path)
            suggested = str(src.with_name(src.stem + ".edited.pve"))
            target, _ = QFileDialog.getSaveFileName(self, "Сохранить проект", suggested, "Проект VideoEditor (*.pve)")
            if not target:
                return
        choice = QMessageBox(self)
        choice.setWindowTitle("Сохранение проекта")
        choice.setText("Создать также готовый видеофайл?")
        video_button = choice.addButton("Проект и видео", QMessageBox.ButtonRole.YesRole)
        project_button = choice.addButton("Только проект", QMessageBox.ButtonRole.NoRole)
        cancel_button = choice.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        choice.setDefaultButton(project_button)
        choice.exec()
        clicked = choice.clickedButton()
        if clicked is cancel_button or clicked is None:
            return
        output_path = None
        if clicked is video_button:
            src = Path(self.media_path)
            suggested_video = str(src.with_name(src.stem + ".edited" + src.suffix))
            output_path, _ = QFileDialog.getSaveFileName(
                self, "Сохранить обработанное видео", suggested_video,
                "Медиа (*.mp4 *.mkv *.mov *.wav *.mp3 *.m4a *.flac *.ogg)")
            if not output_path:
                return
            if not Path(output_path).suffix:
                output_path += src.suffix or ".mp4"
        try:
            saved = self._write_project_archive(target)
            self._project_path = Path(saved)
            self._saved_project_fingerprint = self._project_fingerprint()
            self._saved_state_fingerprint = self._state_fingerprint()
            self.statusBar().showMessage(f"Проект сохранён: {saved}", 6000)
            if output_path:
                self._export_asking_subtitles(output_path)
        except Exception as exc:
            QMessageBox.critical(self, "Сохранение проекта", str(exc))

    def open_project_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть проект", "", "Проект VideoEditor (*.pve);;Все файлы (*.*)")
        if path:
            self.open_project(path)

    def open_project(self, path: str):
        project_file = Path(path).expanduser().resolve()
        if not project_file.is_file():
            QMessageBox.warning(self, "Открытие проекта", f"Файл не найден:\n{project_file}")
            return False
        try:
            with zipfile.ZipFile(project_file, "r") as archive:
                bad = archive.testzip()
                if bad:
                    raise RuntimeError(f"Повреждён элемент архива: {bad}")
                manifest = json.loads(archive.read("project.json").decode("utf-8"))
                if manifest.get("format") != "VideoEditor.PVE":
                    raise RuntimeError("Это не файл проекта VideoEditor (.pve)")
                state = manifest.get("state") or {}
                source_info = manifest.get("source") or {}
                source_path = Path(source_info.get("path") or "")
                if not source_path.is_file():
                    selected, _ = QFileDialog.getOpenFileName(
                        self, f"Найдите исходный файл: {source_info.get('name', '')}", "",
                        "Медиа (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.mp4 *.webm *.mov *.mkv *.avi *.m4v);;Все файлы (*.*)")
                    if not selected:
                        return False
                    source_path = Path(selected).expanduser().resolve()
                _infer_media_kind(str(source_path))
                current_sig = _file_signature(str(source_path))
                if ((source_info.get("size") is not None and current_sig.get("size") != source_info.get("size")) or
                    (source_info.get("mtime_ns") is not None and current_sig.get("mtime_ns") != source_info.get("mtime_ns"))):
                    answer = QMessageBox.question(
                        self, "Исходный файл изменился",
                        "Размер или дата изменения исходного файла отличаются от тех, что записаны в проекте. Открыть проект с этим файлом?")
                    if answer != QMessageBox.StandardButton.Yes:
                        return False
                if not self._save_before_switch():
                    return False

                # Извлекаем встроенные ресурсы в отдельную папку, не доверяя путям из ZIP.
                project_token = hashlib.sha256(str(project_file).casefold().encode("utf-8")).hexdigest()[:12]
                asset_root = (PROJECTS_DIR / f"{project_file.stem}_{project_token}_assets").resolve()
                asset_root.mkdir(parents=True, exist_ok=True)
                asset_map = {}
                for old_path, archive_name in (manifest.get("assets") or {}).items():
                    normalized_name = str(archive_name).replace("\\", "/")
                    parts = normalized_name.split("/")
                    if normalized_name.startswith("/") or len(parts) < 2 or parts[0] != "assets" or ".." in parts:
                        raise RuntimeError("Недопустимый путь ресурса в файле проекта")
                    dest = (asset_root / parts[-1]).resolve()
                    if asset_root not in dest.parents:
                        raise RuntimeError("Недопустимый путь ресурса в файле проекта")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(archive.read(archive_name))
                    asset_map[str(archive_name)] = str(dest)
                source_string = str(source_path)

                def restore_paths(obj):
                    if isinstance(obj, dict):
                        for key, value in list(obj.items()):
                            if key in self._PVE_PATH_FIELDS and isinstance(value, str):
                                if value == self._PVE_SOURCE_TOKEN:
                                    obj[key] = source_string
                                elif value.startswith(self._PVE_ASSET_PREFIX):
                                    arc_name = value[len(self._PVE_ASSET_PREFIX):]
                                    obj[key] = asset_map.get(arc_name, value)
                            else:
                                restore_paths(value)
                    elif isinstance(obj, list):
                        for value in obj:
                            restore_paths(value)

                restore_paths(state)
                state_source = state.get("source")
                if isinstance(state_source, dict):
                    state_source.update(current_sig)
                missing = []
                def check_paths(obj):
                    if isinstance(obj, dict):
                        for key, value in obj.items():
                            if key in self._PVE_PATH_FIELDS and isinstance(value, str) and value and not Path(value).is_file():
                                missing.append(value)
                            else:
                                check_paths(value)
                    elif isinstance(obj, list):
                        for value in obj:
                            check_paths(value)
                check_paths(state)
                if missing:
                    raise RuntimeError("Не найдены вложенные файлы проекта:\n" + "\n".join(dict.fromkeys(missing)))
                embedding_bytes = archive.read("embeddings/cache.npz") if "embeddings/cache.npz" in archive.namelist() else None
        except Exception as exc:
            QMessageBox.critical(self, "Открытие проекта", str(exc))
            return False

        try:
            self.engine.stop()
            self.media_path = str(source_path)
            self._project_path = project_file
            self._saved_project_fingerprint = None
            self._audio_cache = None; self._pause_display_threshold_fraction = None; self._pause_rms_profile = None; self._embedding_cache = None
            self._last_pauses = []; self._last_pause_markings = []
            self.base_fragments = [self._fragment_from_json(item) for item in state.get("base_fragments", [])]
            if not self.base_fragments:
                duration = self.timeline.probe_duration(self.media_path)
                if duration <= 0:
                    raise RuntimeError("Не удалось определить длительность исходного файла")
                self.base_fragments = [Fragment(self.media_path, 0.0, duration)]
            self.media_duration_ms = self._base_duration() * 1000.0
            imported = state.get("classes") or []
            restored_layers = []
            for i in range(10):
                item = imported[i] if i < len(imported) and isinstance(imported[i], dict) else _default_layer(i)
                marks = sorted(float(x) for x in item.get("marks_ms", []))
                marks = [max(0.0, x if i else min(self.media_duration_ms, x)) for x in marks]
                meta = {str(k): _copy_meta(v) for k, v in (item.get("fragments") or {}).items()}
                layer = {"name": str(item.get("name") or f"Класс {i + 1}"),
                         "marks_ms": marks, "fragments": meta}
                self._restore_anchor(layer, item, i, marks)
                self._reconcile_layer(layer, marks, meta)
                restored_layers.append(layer)
            self.layers = restored_layers
            self._load_subtitles(state)
            self.current_class = max(0, min(9, int(state.get("current_class", 0))))
            for name, value in (manifest.get("settings") or {}).items():
                if name in self._PVE_SETTING_FIELDS and hasattr(self.settings, name):
                    setattr(self.settings, name, value)
            self.settings.validate()
            if self.pause_panel is not None:
                for widget, value in ((self.pause_panel.level, self.settings.pause_level_pct),
                                      (self.pause_panel.keep, self.settings.pause_keep_ms)):
                    widget.blockSignals(True); widget.setValue(value); widget.blockSignals(False)
                self.pause_panel.set_margin_ms(self.settings.pause_safety_margin_ms)
                self._sync_delete_mode()
                mode_index = self.pause_panel.mode.findData(self.settings.pause_mode)
                self.pause_panel.mode.blockSignals(True)
                self.pause_panel.mode.setCurrentIndex(max(0, mode_index))
                self.pause_panel.mode.blockSignals(False)
            if self.cluster_panel is not None:
                self.cluster_panel.k_mode.blockSignals(True)
                self.cluster_panel.k_spin.blockSignals(True)
                self.cluster_panel.k_mode.setCurrentIndex(1 if int(self.settings.clusters_k) == 0 else 0)
                self.cluster_panel.k_spin.setValue(max(2, min(50, int(self.settings.clusters_k or 2))))
                self.cluster_panel.k_mode.blockSignals(False)
                self.cluster_panel.k_spin.blockSignals(False)
                self.cluster_panel.k_spin.setEnabled(self.cluster_panel.k_mode.currentData() == "fixed")
                self.cluster_panel.show_check.blockSignals(True)
                self.cluster_panel.show_check.setChecked(self.show_clusters)
                self.cluster_panel.show_check.blockSignals(False)
            self.cursor_ms = max(0.0, min(self.media_duration_ms, float(state.get("playhead_ms", 0.0))))
            self.settings.last_position_ms = self.cursor_ms
            self._sync_class_header()
            self.history.clear()
            self.cluster_report = self._project_cluster_from_dict(manifest.get("cluster_report"))
            if self.cluster_panel is not None:
                if self.cluster_report is not None:
                    self.cluster_panel.set_report(
                        f"Кластеров: {len(self.cluster_report.clusters)}; "
                        f"окон: {self.cluster_report.windows_used}/{self.cluster_report.windows_total}")
                else:
                    self.cluster_panel.set_report("Эмбеддинги загружены" if manifest.get("format_version") else "")
            self.visible_cluster_id = manifest.get("visible_cluster_id")
            self.cluster_cursor = int(manifest.get("cluster_cursor", 0))
            self.show_clusters = bool(manifest.get("show_clusters", True))
            self.show_pause_level = False  # legacy setting; the threshold overlay was removed
            if self.pause_panel is not None:
                self.pause_panel.show_level.blockSignals(True)
                self.pause_panel.show_level.setChecked(False)
                self.pause_panel.show_level.blockSignals(False)
            if self.cluster_panel is not None:
                self.cluster_panel.show_check.blockSignals(True)
                self.cluster_panel.show_check.setChecked(self.show_clusters)
                self.cluster_panel.show_check.blockSignals(False)
            saved_module_visibility = manifest.get("view_modules_visible") or {}
            for key in ("Кластеры", "Паузы", "Уровни"):
                self.view_modules_visible[key] = bool(saved_module_visibility.get(key, True))
            for key, panel in (("Кластеры", self.cluster_panel), ("Паузы", self.pause_panel),
                               ("Уровни", self.level_panel)):
                if panel is not None:
                    panel.setVisible(self.view_modules_visible[key])
                if key in getattr(self, "view_actions", {}):
                    self.view_actions[key].blockSignals(True)
                    self.view_actions[key].setChecked(self.view_modules_visible[key])
                    self.view_actions[key].blockSignals(False)
            self._rebuild_engine_timeline()
            wf = self._build_project_waveform()
            self.timeline_widget.set_waveform(wf)
            duration = self.timeline.visual_duration()
            self.timeline_widget.view_start = min(max(0.0, float(state.get("zoom_start_ms", 0.0)) / 1000.0), max(0.0, duration - 0.2))
            self.timeline_widget.view_end = min(duration, max(self.timeline_widget.view_start + 0.2,
                                                       float(state.get("zoom_end_ms", duration * 1000.0)) / 1000.0))
            if embedding_bytes is not None:
                cache_path = self._embedding_cache_path()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(embedding_bytes)
            self._set_embedding_available(bool(embedding_bytes is not None or self._embedding_cache_path().exists()))
            self._hide_levels()
            self._set_file_enabled(True)
            has_video = any(Path(f.source).suffix.lower() in VIDEO_EXTENSIONS or
                            Path(f.source).suffix.lower() in IMAGE_EXTENSIONS
                            for f in self.base_fragments)
            self.video_placeholder.setVisible(not has_video)
            self.engine.show_frame_at_vis(0.0)
            self.set_cursor_ms(self.cursor_ms, center=False)
            self._record_recent_file(self.media_path)
            self._update_window_title()
            self._update_undo_actions(); self._update_fragment_panel(); self._update_status()
            self.mediaOpened.emit(self.media_path)
            self._saved_state_fingerprint = self._state_fingerprint()
            self._saved_project_fingerprint = self._project_fingerprint()
            self.statusBar().showMessage(f"Проект открыт: {project_file.name}", 6000)
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Открытие проекта", str(exc))
            self._set_file_enabled(False)
            return False

    def save_marks_csv(self):
        if not self.media_path:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Сохранить метки")
        box.setText("Какие метки сохранить?")
        current_btn = box.addButton(f"Только текущий класс ({self.layers[self.current_class]['name']})", QMessageBox.ButtonRole.YesRole)
        all_btn = box.addButton("Все классы", QMessageBox.ButtonRole.NoRole)
        cancel_btn = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(current_btn)
        box.exec()
        if box.clickedButton() is cancel_btn or box.clickedButton() is None:
            return
        indices = [self.current_class] if box.clickedButton() is current_btn else list(range(10))
        source = Path(self.media_path)
        suggested = str(source.with_name(source.stem + ".marks.csv"))
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить метки", suggested, "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file, delimiter=";")
                writer.writerow(["Класс", "Индекс класса", "Фрагмент", "Начало, мс", "Конец, мс",
                                 "Выбран", "Пауза", "Режим удаления", "Уровень, %", "Путь замены", "Метаданные JSON"])
                for class_index in indices:
                    layer = self.layers[class_index]
                    for fragment_index, (start_ms, end_ms) in enumerate(zip(layer["marks_ms"][:-1], layer["marks_ms"][1:]), 1):
                        meta = _copy_meta(layer["fragments"].get(_fragment_key(start_ms, end_ms), {}))
                        writer.writerow([layer["name"], class_index + 1, fragment_index,
                                         f"{float(start_ms):.3f}", f"{float(end_ms):.3f}",
                                         bool(meta.get("selected")), bool(meta.get("pause")),
                                         meta.get("delete_mode") or "", meta.get("level_pct") or "",
                                         meta.get("replacement_path") or meta.get("audio_source") or "",
                                         json.dumps(meta, ensure_ascii=False, separators=(",", ":"))])
            self.statusBar().showMessage(f"Метки сохранены в CSV (UTF-8 BOM): {path}", 6000)
        except Exception as exc:
            QMessageBox.critical(self, "Сохранение меток", str(exc))

    def _autosave(self):
        if self.media_path:
            try:
                self.save_annotations()
                fingerprint = self._project_fingerprint()
                if self._project_path is not None and fingerprint != self._saved_project_fingerprint:
                    self._write_project_archive(self._project_path)
                    self._saved_project_fingerprint = fingerprint
                self.settings.last_position_ms = self.cursor_ms
                self.settings_store.save(self.settings)
            except Exception as exc:
                self.statusBar().showMessage(f"Автосохранение: {exc}", 5000)

    def save_markup_as(self):
        if not self.media_path: return
        default = str(project_state_path(self.media_path))
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить разметку", default, "JSON (*.json)")
        if path:
            try:
                self.save_annotations(path)
                if Path(path).resolve() == project_state_path(self.media_path).resolve():
                    self._saved_state_fingerprint = self._state_fingerprint()
                self.statusBar().showMessage(f"Разметка сохранена: {path}", 5000)
            except Exception as exc: QMessageBox.critical(self, "Сохранение разметки", str(exc))

    def _export_segments(self) -> list[dict]:
        return [levels.segment_row(f, _infer_media_kind) for f in self.timeline.fragments]

    def _fragment_segments(self, start_ms: float, end_ms: float) -> list[dict]:
        """Куски фрагмента текущего уровня — так, как они выглядят и звучат на нём."""
        burn = bool(self.subtitle_style.get("embed")) and bool(self._cues)
        rows, at = [], 0.0
        for row in self._segments_for_export(burn):
            length = (row["end"] - row["start"]) * 1000.0
            if start_ms < at + length / 2 < end_ms:
                rows.append(dict(row, cut=False))   # вырезанный сохраняется целиком
            at += length
        return rows

    def save_fragment_dialog(self):
        info = self.get_fragment_info()
        if not info:
            QMessageBox.information(self, "Сохранение фрагмента", "Сначала выберите фрагмент."); return
        media = Path(self.media_path)
        pictures = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
        video = any(Path(r.get("replacement_path") or r["source"]).suffix.lower() in pictures
                    for r in self._fragment_segments(info["start_ms"], info["end_ms"]))
        ext = media.suffix.lower()
        if video != (ext in VIDEO_EXTENSIONS):
            ext = ".mp4" if video else ".wav"
        suggested = str(media.with_name(f"{media.stem}.fragment{info['index'] + 1}{ext}"))
        sound = "Аудио (*.wav *.mp3 *.m4a *.flac)"
        filters = f"Видео (*.mp4 *.mkv *.mov);;{sound}" if video else sound
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить фрагмент как файл", suggested, filters)
        if not path:
            return None
        if not Path(path).suffix:
            path += ext
        try:
            return self.save_fragment(path, info["start_ms"], info["end_ms"])
        except Exception as exc:
            QMessageBox.warning(self, "Сохранение фрагмента", str(exc))

    def save_fragment(self, path: str, start_ms: float | None = None, end_ms: float | None = None):
        """Сохранить фрагмент в файл. Без границ — фрагмент под курсором."""
        if not self.media_path: raise RuntimeError("Файл не открыт")
        if self._export_worker and self._export_worker.isRunning(): raise RuntimeError("Экспорт уже выполняется")
        if start_ms is None or end_ms is None:
            info = self.get_fragment_info()
            if not info: raise RuntimeError("Нужно выбрать размеченный фрагмент")
            start_ms, end_ms = info["start_ms"], info["end_ms"]
        segments = self._fragment_segments(float(start_ms), float(end_ms))
        if not segments: raise RuntimeError("Во фрагменте нечего сохранять")
        target = Path(path).resolve()
        used = [self.media_path] + [r.get(k) for r in segments
                for k in ("source", "replacement_path", "audio_replacement_path")]
        if any(name and Path(name).resolve() == target for name in used):
            raise RuntimeError("Нельзя записать фрагмент поверх исходного файла. Задайте другое имя.")
        if target.suffix.lower() not in VIDEO_EXTENSIONS:
            segments = [dict(r, drop_video=True) for r in segments]
        self._export_cues, self._export_subtitle_file = [], False
        self._fragment_export = True
        self._progress = self._create_ffmpeg_progress("Подготовка…", "FFmpeg — сохранение фрагмента")
        self._export_worker = ExportWorker(self.media_path, str(target), segments, self)
        self._export_worker.progressChanged.connect(self._export_progress)
        self._export_worker.completed.connect(self._export_completed)
        self._export_worker.failed.connect(self._export_failed)
        self._progress.canceled.connect(self._export_worker.cancel)
        self._export_worker.start()
        return self._export_worker

    def _choose_export(self):
        if not self.media_path: return
        ext = Path(self.media_path).suffix
        suggested = str(Path(self.media_path).with_name(Path(self.media_path).stem + ".edited" + ext))
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить изменения", suggested,
                                               "Медиа (*.mp4 *.mkv *.mov *.wav *.mp3 *.m4a *.flac)")
        if not path:
            return None
        if not Path(path).suffix:
            path += ext or ".mp4"
        return self._export_asking_subtitles(path)

    def _create_ffmpeg_progress(self, label: str, title: str) -> QProgressDialog:
        dialog = QProgressDialog(label, "Отмена", 0, 100, self)
        dialog.setObjectName("videoEditorFfmpegProgress")
        dialog.setWindowFlag(Qt.WindowType.WindowTitleHint, True)
        dialog.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setWindowTitle(title)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        QApplication.processEvents()
        # Re-apply after show: native Windows dialogs can otherwise inherit
        # the Python executable caption before their first paint.
        dialog.setWindowTitle(title)
        return dialog

    def _export_asking_subtitles(self, path: str):
        mode = "none"
        if self._cues:
            box = QMessageBox(QMessageBox.Icon.Question, "Субтитры", "Как сохранить субтитры?", parent=self)
            burn = box.addButton("Встроить в видео", QMessageBox.ButtonRole.AcceptRole)
            separate = box.addButton("Отдельным файлом (SRT)", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() not in (burn, separate): return
            mode = "burn" if box.clickedButton() is burn else "file"
        return self.export_result(path, mode)

    def _segments_for_export(self, burn: bool):
        """Куски для экспорта. Режим и галочка «Скрыть» на экране не меняются."""
        if not self._ensure_derived():
            raise RuntimeError("Пересчёт изменённых фрагментов не выполнен")
        embed, hidden = self.subtitle_style.get("embed", False), self.subtitles_hidden
        if embed == burn and not hidden:
            while self._subs_jobs: self._build_subtitle_clips()
            if self._subs_failed:
                raise RuntimeError("Не все видеофрагменты созданы, экспорт остановлен.")
            return self._export_segments()
        self.subtitle_style["embed"], self.subtitles_hidden = burn, False
        try:
            self._subs_failed.clear()
            self._subs_building = True          # не планировать отложенную сборку
            self._rebuild_engine_timeline()
            self._subs_building = False
            while self._subs_jobs: self._build_subtitle_clips()
            if self._subs_failed:
                raise RuntimeError("Субтитры не встроены, экспорт остановлен.")
            return self._export_segments()
        finally:
            self._subs_building = False
            self.subtitle_style["embed"], self.subtitles_hidden = embed, hidden
            self._rebuild_engine_timeline()
            self._refresh_frame()

    def export_result(self, path: str, subtitle_mode: str = "file"):
        if not self.media_path: raise RuntimeError("Файл не открыт")
        if self._export_worker and self._export_worker.isRunning(): raise RuntimeError("Экспорт уже выполняется")
        self.save_annotations()
        with self._final_view():
            segments = self._segments_for_export(subtitle_mode == "burn" and bool(self._cues))
            self._export_cues = self._output_cues()
        self._export_subtitle_file = subtitle_mode == "file"
        self._progress = self._create_ffmpeg_progress(
            "Подготовка экспорта…", "FFmpeg — кодирование видео")
        self._export_worker = ExportWorker(self.media_path, path, segments, self)
        self._export_worker.progressChanged.connect(self._export_progress)
        self._export_worker.completed.connect(self._export_completed)
        self._export_worker.failed.connect(self._export_failed)
        self._progress.canceled.connect(self._export_worker.cancel)
        self._export_worker.start()
        return self._export_worker

    def _export_progress(self, fraction: float, text: str):
        dialog = self._progress   # setValue крутит события и может обнулить ссылку
        if dialog:
            dialog.setValue(int(max(0, min(100, fraction * 100))))
            dialog.setLabelText(text)

    def _export_completed(self, result: dict):
        if self._progress: self._progress.close(); self._progress = None
        merged = self._merge_after_export
        self._merge_after_export = False
        if self._fragment_export:
            self._fragment_export = False
            QMessageBox.information(self, "Фрагмент сохранён",
                f"Файл: {result['output']}\nДлина: {_hms(result['result_duration_ms'])}")
            return
        QMessageBox.information(self, "Сохранение завершено",
            f"Файл: {result['output']}\nИсходная длина: {_hms(result['source_duration_ms'])}\n"
            f"Новая длина: {_hms(result['result_duration_ms'])}\n"
            f"Сокращение: {_hms(result['cut_duration_ms'])}")
        if self._export_cues and not merged and self._export_subtitle_file:
            try:
                Path(result["output"]).with_suffix(".srt").write_text(
                    to_srt(self._output_cues()), encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "Субтитры", str(exc))
        if merged:
            self.open_media(result["output"], ask_prepare=False)

    def _export_failed(self, error: str):
        if self._progress: self._progress.close(); self._progress = None
        self._merge_after_export = False
        self._fragment_export = False
        QMessageBox.warning(self, "Ошибка сохранения", error)

    def export_class_csv(self):
        self._export_csv([self.current_class])

    def export_all_csv(self):
        self._export_csv(list(range(10)))

    def _export_csv(self, class_indices: list[int]):
        if not self.media_path: return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт фрагментов", "annotations.csv", "CSV (*.csv)")
        if not path: return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["class_index", "class_name", "fragment_index", "start_ms", "end_ms",
                        "selected", "pause", "delete_mode", "level_pct", "replacement_path"])
            for ci in class_indices:
                layer = self.layers[ci]
                for i, (a, b) in enumerate(zip(layer["marks_ms"][:-1], layer["marks_ms"][1:])):
                    m = layer["fragments"].get(_fragment_key(a, b), {})
                    w.writerow([ci, layer["name"], i, a, b, m.get("selected", False),
                                m.get("pause", False), m.get("delete_mode") or "",
                                m.get("level_pct") or "", m.get("replacement_path") or m.get("audio_source") or ""])
        self.statusBar().showMessage(f"CSV экспортирован: {path}", 5000)

    @undoable("Импорт меток")
    def import_marks(self):
        if not self.media_path: return
        path, _ = QFileDialog.getOpenFileName(self, "Импорт меток", "", "CSV (*.csv);;Все файлы (*.*)")
        if not path: return
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f, delimiter=";"))
            layer = self.layers[self.current_class]
            if layer["marks_ms"]:
                ans = QMessageBox.question(self, "Импорт меток", "Заменить метки текущего класса? (Нет — добавить)")
                replace = ans == QMessageBox.StandardButton.Yes
            else: replace = True
            old, old_meta = list(layer["marks_ms"]), copy.deepcopy(layer["fragments"])
            if replace: layer["marks_ms"] = []; layer["fragments"] = {}
            for r in rows:
                if "time_ms" in r:
                    layer["marks_ms"].append(float(r["time_ms"]))
                else:
                    if r.get("start_ms"): layer["marks_ms"].append(float(r["start_ms"]))
                    if r.get("end_ms"): layer["marks_ms"].append(float(r["end_ms"]))
            layer["marks_ms"] = sorted(set(min(self.media_duration_ms, max(0.0, x)) for x in layer["marks_ms"]))
            self._reconcile_layer(layer, old, old_meta if not replace else {})
            self._rebuild_engine_timeline(); self._update_fragment_panel(); self._update_status()
        except Exception as exc:
            QMessageBox.warning(self, "Импорт меток", str(exc))

    def embedding_settings(self):
        dialog = PrepareFileDialog(self.settings, self)
        dialog.setWindowTitle("Настройки эмбеддингов")
        dialog.compute_check.setChecked(True)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        old_params = (self.settings.embedding_model, self.settings.embedding_layer,
                      self.settings.embedding_window_ms, self.settings.embedding_step_ms)
        try:
            dialog.apply_to(self.settings)
        except Exception as exc:
            QMessageBox.warning(self, "Эмбеддинги", str(exc)); return
        new_params = (self.settings.embedding_model, self.settings.embedding_layer,
                      self.settings.embedding_window_ms, self.settings.embedding_step_ms)
        if old_params != new_params:
            self._embedding_cache = None
            self.cluster_report = None
            self.similar_group = None
            self.visible_cluster_id = None
        self.settings_store.save(self.settings)
        if self.media_path and self.settings.compute_embeddings_on_open:
            self._calculate_embeddings_with_progress()
        elif self.media_path:
            cache_exists = self._embedding_cache_path().exists()
            self._set_embedding_available(cache_exists)
        self._update_status()

    # --- merge files -------------------------------------------------------
    def merge_files(self):
        dlg = MergeFilesDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        paths = dlg.paths()
        if len(paths) < 2:
            QMessageBox.information(self, "Объединение", "Добавьте не менее двух файлов.")
            return
        try:
            durations = []
            for path in paths:
                duration = self.timeline.probe_duration(path)
                if duration <= 0:
                    raise RuntimeError(f"Не удалось определить длительность файла: {path}")
                durations.append(duration)
            all_video = all(Path(p).suffix.lower() in VIDEO_EXTENSIONS for p in paths)
            suggested_ext = ".mp4" if all_video else ".m4a"
            suggested = str(Path(paths[0]).with_name("merged" + suggested_ext))
            filters = ("Видео MP4 (*.mp4 *.mkv *.mov)" if all_video else
                       "Аудио M4A (*.m4a);;Аудио WAV (*.wav)")
            output, _ = QFileDialog.getSaveFileName(self, "Сохранить объединённый файл", suggested, filters)
            if not output:
                return
            if not all_video:
                segments = [{"source": p, "start": 0.0, "end": d,
                             "target_duration": d, "speed": 1.0, "drop_video": True}
                            for p, d in zip(paths, durations)]
            else:
                segments = [{"source": p, "start": 0.0, "end": d,
                             "target_duration": d, "speed": 1.0}
                            for p, d in zip(paths, durations)]
            if self._export_worker and self._export_worker.isRunning():
                raise RuntimeError("Другой экспорт уже выполняется")
            self._merge_after_export = True
            self._progress = self._create_ffmpeg_progress(
                "Подготовка объединения…", "FFmpeg — объединение файлов")
            self._export_worker = ExportWorker(paths[0], output, segments, self)
            self._export_worker.progressChanged.connect(self._export_progress)
            self._export_worker.completed.connect(self._export_completed)
            self._export_worker.failed.connect(self._export_failed)
            self._progress.canceled.connect(self._export_worker.cancel)
            self._export_worker.start()
        except Exception as exc:
            self._merge_after_export = False
            QMessageBox.warning(self, "Объединение файлов", str(exc))

    # --- close ---------------------------------------------------------------
    def closeEvent(self, event):
        try:
            self._autosave()
            self.settings.window_width = self.width(); self.settings.window_height = self.height()
            self.settings.last_position_ms = self.cursor_ms
            self.settings.reopen_last_file = self.reopen_action.isChecked()
            if self.media_path:
                self.settings.last_zoom_start_ms = self.timeline_widget.view_start * 1000.0
                self.settings.last_zoom_end_ms = self.timeline_widget.view_end * 1000.0
            self.settings_store.save(self.settings)
        except Exception:
            pass
        if self._export_worker and self._export_worker.isRunning():
            self._export_worker.cancel(); self._export_worker.wait(2000)
        self.engine.stop()
        if self._voice_client is not None:
            self._voice_client.shutdown()
        event.accept()


def run():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("VideoEditor")
    app.setApplicationDisplayName("VideoEditor")
    window = MainWindow()
    window.show()
    # Re-apply after the native window is created: on some Windows systems the
    # window manager otherwise restores a stale off-screen position.
    QTimer.singleShot(0, window._fit_startup_geometry)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run())
