"""Обнаружение пауз и подготовка интервалов для трёх режимов разметки.

Режимы:
  cut        — пометить внутреннюю часть паузы, оставив защитные поля по краям;
  accelerate — пометить внутреннюю часть паузы и при экспорте ускорить;
  motion, rife — сжать и заменить картинку переходом (см. smoother.py).

Модуль не зависит от GUI и может использоваться отдельно.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Literal
import numpy as np

PauseMode = Literal["cut", "accelerate", "motion", "rife"]

@dataclass(frozen=True)
class PauseInterval:
    start_ms: float
    end_ms: float
    rms_pct: float = 0.0
    # Exact continuous runs whose RMS is <= threshold. Runs may be grouped
    # into one PauseInterval when a short above-threshold gap is tolerated,
    # but those gaps must never be included in the edit marking.
    quiet_ranges_ms: tuple[tuple[float, float], ...] = ()

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)

@dataclass(frozen=True)
class PauseMarking:
    start_ms: float
    end_ms: float
    pause_start_ms: float
    pause_end_ms: float
    mode: PauseMode
    target_duration_ms: float


def _mono(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        # Сведение каналов без фазовой компенсации: если L/R записаны
        # в противофазе, обычное среднее ошибочно превращает звук в тишину.
        if x.shape[0] <= 8 and x.shape[1] > x.shape[0]:
            channels = x
        else:
            channels = x.T
        channel_rms = np.sqrt(np.mean(np.square(channels, dtype=np.float64), axis=1))
        mixed = np.mean(channels, axis=0)
        mixed_rms = float(np.sqrt(np.mean(np.square(mixed, dtype=np.float64))))
        strongest = int(np.argmax(channel_rms))
        if mixed_rms < float(channel_rms[strongest]) * 0.25:
            x = channels[strongest]
        else:
            x = mixed
    return x.reshape(-1)


def _pause_rms_data(samples: np.ndarray, sample_rate: int, frame_ms: float = 10.0):
    """Единый расчёт RMS-окон и опорного уровня для детектора и его индикации."""
    x = _mono(samples)
    sr = int(sample_rate)
    if sr <= 0 or x.size == 0:
        return x, np.zeros(0, dtype=np.float64), 0.0, 0.0
    frame = max(1, int(round(sr * float(frame_ms) / 1000.0)))
    n_frames = int(np.ceil(len(x) / frame))
    padded = np.pad(x, (0, n_frames * frame - len(x)))
    rms = np.sqrt(np.mean(np.square(padded.reshape(n_frames, frame), dtype=np.float64), axis=1))
    if not rms.size:
        return x, rms, 0.0, float(np.max(np.abs(x), initial=0.0))
    max_rms = float(np.max(rms))
    if max_rms <= 1e-10:
        return x, rms, 0.0, float(np.max(np.abs(x), initial=0.0))
    # Почти нулевые окна не должны размывать опорный уровень на редкой речи.
    active = rms[rms > max(1e-10, max_rms * 1e-6)]
    reference_rms = float(np.percentile(active, 99.9)) if active.size else max_rms
    if reference_rms <= 1e-10:
        reference_rms = max_rms
    peak_amplitude = float(np.max(np.abs(x), initial=0.0))
    return x, rms, reference_rms, peak_amplitude


def pause_rms_profile(samples: np.ndarray, sample_rate: int,
                       frame_ms: float = 10.0) -> np.ndarray:
    """RMS каждого окна, нормированный на опорный RMS детектора (0..1+)."""
    _x, rms, reference_rms, _peak_amplitude = _pause_rms_data(
        samples, sample_rate, frame_ms)
    if reference_rms <= 1e-10 or not rms.size:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(rms / reference_rms, dtype=np.float32)


def pause_threshold_info(samples: np.ndarray, sample_rate: int, level_pct: float = 3.0,
                         frame_ms: float = 10.0) -> tuple[float, float, float]:
    """Возвращает (абсолютный RMS-порог, опорный RMS, абсолютный пик).

    Детектор считает окно тихим, если его RMS не выше указанного процента
    от 99,9-го процентиля RMS активных окон. Функция используется и
    детектором, и отрисовкой пороговой линии, чтобы они не расходились.
    """
    _x, _rms, reference_rms, peak_amplitude = _pause_rms_data(
        samples, sample_rate, frame_ms)
    threshold = reference_rms * max(0.001, float(level_pct)) / 100.0
    return float(threshold), float(reference_rms), float(peak_amplitude)


def find_pauses(samples: np.ndarray, sample_rate: int, level_pct: float = 3.0,
                min_pause_ms: float = 300.0, frame_ms: float = 10.0,
                merge_gap_ms: float = 20.0) -> list[PauseInterval]:
    """Найти последовательности RMS-окон ниже порога тишины.

    Порог задаётся в процентах от 99,9-го процентиля активных RMS-окон,
    а не от пикового значения синей огибающей на таймлайне.
    """
    x, rms, reference_rms, _peak_amplitude = _pause_rms_data(
        samples, sample_rate, frame_ms)
    sr = int(sample_rate)
    if sr <= 0 or x.size == 0 or not rms.size or reference_rms <= 1e-10:
        return []
    frame = max(1, int(round(sr * float(frame_ms) / 1000.0)))
    threshold = reference_rms * max(0.001, float(level_pct)) / 100.0
    quiet = rms <= threshold
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(np.int8)))
    # Keep every contiguous below-threshold run. For discovery/counting we may
    # group runs separated by a very short gap, but the gap is retained as a
    # real above-threshold region and is never included in the edit marking.
    runs: list[tuple[float, float]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        start = a * frame * 1000.0 / sr
        end = min(len(x) * 1000.0 / sr, b * frame * 1000.0 / sr)
        runs.append((float(start), float(end)))

    groups: list[list[tuple[float, float]]] = []
    for run in runs:
        if groups and run[0] - groups[-1][-1][1] <= float(merge_gap_ms):
            groups[-1].append(run)
        else:
            groups.append([run])

    result = []
    for group in groups:
        a, b = group[0][0], group[-1][1]
        quiet_duration = sum(qb - qa for qa, qb in group)
        if quiet_duration < float(min_pause_ms):
            continue
        # The reported RMS is calculated only from quiet windows, not from
        # any short above-threshold gaps joining the group.
        quiet_levels = []
        for qa, qb in group:
            idx_a = max(0, int(qa * sr / (1000.0 * frame)))
            idx_b = min(len(rms), max(idx_a + 1, int(np.ceil(qb * sr / (1000.0 * frame)))))
            if idx_b > idx_a:
                quiet_levels.append(rms[idx_a:idx_b])
        quiet_values = np.concatenate(quiet_levels) if quiet_levels else np.zeros(0, dtype=np.float64)
        level = (float(np.mean(quiet_values)) / reference_rms * 100.0
                 if quiet_values.size else 0.0)
        result.append(PauseInterval(float(a), float(b), level, tuple(group)))
    return result


def make_pause_markings(pauses: Iterable[PauseInterval], mode: PauseMode = "cut",
                        keep_ms: float = 300.0, margin_ms: float = 30.0,
                        duration_ms: float | None = None) -> list[PauseMarking]:
    """Разметить внутреннюю часть пауз, сохраняя защитные поля по краям.

    При защитном поле 30 мс пауза длиной 200 мс размечается интервалом
    [start + 30, end - 30], то есть 140 мс. ``keep_ms`` также используется
    как минимальная длительность, а для ускорения/сглаживания — как верхняя
    целевая длительность, чтобы короткие паузы не растягивались.
    """
    if mode not in {"cut", "accelerate", "motion", "rife"}:
        raise ValueError(f"Неизвестный режим обработки пауз: {mode}")
    keep = max(30.0, float(keep_ms))
    margin = max(0.0, float(margin_ms))
    out: list[PauseMarking] = []
    for p in pauses:
        group_start, group_end = float(p.start_ms), float(p.end_ms)
        # The configured minimum is the sum of below-threshold windows, not
        # the outer span that may include a tolerated above-threshold gap.
        quiet_ranges = p.quiet_ranges_ms or ((group_start, group_end),)
        quiet_duration = sum(max(0.0, float(qb) - float(qa)) for qa, qb in quiet_ranges)
        if quiet_duration < keep:
            continue
        # A grouped pause can contain short above-threshold gaps. Protect each
        # exact quiet run separately so no voiced/high-level material is swept
        # into the marked fragment merely because it was within merge_gap_ms.
        first = len(out)
        for raw_start, raw_end in quiet_ranges:
            a, b = float(raw_start), float(raw_end)
            s = max(0.0, a + margin)
            e = b - margin
            if duration_ms is not None:
                e = min(float(duration_ms), e)
            if e <= s:
                continue
            out.append(PauseMarking(float(s), float(e), a, b, mode, float(e - s)))
        if mode != "cut" and len(out) > first:
            # Вся пауза (с защитными полями, которые идут на 1×) должна стать
            # равной keep; коэффициент поэтому растёт с длительностью паузы.
            marked = sum(m.end_ms - m.start_ms for m in out[first:])
            untouched = (group_end - group_start) - marked
            total = min(marked, max(30.0, keep - untouched))
            out[first:] = [replace(m, target_duration_ms=total * (m.end_ms - m.start_ms) / marked)
                           for m in out[first:]]
    return out


def detect_pauses_from_file(path: str, level_pct: float = 3.0,
                            min_pause_ms: float = 300.0, frame_ms: float = 10.0,
                            merge_gap_ms: float = 20.0) -> tuple[list[PauseInterval], int, float]:
    """Декодировать файл и найти паузы. Требует soundfile или PyAV.

    Для видео PyAV читает аудиодорожку. Если аудио-дорожки нет, выдаётся
    понятная ошибка, а не пустой успешный результат.
    """
    import os
    ext = os.path.splitext(path)[1].lower()
    try:
        import soundfile as sf
        if ext not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}:
            x, sr = sf.read(path, dtype="float32", always_2d=False)
            duration = len(x) * 1000.0 / sr
            return find_pauses(x, sr, level_pct, min_pause_ms, frame_ms, merge_gap_ms), sr, duration
    except Exception:
        pass
    try:
        import av  # type: ignore
        chunks = []
        with av.open(path) as container:
            streams = list(container.streams.audio)
            if not streams:
                raise RuntimeError("В файле нет аудиодорожки")
            stream = streams[0]
            sr = int(stream.rate or 16000)
            for frame in container.decode(stream):
                raw = frame.to_ndarray()
                integer_input = np.issubdtype(raw.dtype, np.integer)
                source_dtype = raw.dtype
                arr = _mono(raw.astype(np.float32, copy=False))
                if integer_input:
                    scale = float(max(abs(np.iinfo(source_dtype).min), np.iinfo(source_dtype).max))
                    arr /= max(1.0, scale)
                chunks.append(arr.reshape(-1))
            x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
            duration = len(x) * 1000.0 / sr
            return find_pauses(x, sr, level_pct, min_pause_ms, frame_ms, merge_gap_ms), sr, duration
    except Exception as exc:
        raise RuntimeError(f"Не удалось прочитать аудио из файла: {exc}") from exc


# --- PySide6 panel ---------------------------------------------------------
try:
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
                                   QHBoxLayout, QLabel, QPushButton, QWidget)

    class PausesPanel(QWidget):
        detectRequested = Signal(float, float, str)
        previousRequested = Signal(int)
        markRequested = Signal()
        displayLevelToggled = Signal(bool)

        def __init__(self, parent=None, level_pct=3.0, keep_ms=300.0,
                     mode="cut", margin_ms=30.0):
            super().__init__(parent)
            self.level = QDoubleSpinBox()
            self.level.setRange(0.1, 10.0); self.level.setDecimals(1)
            self.level.setSingleStep(1.0); self.level.setValue(level_pct)
            self.level.setToolTip(
                "Порог обнаружения тишины по RMS. Он используется только при поиске пауз; "
                "галочка «уровень паузы» показывает его на волне."
            )
            self.keep = QDoubleSpinBox()
            self.keep.setRange(30.0, 60000.0); self.keep.setDecimals(0)
            self.keep.setSingleStep(50.0); self.keep.setSuffix(" мс"); self.keep.setValue(keep_ms)
            self.keep.setToolTip(
                "Минимальная длительность непрерывной тишины, которую следует искать. "
                "После обнаружения от её начала и конца отступаем на 30 мс."
            )
            self.mode = QComboBox()
            self.mode.addItem("Вырезка", "cut")
            self.mode.addItem("Ускорение", "accelerate")
            self.mode.addItem("По движению", "motion")
            self.mode.addItem("RIFE / оптический поток", "rife")
            self.mode.setCurrentIndex(max(0, self.mode.findData(mode)))
            self.show_level = QCheckBox("уровень паузы")
            self.show_level.setToolTip(
                "Показать на волне RMS записи (оранжевый), порог паузы (жёлтые линии)\n"
                "и тихие участки: фиолетовые — короче «Мин. тишины», малиновые — не короче."
            )

            self.margin_info = QLabel()
            self.set_margin_ms(margin_ms)
            self.mark = QPushButton("⏸ Пометить паузы")
            self.prev = QPushButton("← пауза")
            self.next = QPushButton("пауза →")
            self.mark.clicked.connect(self.markRequested.emit)
            self.prev.clicked.connect(lambda: self.previousRequested.emit(-1))
            self.next.clicked.connect(lambda: self.previousRequested.emit(+1))
            self.level.valueChanged.connect(self._emit)
            self.keep.valueChanged.connect(self._emit)
            self.mode.currentIndexChanged.connect(self._emit)
            self.show_level.toggled.connect(self.displayLevelToggled.emit)
            row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel("Паузы"))
            row.addWidget(QLabel("Порог RMS, %")); row.addWidget(self.level)
            row.addWidget(QLabel("Мин. тишина, мс")); row.addWidget(self.keep)
            row.addWidget(QLabel("Режим")); row.addWidget(self.mode)
            row.addWidget(self.show_level)
            row.addWidget(self.margin_info)
            row.addWidget(self.mark); row.addWidget(self.prev); row.addWidget(self.next)
            self.status = QLabel("Паузы ещё не анализировались")
            self.status.setWordWrap(False)
            self.status.setToolTip(
                "На таймлайне отображаются только интервалы, уже отмеченные командой «Пометить паузы». "
                "Порог RMS можно показать на волне галочкой «уровень паузы»."
            )
            row.addWidget(self.status, 1)

        def set_margin_ms(self, margin_ms: float):
            self.margin_ms = max(0.0, float(margin_ms))
            self.margin_info.setText(f"Защита ±{self.margin_ms:g} мс")
            self.margin_info.setToolTip(
                "Найденная тишина подсвечивается отдельно от размечаемой части. "
                f"Из найденного интервала исключаются первые и последние {self.margin_ms:g} мс."
            )

        def _emit(self, *_):
            self.detectRequested.emit(self.level.value(), self.keep.value(), str(self.mode.currentData()))

        def values(self):
            return self.level.value(), self.keep.value(), str(self.mode.currentData())
except ImportError:  # позволяет использовать алгоритм без установленного Qt
    PausesPanel = None  # type: ignore
