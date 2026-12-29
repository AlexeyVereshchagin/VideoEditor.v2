"""Управление громкостью фрагментов без разрушения исходной записи.

Выровненный уровень хранится как параметр фрагмента. Исходный файл никогда
не перезаписывается; функция apply_level возвращает новый массив PCM.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass
class LevelSettings:
    target_pct: float = 60.0       # от максимального уровня записи
    pause_floor_pct: float = 3.0   # ниже порога усиления нет
    hop_ms: float = 10.0
    hold_ms: float = 150.0
    lead_ms: float = 40.0
    smooth_ms: float = 40.0
    max_gain_db: float = 24.0
    reference_peak: float | None = None  # пик всей записи, если задан


def db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def linear_to_db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-9)))


def _mono(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=1)
    return a.reshape(-1)


def estimate_peak(samples: np.ndarray) -> float:
    x = np.asarray(samples, dtype=np.float32)
    return float(np.max(np.abs(x))) if x.size else 0.0


def build_gain_curve(samples: np.ndarray, sample_rate: int,
                     settings: LevelSettings | None = None) -> np.ndarray:
    """Кривая AGC по максимуму 10-мс окон; тихие паузы не усиливаются."""
    cfg = settings or LevelSettings()
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        peak = np.max(np.abs(x), axis=1)
    else:
        peak = np.abs(x.reshape(-1))
    hop = max(1, int(round(int(sample_rate) * cfg.hop_ms / 1000.0)))
    n = int(np.ceil(len(peak) / hop))
    if n <= 0:
        return np.ones(0, dtype=np.float32)
    peak = np.pad(peak, (0, n * hop - len(peak))).reshape(n, hop).max(axis=1)
    envelope = np.maximum(peak, np.maximum(np.r_[peak[1:], peak[-1]], np.r_[peak[0], peak[:-1]]))
    reference_peak = max(float(cfg.reference_peak) if cfg.reference_peak is not None else estimate_peak(x), 1e-9)
    target = max(1e-6, min(1.0, cfg.target_pct / 100.0 * reference_peak))
    floor = max(0.0, cfg.pause_floor_pct / 100.0 * reference_peak)
    gain_limit = db_to_linear(cfg.max_gain_db)
    raw_log = np.log(np.clip(target / np.maximum(envelope, 1e-9), 1.0 / gain_limit, gain_limit))
    active = envelope > floor
    idx = np.arange(n)
    neg_inf, pos_inf = -10**9, 10**9
    prev = np.maximum.accumulate(np.where(active, idx, neg_inf))
    nxt = np.minimum.accumulate(np.where(active, idx, pos_inf)[::-1])[::-1]
    hold = max(1, int(round(cfg.hold_ms / cfg.hop_ms)))
    lead = max(1, int(round(cfg.lead_ms / cfg.hop_ms)))
    chosen = np.zeros(n, dtype=np.float64)
    use_prev = (idx - prev) <= hold
    chosen[use_prev] = raw_log[prev[use_prev]]
    use_next = (~use_prev) & ((nxt - idx) <= lead)
    chosen[use_next] = raw_log[nxt[use_next]]
    chosen[active] = raw_log[active]
    smooth = max(1, int(round(cfg.smooth_ms / cfg.hop_ms)))
    if smooth > 1:
        kernel = np.ones(smooth, dtype=np.float64) / smooth
        chosen = np.convolve(np.pad(chosen, (smooth, smooth), mode="edge"), kernel, mode="same")[smooth:-smooth]
    gain = np.exp(chosen)
    # Не допускаем clipping: запас до -0.2 dBFS.
    gain = np.minimum(gain, np.maximum(1.0, 0.98 / np.maximum(envelope, 1e-9)))
    return gain.astype(np.float32)


def apply_gain_curve(samples: np.ndarray, sample_rate: int,
                     curve: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if len(x) == 0 or len(curve) == 0:
        return x.copy()
    hop = max(1, int(round(int(sample_rate) * 10.0 / 1000.0)))
    pos = (np.arange(len(x), dtype=np.float64) + 0.5) / hop - 0.5
    g = np.interp(pos, np.arange(len(curve)), curve).astype(np.float32)
    return x * (g[:, None] if x.ndim == 2 else g)


def apply_level(samples: np.ndarray, sample_rate: int,
                settings: LevelSettings | None = None) -> tuple[np.ndarray, np.ndarray]:
    curve = build_gain_curve(samples, sample_rate, settings)
    return apply_gain_curve(samples, sample_rate, curve), curve


def analyse_level(samples: np.ndarray, sample_rate: int, target_pct: float = 60.0,
                  pause_floor_pct: float = 3.0) -> dict:
    x = _mono(samples)
    peak = estimate_peak(x)
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return {"peak": peak, "rms": rms,
            "target_amplitude": peak * target_pct / 100.0,
            "pause_floor_amplitude": peak * pause_floor_pct / 100.0,
            "duration_ms": len(x) * 1000.0 / max(1, int(sample_rate))}


# --- PySide6 controls ------------------------------------------------------
try:
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                                   QPushButton, QWidget)

    class LevelPanel(QWidget):
        applyRequested = Signal(float)
        resetRequested = Signal()
        showChanged = Signal(bool)
        recordRequested = Signal()

        def __init__(self, parent=None, target_pct: float = 60.0):
            super().__init__(parent)
            row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0)
            self.target = QDoubleSpinBox(); self.target.setRange(1.0, 100.0)
            self.target.setDecimals(1); self.target.setSuffix(" %")
            self.target.setValue(float(target_pct))
            self.show = QCheckBox("отображать уровень")
            self.apply_btn = QPushButton("Выровнять")
            self.reset_btn = QPushButton("Снять уровень")
            self.record_btn = QPushButton("🎤 Заменить записью…")
            self.info = QLabel("Уровень не задан")
            for w in (QLabel("Уровень"), self.target, self.show, self.apply_btn,
                      self.reset_btn, self.record_btn, self.info):
                row.addWidget(w)
            self.apply_btn.clicked.connect(lambda: self.applyRequested.emit(self.target.value()))
            self.reset_btn.clicked.connect(self.resetRequested.emit)
            self.show.toggled.connect(self.showChanged.emit)
            self.record_btn.clicked.connect(self.recordRequested.emit)

        def set_info(self, text: str):
            self.info.setText(text)
except ImportError:
    LevelPanel = None  # type: ignore
