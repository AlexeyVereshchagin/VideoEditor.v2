"""Диалог записи микрофона для замены речевого фрагмента (PySide6 / Qt6).

Диалог возвращает аудиоблок и его sample rate. Он не меняет исходный файл и
не знает о структуре внутреннего Timeline: результат передаётся в GUI через
RecordDialog.result_audio и RecordDialog.result_sample_rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
import wave
import numpy as np

@dataclass
class RecordingResult:
    audio: np.ndarray                 # float32, mono/stereo, [-1, 1]
    sample_rate: int
    original_duration_ms: float
    gain_db: float = 0.0
    trimmed: bool = True


def trim_silence(samples: np.ndarray, sample_rate: int, threshold_db: float = -50.0,
                 margin_ms: float = 80.0) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    frame = max(1, int(sample_rate * 0.01))
    n = int(np.ceil(len(mono) / frame))
    if n == 0:
        return x.copy()
    p = np.pad(np.abs(mono), (0, n * frame - len(mono))).reshape(n, frame)
    rms = np.sqrt(np.mean(p * p, axis=1))
    if not len(rms) or float(rms.max()) <= 1e-9:
        return x.copy()
    threshold = max(10.0 ** (threshold_db / 20.0), float(rms.max()) * 0.05)
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        return x.copy()
    margin = int(sample_rate * margin_ms / 1000.0)
    a = max(0, int(active[0]) * frame - margin)
    b = min(len(x), (int(active[-1]) + 1) * frame + margin)
    return x[a:b].copy()


def match_loudness(recording: np.ndarray, context: np.ndarray | None,
                   max_gain_db: float = 24.0) -> tuple[np.ndarray, float]:
    rec = np.asarray(recording, dtype=np.float32)
    if rec.size == 0 or context is None or np.asarray(context).size == 0:
        return rec.copy(), 0.0
    def speech_rms(v):
        z = np.asarray(v, dtype=np.float32)
        if z.ndim == 2:
            z = z.mean(axis=1)
        if not len(z):
            return 0.0
        win = max(1, int(len(z) / max(1, len(z) // 960)))
        rms = np.sqrt(np.mean(np.square(z[:(len(z)//win)*win].reshape(-1, win)), axis=1))
        if not len(rms):
            return 0.0
        cutoff = max(10**(-55/20), float(np.percentile(rms, 95)) * 0.1)
        active = rms[rms > cutoff]
        return float(np.sqrt(np.mean(active * active))) if len(active) else 0.0
    a, b = speech_rms(rec), speech_rms(context)
    if a <= 1e-9 or b <= 1e-9:
        return rec.copy(), 0.0
    gain = 20.0 * np.log10(b / a)
    gain = float(np.clip(gain, -max_gain_db, max_gain_db))
    out = rec * (10.0 ** (gain / 20.0))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        correction = 20.0 * np.log10(0.98 / peak)
        gain += correction
        out *= 10.0 ** (correction / 20.0)
    return out.astype(np.float32), gain


try:
    from PySide6.QtCore import Qt, QTimer, QUrl
    from PySide6.QtMultimedia import (QAudioFormat, QAudioSource, QMediaDevices,
                                     QAudioOutput, QMediaPlayer)
    from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel,
                                   QMessageBox, QProgressBar, QPushButton,
                                   QVBoxLayout)

    class RecordDialog(QDialog):
        """Запись с индикатором уровня, сравнением длительности и предпрослушиванием."""
        def __init__(self, parent=None, fragment_duration_ms: float = 0.0,
                     sample_rate: int = 48000, context_audio: np.ndarray | None = None,
                     context_sample_rate: int | None = None,
                     trim_default: bool = True, match_default: bool = True):
            super().__init__(parent)
            self.setWindowTitle("Замена фрагмента записью")
            self.resize(620, 340)
            self.slot_ms = max(0.0, float(fragment_duration_ms))
            self.sample_rate = int(sample_rate)
            self.context_audio = context_audio
            self.context_sample_rate = context_sample_rate or self.sample_rate
            # Для предпрослушивания можно передать пару (до, после). Старый
            # формат одним массивом остаётся допустимым для внешнего API.
            if isinstance(context_audio, (tuple, list)) and len(context_audio) == 2:
                self.context_before = np.asarray(context_audio[0], dtype=np.float32)
                self.context_after = np.asarray(context_audio[1], dtype=np.float32)
            elif context_audio is not None:
                c = np.asarray(context_audio, dtype=np.float32)
                self.context_before = c
                self.context_after = c
            else:
                self.context_before = self.context_after = None
            self._record_channels = 1
            self.raw: np.ndarray | None = None
            self.result_audio: np.ndarray | None = None
            self.result_sample_rate = self.sample_rate
            self.gain_db = 0.0
            self._source = None
            self._io = None
            self._chunks: list[bytes] = []
            self._started = 0.0
            self._player = None
            self._output = None
            self._preview_path: str | None = None

            root = QVBoxLayout(self)
            self.caption = QLabel(f"Длительность заменяемого фрагмента: {self._fmt(self.slot_ms)}")
            root.addWidget(self.caption)
            buttons = QHBoxLayout()
            self.record_button = QPushButton("● Запись")
            self.preview_button = QPushButton("▶ Прослушать с окружением")
            self.preview_button.setEnabled(False)
            buttons.addWidget(self.record_button); buttons.addWidget(self.preview_button)
            root.addLayout(buttons)
            self.clock = QLabel("00:00.000")
            self.clock.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.clock.setStyleSheet("font-family: Consolas, monospace; font-size: 24px; font-weight: bold")
            root.addWidget(self.clock)
            self.meter = QProgressBar(); self.meter.setRange(0, 100); self.meter.setTextVisible(False)
            root.addWidget(self.meter)
            self.trim_check = QCheckBox("Обрезать тишину по краям записи")
            self.trim_check.setChecked(bool(trim_default))
            self.match_check = QCheckBox("Подогнать громкость под окружение")
            self.match_check.setChecked(bool(match_default))
            root.addWidget(self.trim_check); root.addWidget(self.match_check)
            self.info = QLabel("Нажмите «Запись», произнесите фразу и нажмите «Стоп».")
            self.info.setWordWrap(True); root.addWidget(self.info, 1)
            bottom = QHBoxLayout(); bottom.addStretch(1)
            self.apply_button = QPushButton("Применить"); self.apply_button.setEnabled(False)
            self.cancel_button = QPushButton("Отмена")
            bottom.addWidget(self.apply_button); bottom.addWidget(self.cancel_button)
            root.addLayout(bottom)

            self.record_button.clicked.connect(self._toggle_record)
            self.preview_button.clicked.connect(self._toggle_preview)
            self.apply_button.clicked.connect(self._prepare_result)
            self.cancel_button.clicked.connect(self.reject)
            self.timer = QTimer(self); self.timer.setInterval(20); self.timer.timeout.connect(self._tick)

        @staticmethod
        def _fmt(ms: float) -> str:
            n = max(0, int(round(ms)))
            h, rem = divmod(n, 3600000); m, rem = divmod(rem, 60000); s, milli = divmod(rem, 1000)
            return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"

        def _toggle_record(self):
            if self._source is None:
                self._start_recording()
            else:
                self._stop_recording()

        def _start_recording(self):
            device = QMediaDevices.defaultAudioInput()
            if device.isNull():
                QMessageBox.warning(self, "Запись", "Микрофон не найден.")
                return
            fmt = QAudioFormat()
            fmt.setSampleRate(self.sample_rate)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if not device.isFormatSupported(fmt):
                fmt = device.preferredFormat()
                if fmt.sampleFormat() != QAudioFormat.SampleFormat.Int16:
                    QMessageBox.warning(self, "Запись", "Устройство не поддерживает формат Int16.")
                    return
            self.sample_rate = int(fmt.sampleRate())
            self._record_channels = max(1, int(fmt.channelCount()))
            self._chunks = []
            self._source = QAudioSource(device, fmt, self)
            self._source.setBufferSize(self.sample_rate * max(1, fmt.channelCount()) * 2)
            self._io = self._source.start()
            if self._io is None:
                self._source = None
                QMessageBox.warning(self, "Запись", "Не удалось открыть микрофон.")
                return
            self._io.readyRead.connect(self._read_audio)
            self._started = time.monotonic()
            self.timer.start()
            self.record_button.setText("■ Стоп")
            self.preview_button.setEnabled(False); self.apply_button.setEnabled(False)
            self.info.setText("Идёт запись…")

        def _read_audio(self):
            if self._io is None:
                return
            try:
                data = bytes(self._io.readAll())
            except Exception:
                data = b""
            if data:
                self._chunks.append(data)
                vals = np.frombuffer(data[:len(data)//2*2], dtype="<i2").astype(np.float32)
                if vals.size:
                    rms = float(np.sqrt(np.mean(vals * vals)))
                    db = 20.0 * np.log10(max(rms / 32768.0, 1e-6))
                    self.meter.setValue(int(np.clip((db + 60.0) * 100.0 / 60.0, 0, 100)))

        def _tick(self):
            self._read_audio()
            elapsed = (time.monotonic() - self._started) * 1000.0
            self.clock.setText(self._fmt(elapsed))
            over = self.slot_ms > 0 and elapsed > self.slot_ms
            color = "#b00020" if over else "#202020"
            self.clock.setStyleSheet(f"font-family: Consolas, monospace; font-size: 24px; font-weight: bold; color: {color}")

        def _stop_recording(self):
            self._read_audio()
            self.timer.stop()
            if self._source is not None:
                self._source.stop()
            fmt_rate = self.sample_rate
            raw = b"".join(self._chunks)
            self._source = self._io = None
            vals = np.frombuffer(raw[:len(raw)//2*2], dtype="<i2").astype(np.float32) / 32768.0
            channels = max(1, int(self._record_channels))
            if channels > 1 and vals.size >= channels:
                vals = vals[:(vals.size // channels) * channels].reshape(-1, channels).mean(axis=1)
            self.raw = vals
            self.meter.setValue(0)
            self.record_button.setText("● Запись")
            self.preview_button.setEnabled(bool(vals.size))
            self.apply_button.setEnabled(bool(vals.size))
            length_ms = len(vals) * 1000.0 / fmt_rate
            detail = f"Записано {self._fmt(length_ms)}; фрагмент {self._fmt(self.slot_ms)}."
            if self.slot_ms and length_ms > self.slot_ms:
                detail += " Запись длиннее фрагмента: при применении фрагмент будет удлинён."
            elif self.slot_ms and length_ms < self.slot_ms:
                detail += " Запись короче фрагмента: остаток будет заполнен тишиной."
            self.info.setText(detail)

        def _toggle_preview(self):
            if self._player is not None and self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self._player.stop(); self.preview_button.setText("▶ Прослушать с окружением"); return
            if self.raw is None or not len(self.raw):
                return
            x = self._prepared(self.raw)
            def prepare_context(part, take_tail: bool):
                if part is None:
                    return np.zeros(int(self.sample_rate * 1.5), np.float32)
                c = np.asarray(part, dtype=np.float32)
                if c.ndim == 2: c = c.mean(axis=1)
                if self.context_sample_rate != self.sample_rate and len(c):
                    from scipy.signal import resample_poly
                    from math import gcd
                    g = gcd(self.context_sample_rate, self.sample_rate)
                    c = resample_poly(c, self.sample_rate//g, self.context_sample_rate//g)
                ctx_n = int(self.sample_rate * 1.5)
                return c[-ctx_n:] if take_tail else c[:ctx_n]

            before = prepare_context(self.context_before, True)
            after = prepare_context(self.context_after, False)
            middle = x if x.ndim == 1 else x.mean(axis=1)
            preview = np.concatenate([before, middle, after])
            fd, self._preview_path = tempfile.mkstemp(suffix=".wav", prefix="record_preview_")
            import os; os.close(fd)
            pcm = np.clip(np.rint(preview * 32767), -32768, 32767).astype("<i2")
            with wave.open(self._preview_path, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(self.sample_rate); w.writeframes(pcm.tobytes())
            self._output = QAudioOutput(self); self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._output)
            self._player.setSource(QUrl.fromLocalFile(self._preview_path))
            self._player.play(); self.preview_button.setText("■ Остановить")
            self._player.playbackStateChanged.connect(self._preview_state_changed)

        def _preview_state_changed(self, state):
            if state != QMediaPlayer.PlaybackState.PlayingState:
                self.preview_button.setText("▶ Прослушать с окружением")

        def _prepared(self, raw: np.ndarray) -> np.ndarray:
            x = trim_silence(raw, self.sample_rate) if self.trim_check.isChecked() else raw.copy()
            if self.match_check.isChecked() and self.context_audio is not None:
                if isinstance(self.context_audio, (tuple, list)) and len(self.context_audio) == 2:
                    context = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1)
                                              for v in self.context_audio if v is not None])
                else:
                    context = self.context_audio
                x, self.gain_db = match_loudness(x, context)
            else:
                self.gain_db = 0.0
            return x

        def _prepare_result(self):
            if self.raw is None:
                return
            x = self._prepared(self.raw)
            original_ms = len(x) * 1000.0 / self.sample_rate
            if self.slot_ms > 0 and original_ms < self.slot_ms:
                pad = int(round((self.slot_ms - original_ms) * self.sample_rate / 1000.0))
                x = np.pad(x, (0, pad))
            self.result_audio = np.asarray(x, dtype=np.float32)
            self.result_sample_rate = self.sample_rate
            self.accept()

        def closeEvent(self, event):
            self.timer.stop()
            if self._source is not None:
                self._source.stop()
            if self._player is not None:
                self._player.stop()
            if self._preview_path:
                try: Path(self._preview_path).unlink(missing_ok=True)
                except Exception: pass
            super().closeEvent(event)
except ImportError:
    RecordDialog = None  # type: ignore
