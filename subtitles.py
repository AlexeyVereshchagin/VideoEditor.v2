"""Субтитры: модель, надпись поверх видео, список фраз, настройки, SRT/ASS.

Фраза — {"start_ms", "end_ms", "text"} на визуальной шкале проекта.
Стиль: x, y — центр надписи в долях области видео; size — высота шрифта в %.
"""
from __future__ import annotations

import re
import threading

from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QDialog, QDialogButtonBox,
    QFontComboBox, QFormLayout, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)

DEFAULT_STYLE = {"font": "Arial", "size": 6.0, "color": "#ffffff",
                 "opacity": 100, "background": 50, "x": 0.5, "y": 0.88}
FLAGS = int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap)


def stamp(ms: float, sep: str = ",") -> str:
    h, rest = divmod(int(round(ms)), 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


def parse_srt(text: str) -> list[dict]:
    t = r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})"
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = re.match(rf"\s*{t}\s*-->\s*{t}", line)
            if m:
                g = m.groups()
                a, b = (int(q[0]) * 3600000 + int(q[1]) * 60000 + int(q[2]) * 1000
                        + int(q[3].ljust(3, "0")) for q in (g[:4], g[4:]))
                body = "\n".join(lines[i + 1:]).strip()
                if body and b > a:
                    out.append({"start_ms": a, "end_ms": b, "text": body})
                break
    return sorted(out, key=lambda c: c["start_ms"])


def to_srt(cues: list[dict]) -> str:
    return "".join(f"{i}\n{stamp(c['start_ms'])} --> {stamp(c['end_ms'])}\n{c['text']}\n\n"
                   for i, c in enumerate(cues, 1))


def layout(text: str, style: dict, width: int, height: int) -> tuple[QFont, QRect]:
    """Шрифт и прямоугольник надписи, целиком лежащий внутри width x height."""
    font = QFont(style["font"])
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    pixel = max(8, round(height * style["size"] / 100))
    while True:
        font.setPixelSize(pixel)
        r = QFontMetrics(font).boundingRect(QRect(0, 0, max(1, int(width * 0.9)), 100000), FLAGS, text)
        w, h = r.width() + 16, r.height() + 8
        if (w <= width and h <= height) or pixel <= 6:
            break
        pixel -= 1
    w, h = min(w, width), min(h, height)
    x = min(max(0, round(style["x"] * width - w / 2)), width - w)
    y = min(max(0, round(style["y"] * height - h / 2)), height - h)
    return font, QRect(x, y, w, h)


def paint_cue(p: QPainter, rect: QRect, text: str, font: QFont, style: dict):
    """Единая отрисовка: и поверх видео, и при впечатывании в кадр."""
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    p.fillRect(rect, QColor(0, 0, 0, round(style["background"] * 2.55)))
    color = QColor(style["color"]); color.setAlphaF(style["opacity"] / 100)
    p.setPen(color); p.setFont(font)
    p.drawText(rect, FLAGS, text)


class Overlay(QWidget):
    """Отдельное прозрачное окно: дочерний виджет mpv перекрыл бы."""
    def __init__(self, window):
        super().__init__(window, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.window_ = window
        self.text, self.font_, self.grab_ = "", QFont(), None
        self.box, self.scale_ = QRect(), 1.0

    def place(self, text: str, area: QRect):
        self.text = text
        # Раскладка в пикселях кадра (как при впечатывании), на экран — масштабом.
        width, height = self.window_.frame_size() or (area.width(), area.height())
        self.font_, self.box = layout(text, self.window_.subtitle_style, width, height)
        self.scale_ = k = area.width() / width
        self.setGeometry(QRect(area.x() + round(self.box.x() * k), area.y() + round(self.box.y() * k),
                               round(self.box.width() * k), round(self.box.height() * k)))
        self.show(); self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        # почти невидимая заливка, чтобы окно ловило мышь и без подложки
        p.fillRect(self.rect(), QColor(0, 0, 0, 1))
        p.scale(self.scale_, self.scale_)
        paint_cue(p, QRect(0, 0, self.box.width(), self.box.height()), self.text,
                  self.font_, self.window_.subtitle_style)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.grab_ = e.globalPosition().toPoint() - self.geometry().center()
            self.window_.history.begin("Переместить субтитры")

    def mouseMoveEvent(self, e):
        if self.grab_ is None:
            return
        area = self.window_.frame_rect()
        c = e.globalPosition().toPoint() - self.grab_ - area.topLeft()
        w, h = max(1, area.width()), max(1, area.height())
        half_w, half_h = self.width() / 2, self.height() / 2
        s = self.window_.subtitle_style
        s["x"] = min(max(c.x(), half_w), w - half_w) / w
        s["y"] = min(max(c.y(), half_h), h - half_h) / h
        self.place(self.text, area)

    def mouseReleaseEvent(self, _):
        if self.grab_ is not None:
            self.grab_ = None
            self.window_.history.commit()
            self.window_._autosave()


class StyleDialog(QDialog):
    """Настройка шрифта и прозрачности с предпросмотром на видео."""
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Настройка субтитров")
        style = window.subtitle_style
        form = QFormLayout(self)
        font = QFontComboBox(); font.setCurrentFont(QFont(style["font"]))
        font.currentFontChanged.connect(lambda f: style.update(font=f.family()))
        form.addRow("Шрифт", font)
        for key, title, low, high in (("size", "Размер, % высоты", 2, 20),
                                      ("opacity", "Непрозрачность текста, %", 10, 100),
                                      ("background", "Непрозрачность подложки, %", 0, 100)):
            slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(low, high)
            slider.setValue(int(style[key]))
            value = QLabel(str(slider.value()))
            slider.valueChanged.connect(lambda v, k=key, l=value: (style.update({k: v}), l.setNum(v)))
            row = QHBoxLayout(); row.addWidget(slider, 1); row.addWidget(value)
            form.addRow(title, row)
        color = QPushButton("Цвет текста…")

        def pick():
            c = QColorDialog.getColor(QColor(style["color"]), self)
            if c.isValid():
                style["color"] = c.name()
        color.clicked.connect(pick)
        form.addRow(color)
        form.addRow(QLabel("Положение меняется мышью прямо на видео."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class TranscriptPanel(QWidget):
    recognized = Signal(str, object, str)   # файл, фразы, ошибка

    def __init__(self, window):
        super().__init__()
        self.window_, self.overlay, self.shown = window, Overlay(window), None
        self.setMinimumWidth(220)
        box = QVBoxLayout(self); box.setContentsMargins(4, 0, 0, 0)
        box.addWidget(QLabel("Транскрибация"))
        self.hide_box = QCheckBox("Скрыть субтитры на экране")
        self.hide_box.toggled.connect(window.set_subtitles_hidden)
        box.addWidget(self.hide_box)
        self.list = QListWidget(); self.list.setWordWrap(True)
        self.list.itemClicked.connect(self.jump)
        self.list.itemDoubleClicked.connect(lambda _: self.edit())
        box.addWidget(self.list, 1)
        row = QHBoxLayout(); box.addLayout(row)
        for title, slot in (("Добавить", self.add), ("Изменить", self.edit), ("Удалить", self.remove)):
            b = QPushButton(title); b.clicked.connect(lambda _=False, f=slot: f()); row.addWidget(b)
        self.auto = QPushButton("Распознать речь")
        self.auto.clicked.connect(self.recognize)
        box.addWidget(self.auto)
        self.recognized.connect(self.on_recognized)
        self.timer = QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(100)

    def tick(self):
        w = self.window_
        cues = w.subtitles if w.media_path else []
        snapshot = [(c["start_ms"], c["text"]) for c in cues]
        if snapshot != self.shown:
            self.shown = snapshot
            self.list.clear()
            self.list.addItems([f"{stamp(a)[:-4]}  {text}" for a, text in snapshot])
        current = next((i for i, c in enumerate(cues)
                        if c["start_ms"] <= w.cursor_ms < c["end_ms"]), -1)
        if current != self.list.property("playing"):
            self.list.setProperty("playing", current)
            self.list.setCurrentRow(current)
        video = w.video_widget
        if (current >= 0 and video.isVisible() and not w.isMinimized()
                and QApplication.activeModalWidget() in (None, w.style_dialog)
                and QApplication.applicationState() == Qt.ApplicationState.ApplicationActive
                and w.overlay_needed()):
            self.overlay.place(cues[current]["text"], w.frame_rect())
        elif self.overlay.grab_ is None:
            self.overlay.hide()

    def selected(self):
        i = self.list.currentRow()
        return self.window_.subtitles[i] if 0 <= i < len(self.window_.subtitles) else None

    def jump(self, _item):
        cue = self.selected()
        if cue:
            self.window_.engine.pause()
            self.window_.set_cursor_ms(cue["start_ms"])

    def ask(self, text=""):
        value, ok = QInputDialog.getMultiLineText(self, "Субтитр", "Текст:", text)
        return value.strip() if ok else ""

    def add(self):
        w = self.window_
        if not w.media_path:
            return
        info = w.get_fragment_info()
        a, b = (info["start_ms"], info["end_ms"]) if info else (w.cursor_ms, w.cursor_ms + 3000)
        text = self.ask()
        if text:
            w.set_subtitles(w.subtitles + [{"start_ms": a, "end_ms": b, "text": text}], "Добавить субтитр")

    def edit(self):
        cue = self.selected()
        text = self.ask(cue["text"]) if cue else ""
        if text:
            self.window_.set_subtitles(
                [dict(c, text=text) if c is cue else c for c in self.window_.subtitles], "Изменить субтитр")

    def remove(self):
        cue = self.selected()
        if cue:
            self.window_.set_subtitles(
                [c for c in self.window_.subtitles if c is not cue], "Удалить субтитр")

    def recognize(self):
        w = self.window_
        if not w.media_path:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            QMessageBox.information(self, "Распознавание", "Установите: pip install faster-whisper")
            return
        if w.subtitles and QMessageBox.question(
                self, "Распознавание", "Заменить имеющиеся субтитры?") != QMessageBox.StandardButton.Yes:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            audio, _sr = w._get_audio_cache()      # 16 кГц, вся монтажная шкала
        finally:
            QApplication.restoreOverrideCursor()
        self.auto.setEnabled(False); self.auto.setText("Распознаётся…")
        media = w.media_path

        from models import ensure_model

        def work():
            try:
                model = WhisperModel(ensure_model("Systran/faster-whisper-small"),
                                     device="cpu", compute_type="int8")
                segments, _ = model.transcribe(audio, vad_filter=True)
                cues = [{"start_ms": s.start * 1000, "end_ms": s.end * 1000, "text": s.text.strip()}
                        for s in segments if s.text.strip()]
                self.recognized.emit(media, cues, "")
            except Exception as exc:
                self.recognized.emit(media, [], str(exc))
        threading.Thread(target=work, daemon=True).start()

    def on_recognized(self, media, cues, error):
        self.auto.setEnabled(True); self.auto.setText("Распознать речь")
        if error:
            QMessageBox.warning(self, "Распознавание", error)
        elif media == self.window_.media_path:
            self.window_.set_subtitles(cues, "Распознать речь")
