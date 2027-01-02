"""Окна озвучивания: настройка и обучение голосов, чтение текста своим голосом."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QTextCursor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSlider, QStyle, QVBoxLayout, QWidget,
)

from Record import RecordDialog
from voice import voice_tts
from voice_client import VoiceClient, worker_python

LANGUAGES = ("ru", "en", "de", "fr", "es", "it")
AUDIO_FILTER = "Аудио (*.wav *.mp3 *.flac *.ogg)"


def _button(text: str, slot, tip: str = "") -> QPushButton:
    button = QPushButton(text)
    button.setAutoDefault(False)   # Enter в окне не должен нажимать случайную кнопку
    button.clicked.connect(lambda _checked=False: slot())
    if tip:
        button.setToolTip(tip)
    return button


class _SeekSlider(QSlider):
    """Полоса прокрутки, в которой щелчок переносит сразу в это место."""

    def mousePressEvent(self, event):  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > 0:
            value = QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), int(event.position().x()), self.width())
            self.setValue(value)
            self.sliderMoved.emit(value)
        super().mousePressEvent(event)


class AudioPlayer(QWidget):
    """Прослушивание одного файла: пуск/пауза, стоп, назад, полоса прокрутки."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.play_button = _button("▶", self.toggle, "Пуск / пауза")
        self.stop_button = _button("■", self.player.stop, "Остановить")
        self.back_button = _button("⏪ 5 с", lambda: self.seek(self.player.position() - 5000))
        self.slider = _SeekSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self.seek)
        self.slider.sliderReleased.connect(lambda: self.seek(self.slider.value()))
        self.time = QLabel()
        for widget in (self.play_button, self.stop_button, self.back_button):
            row.addWidget(widget)
        row.addWidget(self.slider, 1)
        row.addWidget(self.time)
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(self._duration)
        self.player.playbackStateChanged.connect(self._state)
        self.release()

    def load(self, path: str, play: bool = False) -> None:
        self.release()
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.setEnabled(True)
        if play:
            self.player.play()

    def release(self) -> None:
        """Отпускает файл, чтобы его можно было удалить (важно в Windows)."""
        self.player.stop()
        self.player.setSource(QUrl())
        self.slider.setRange(0, 0)
        self._position(0)
        self.setEnabled(False)

    def toggle(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def seek(self, position: int) -> None:
        self.player.setPosition(max(0, min(int(position), self.player.duration())))

    @staticmethod
    def _clock(ms: int) -> str:
        minutes, seconds = divmod(max(0, ms) // 1000, 60)
        return f"{minutes:02d}:{seconds:02d}"

    def _position(self, position: int) -> None:
        if not self.slider.isSliderDown():
            self.slider.setValue(position)
        self.time.setText(f"{self._clock(position)} / {self._clock(self.player.duration())}")

    def _duration(self, duration: int) -> None:
        self.slider.setRange(0, duration)
        self._position(self.player.position())

    def _state(self, state) -> None:
        self.play_button.setText("⏸" if state == QMediaPlayer.PlaybackState.PlayingState else "▶")


class SampleRecordDialog(RecordDialog if RecordDialog else QDialog):
    """Диалог записи редактора, переделанный под запись образца голоса."""

    def __init__(self, parent, phrase: str, sample_rate: int):
        super().__init__(parent, 0.0, sample_rate, None, None, True, False)
        self.setWindowTitle("Запись образца голоса")
        self.caption.setText("Прочитайте вслух с нужной эмоцией (8–15 секунд):\n\n" + phrase)
        self.caption.setWordWrap(True)
        self.match_check.hide()
        self.preview_button.setText("▶ Прослушать")
        self.apply_button.setText("Сохранить образец")
        self.resize(620, 380)

    def _toggle_preview(self):
        super()._toggle_preview()
        if self.preview_button.text().startswith("▶"):
            self.preview_button.setText("▶ Прослушать")

    def _preview_state_changed(self, state):
        if state != QMediaPlayer.PlaybackState.PlayingState:
            self.preview_button.setText("▶ Прослушать")

    def done(self, result):
        self.timer.stop()
        if self._source is not None:
            self._source.stop()
            self._source = None
        if self._player is not None:
            self._player.stop()
        super().done(result)


class VoiceSettingsDialog(QDialog):
    """Голоса и их обучение: образцы на каждую эмоцию."""

    def __init__(self, parent=None, voice: str = "", sample_rate: int = 48000):
        super().__init__(parent)
        voice_tts.adopt_legacy_samples()
        self.sample_rate = sample_rate
        self.setWindowTitle("Голос: настройка и обучение")
        self.resize(900, 620)
        root = QVBoxLayout(self)

        hint = QLabel("Обучение — это образцы вашей речи. Выберите голос и эмоцию, прочитайте "
                      "фразу. Обязателен образец «нейтрально»; остальные эмоции без образца "
                      "берут его. Используется самый новый образец эмоции.")
        hint.setWordWrap(True)
        root.addWidget(hint)
        columns = QHBoxLayout()
        root.addLayout(columns, 1)

        voices_box = QGroupBox("Голоса")
        voices_layout = QVBoxLayout(voices_box)
        self.voice_list = QListWidget()
        voices_layout.addWidget(self.voice_list, 1)
        voices_layout.addWidget(_button("Новый голос…", self.new_voice))
        voices_layout.addWidget(_button("Импорт из VoiceClone…", self.import_folder,
                                        "Указать папку voices программы VoiceClone"))
        self.delete_voice_button = _button("Удалить голос", self.delete_voice)
        voices_layout.addWidget(self.delete_voice_button)
        columns.addWidget(voices_box, 2)

        styles_box = QGroupBox("Эмоции")
        styles_layout = QVBoxLayout(styles_box)
        self.style_list = QListWidget()
        styles_layout.addWidget(self.style_list)
        columns.addWidget(styles_box, 2)

        samples_box = QGroupBox("Образцы")
        samples = QVBoxLayout(samples_box)
        self.phrase = QLabel()
        self.phrase.setWordWrap(True)
        samples.addWidget(self.phrase)
        self.sample_list = QListWidget()
        samples.addWidget(self.sample_list, 1)
        grid = QGridLayout()
        self.record_button = _button("● Записать…", self.record)
        self.add_button = _button("Добавить файл…", self.add_file)
        self.use_button = _button("Сделать основным", self.use_sample)
        self.delete_button = _button("Удалить образец", self.delete_sample)
        for index, button in enumerate((self.record_button, self.add_button,
                                        self.use_button, self.delete_button)):
            grid.addWidget(button, index // 2, index % 2)
        samples.addLayout(grid)
        self.player = AudioPlayer()
        samples.addWidget(self.player)
        columns.addWidget(samples_box, 5)

        ready = voice_tts.model_ready() and worker_python().is_file()
        state = QLabel("Модель озвучивания установлена." if ready else
                       "Модель озвучивания не установлена: запустите install_voice.bat. "
                       "Образцы можно записывать уже сейчас.")
        state.setWordWrap(True)
        root.addWidget(state)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Закрыть")
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.voice_list.currentItemChanged.connect(lambda *_: self.refresh_styles())
        self.style_list.currentItemChanged.connect(lambda *_: self.refresh_samples())
        self.sample_list.currentItemChanged.connect(lambda *_: self._sample_selected())
        self.refresh_voices(voice)

    # --- состояние --------------------------------------------------------
    def voice(self) -> str:
        item = self.voice_list.currentItem()
        return item.text() if item else ""

    def emotion(self) -> str:
        item = self.style_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else "neutral"

    def sample(self) -> Path | None:
        item = self.sample_list.currentItem()
        return Path(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def refresh_voices(self, select: str = "") -> None:
        if not voice_tts.list_voices():
            voice_tts.create_voice(voice_tts.DEFAULT_VOICE)
        select = select or self.voice()
        names = voice_tts.list_voices()
        self.voice_list.blockSignals(True)
        self.voice_list.clear()
        self.voice_list.addItems(names)
        self.voice_list.setCurrentRow(names.index(select) if select in names else 0)
        self.voice_list.blockSignals(False)
        self.refresh_styles()

    def refresh_styles(self) -> None:
        current = self.emotion()
        self.style_list.blockSignals(True)
        self.style_list.clear()
        for key, style in voice_tts.STYLES.items():
            count = len(voice_tts.voice_files(self.voice(), key))
            item = QListWidgetItem(f"{style.title} — {count}" if count else f"{style.title} — нет")
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.style_list.addItem(item)
            if key == current:
                self.style_list.setCurrentItem(item)
        self.style_list.blockSignals(False)
        self.refresh_samples()

    def refresh_samples(self) -> None:
        self.player.release()
        self.phrase.setText("Фраза для чтения: " + voice_tts.SAMPLE_PHRASES[self.emotion()])
        self.sample_list.blockSignals(True)
        self.sample_list.clear()
        files = voice_tts.voice_files(self.voice(), self.emotion())
        for number, path in enumerate(reversed(files)):
            item = QListWidgetItem(path.name + ("   ✓ используется" if number == 0 else ""))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.sample_list.addItem(item)
        self.sample_list.blockSignals(False)
        if files:
            self.sample_list.setCurrentRow(0)
        self._sample_selected()

    def _sample_selected(self) -> None:
        path = self.sample()
        self.use_button.setEnabled(bool(path))
        self.delete_button.setEnabled(bool(path))
        self.record_button.setEnabled(RecordDialog is not None)
        if path:
            self.player.load(path)
        else:
            self.player.release()

    # --- действия ---------------------------------------------------------
    def _error(self, error) -> None:
        QMessageBox.warning(self, "Голос", str(error))

    def _ask_name(self, suggested: str = "") -> str:
        name, ok = QInputDialog.getText(self, "Новый голос", "Имя голоса:", text=suggested)
        return name if ok else ""

    def new_voice(self) -> None:
        name = self._ask_name()
        if name:
            try:
                self.refresh_voices(voice_tts.create_voice(name))
            except (OSError, ValueError) as error:
                self._error(error)

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Папка voices программы VoiceClone")
        if not folder:
            return
        name = self._ask_name("Из VoiceClone")
        if not name:
            return
        try:
            source = Path(folder)
            if (source / "voices").is_dir():
                source = source / "voices"
            count = voice_tts.import_voice_folder(source, name)
            self.refresh_voices(voice_tts.check_voice_name(name))
            QMessageBox.information(self, "Голос", f"Перенесено образцов: {count}.")
        except (OSError, ValueError) as error:
            self._error(error)

    def delete_voice(self) -> None:
        name = self.voice()
        if not name or QMessageBox.question(
                self, "Удаление голоса",
                f"Удалить голос «{name}» со всеми образцами?") != QMessageBox.StandardButton.Yes:
            return
        self.player.release()
        try:
            voice_tts.delete_voice(name)
        except (OSError, ValueError) as error:
            self._error(error)
        self.voice_list.setCurrentRow(-1)
        self.refresh_voices()

    def record(self) -> None:
        self.player.release()
        dialog = SampleRecordDialog(self, voice_tts.SAMPLE_PHRASES[self.emotion()], self.sample_rate)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_audio is not None:
            try:
                self.save_recording(dialog.result_audio, dialog.result_sample_rate)
            except (OSError, ValueError) as error:
                self._error(error)
        self.refresh_styles()

    def save_recording(self, audio: np.ndarray, rate: int) -> Path:
        import soundfile as sf
        if len(audio) < 3 * rate:
            raise ValueError("Слишком коротко: нужно хотя бы 3 секунды, лучше 8–15.")
        if float(np.abs(audio).max()) < 0.02:
            raise ValueError("Запись почти без звука. Проверьте микрофон.")
        path = voice_tts.new_sample_path(self.voice(), self.emotion())
        sf.write(str(path), audio, rate, subtype="PCM_16")
        return path

    def add_file(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Образец голоса", "", AUDIO_FILTER)
        if not name:
            return
        try:
            voice_tts.import_sample(Path(name), self.voice(), self.emotion())
        except Exception as error:   # soundfile бросает свои типы ошибок
            self._error(error)
        self.refresh_styles()

    def use_sample(self) -> None:
        path = self.sample()
        if path:
            newest = voice_tts.voice_files(self.voice(), self.emotion())[-1].stat().st_mtime
            os.utime(path, (newest + 1, newest + 1))
            self.refresh_samples()

    def delete_sample(self) -> None:
        path = self.sample()
        if not path or QMessageBox.question(
                self, "Удаление образца",
                f"Удалить {path.name}?") != QMessageBox.StandardButton.Yes:
            return
        self.player.release()
        try:
            path.unlink()
        except OSError as error:
            self._error(error)
        self.refresh_styles()

    def done(self, result):
        self.player.release()
        super().done(result)


class SpeakDialog(QDialog):
    """Выбор голоса и текста, озвучивание и прослушивание. ОК отдаёт готовый WAV.

    После Accepted: result_path — файл, target — "new" | "insert" | "replace".
    """

    def __init__(self, client: VoiceClient, parent=None, *, text: str = "", voice: str = "",
                 language: str = "ru", can_insert: bool = False, can_replace: bool = False,
                 default_target: str = "new", sample_rate: int = 48000):
        super().__init__(parent)
        voice_tts.adopt_legacy_samples()
        self.client = client
        self.sample_rate = sample_rate
        self.result_path: str | None = None
        self._ready: str | None = None          # последняя удачная озвучка
        self._made: list[str] = []              # всё созданное за время окна
        self._request: tuple | None = None      # что озвучивается сейчас
        self._spoken: tuple | None = None       # что озвучено в _ready
        self.setWindowTitle("Прочитать текст голосом")
        self.resize(860, 640)
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel("Голос:"))
        self.voice_combo = QComboBox()
        top.addWidget(self.voice_combo, 1)
        self.settings_button = _button("Настройка и обучение…", self.open_settings)
        top.addWidget(self.settings_button)
        top.addWidget(QLabel("Язык:"))
        self.language_combo = QComboBox()
        self.language_combo.addItems(LANGUAGES)
        self.language_combo.setCurrentText(language)
        top.addWidget(self.language_combo)
        top.addWidget(_button("Открыть текст из файла…", self.open_text))
        root.addLayout(top)

        commands = QGridLayout()
        emotions = [(style.title, lambda key=key: self.insert_emotion(key))
                    for key, style in voice_tts.STYLES.items()]
        others = [("пауза", lambda: self.insert_value("пауза", "1")),
                  ("скорость", lambda: self.insert_value("скорость", "1.2")),
                  ("громкость", lambda: self.insert_value("громкость", "1.3")),
                  ("сброс", lambda: self.insert_plain("[сброс] ")),
                  ("+ ударение", lambda: self.insert_plain("+"))]
        for row, group in enumerate((emotions, others)):
            for column, (title, slot) in enumerate(group):
                commands.addWidget(_button(title, slot), row, column)
        root.addLayout(commands)

        self.editor = QPlainTextEdit()
        self.editor.setPlainText(text)
        self.editor.setPlaceholderText(
            "Введите текст или откройте файл. Команды: [радость] Ура! [пауза 0.7] "
            "Ударение: знак «+» перед гласной — зам+ок.")
        root.addWidget(self.editor, 1)

        speak_row = QHBoxLayout()
        self.speak_button = _button("▶ Озвучить", self.speak)
        self.stop_button = _button("■ Стоп", self.stop)
        self.stop_button.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        speak_row.addWidget(self.speak_button)
        speak_row.addWidget(self.stop_button)
        speak_row.addWidget(self.progress, 1)
        root.addLayout(speak_row)
        self.status = QLabel("Готово к озвучиванию.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.player = AudioPlayer()
        root.addWidget(self.player)

        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("Результат:"))
        self.target_combo = QComboBox()
        if can_insert:
            self.target_combo.addItem("Вставить в позицию курсора", "insert")
        if can_replace:
            self.target_combo.addItem("Заменить фрагмент под курсором", "replace")
        self.target_combo.addItem("Открыть как новый файл", "new")
        self.target_combo.setCurrentIndex(max(0, self.target_combo.findData(default_target)))
        bottom.addWidget(self.target_combo)
        bottom.addStretch(1)
        self.ok_button = _button("ОК", self.accept)
        self.ok_button.setEnabled(False)
        bottom.addWidget(self.ok_button)
        bottom.addWidget(_button("Отмена", self.reject))
        root.addLayout(bottom)

        client.progress.connect(self._on_progress)
        client.finished.connect(self._on_finished)
        client.failed.connect(self._on_failed)
        client.stopped.connect(self._on_stopped)
        self.refresh_voices(voice)

    @property
    def target(self) -> str:
        return self.target_combo.currentData()

    def text(self) -> str:
        return self.editor.toPlainText()

    def refresh_voices(self, select: str = "") -> None:
        select = select or self.voice_combo.currentText()
        self.voice_combo.clear()
        self.voice_combo.addItems(voice_tts.list_voices() or [voice_tts.DEFAULT_VOICE])
        self.voice_combo.setCurrentIndex(max(0, self.voice_combo.findText(select)))

    def open_settings(self) -> None:
        self.player.player.pause()
        dialog = VoiceSettingsDialog(self, self.voice_combo.currentText(), self.sample_rate)
        dialog.exec()
        self.refresh_voices(dialog.voice())

    # --- текст и команды --------------------------------------------------
    def load_text(self, path: Path) -> None:
        content = voice_tts.read_text(Path(path))
        cursor = self.editor.textCursor()     # замену можно отменить по Ctrl+Z
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(content)

    def open_text(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Текстовый файл", "",
                                              "Текст (*.txt);;Все файлы (*)")
        if name:
            try:
                self.load_text(Path(name))
            except (OSError, UnicodeError) as error:
                QMessageBox.warning(self, "Текст", str(error))

    def insert_plain(self, value: str) -> None:
        self.editor.insertPlainText(value)
        self.editor.setFocus()

    def insert_emotion(self, key: str) -> None:
        """Ставит команду перед курсором; выделенный текст получает эмоцию целиком."""
        tag = f"[{voice_tts.STYLES[key].title}] "
        cursor = self.editor.textCursor()
        if cursor.hasSelection():
            selected = cursor.selectedText().replace("\u2029", "\n")
            # после выделения возвращается эмоция, действовавшая до него
            before = self.text()[:cursor.selectionStart()]
            previous = "neutral"
            for found in voice_tts.TAG_RE.findall(before):
                name = " ".join(found.lower().split())
                if name in voice_tts.ALIASES:
                    previous = voice_tts.ALIASES[name]
                elif name in ("сброс", "reset", "/"):
                    previous = "neutral"
            cursor.insertText(f"{tag}{selected} [{voice_tts.STYLES[previous].title}] ")
            self.editor.setFocus()
        else:
            self.insert_plain(tag)

    def insert_value(self, command: str, value: str) -> None:
        """Вставляет команду с числом и выделяет число, чтобы его сразу изменить."""
        self.editor.insertPlainText(f"[{command} {value}] ")
        cursor = self.editor.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Left, n=len(value) + 2)
        cursor.movePosition(QTextCursor.MoveOperation.Right,
                            QTextCursor.MoveMode.KeepAnchor, len(value))
        self.editor.setTextCursor(cursor)
        self.editor.setFocus()

    # --- озвучивание ------------------------------------------------------
    def _current(self) -> tuple:
        return (self.text(), self.voice_combo.currentText(), self.language_combo.currentText())

    def _set_busy(self, busy: bool) -> None:
        for widget in (self.speak_button, self.voice_combo, self.language_combo,
                       self.settings_button):
            widget.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.ok_button.setEnabled(not busy and self._ready is not None)

    def speak(self) -> None:
        text, voice, language = self._current()
        try:   # ошибки в командах и образцах видны сразу, без загрузки модели
            segments = voice_tts.parse_script(text)
            if not any(s.text for s in segments):
                raise ValueError("Нет текста для озвучивания.")
            for emotion in {s.emotion for s in segments if s.text}:
                voice_tts.reference_for(voice, emotion)
        except ValueError as error:
            self.status.setText(f"Ошибка: {error}")
            return
        self.player.player.pause()
        self._request = (text, voice, language)
        self._set_busy(True)
        self.progress.setRange(0, 0)
        self.status.setText("Запускаю озвучку (первый раз это долго)…")
        self.client.speak(text, voice, language, voice_tts.default_output())

    def stop(self) -> None:
        self.player.player.stop()
        if self._request is not None:
            self.status.setText("Остановлю после текущего фрагмента…")
            self.client.stop()

    def _idle(self, message: str) -> None:
        self._request = None
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._set_busy(False)
        self.status.setText(message)

    def _on_progress(self, message: str) -> None:
        if self._request is None:
            return
        self.status.setText(message)
        found = re.match(r"Фрагмент (\d+)/(\d+)", message)
        if found:
            self.progress.setRange(0, int(found[2]))
            self.progress.setValue(int(found[1]) - 1)

    def _on_finished(self, path: str) -> None:
        if self._request is None:
            return
        self._spoken, self._ready = self._request, path
        self._made.append(path)
        self._idle("Готово. Прослушайте результат и нажмите ОК.")
        self.progress.setValue(1)
        self.player.load(path, play=True)

    def _on_failed(self, message: str) -> None:
        if self._request is not None:
            self._idle(f"Ошибка: {message}")

    def _on_stopped(self) -> None:
        if self._request is not None:
            self._idle("Остановлено.")

    # --- закрытие ---------------------------------------------------------
    def accept(self) -> None:
        if self._ready is None or self._request is not None:
            return
        if self._current() != self._spoken and QMessageBox.question(
                self, "Озвучка устарела",
                "Текст или голос изменены после озвучивания. Взять прежнюю запись?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.result_path = self._ready
        super().accept()

    def done(self, result):
        if self._request is not None:
            self.client.stop()
            self._request = None
        self.player.release()
        for signal, slot in ((self.client.progress, self._on_progress),
                             (self.client.finished, self._on_finished),
                             (self.client.failed, self._on_failed),
                             (self.client.stopped, self._on_stopped)):
            signal.disconnect(slot)
        for path in self._made:
            if path != self.result_path:
                Path(path).unlink(missing_ok=True)
        super().done(result)
