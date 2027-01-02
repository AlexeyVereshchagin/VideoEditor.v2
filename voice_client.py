"""Связь редактора с процессом озвучивания voice/worker.py.

Модель работает в отдельном процессе со своим окружением voice/.venv: интерфейс
не зависает, а версии библиотек озвучки не мешают библиотекам редактора.
Процесс запускается при первой озвучке и живёт до выхода, чтобы не загружать
модель каждый раз.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from voice import voice_tts

WORKER = voice_tts.BASE / "worker.py"


def worker_python() -> Path:
    override = os.environ.get("VIDEOEDITOR_VOICE_PYTHON")
    if override:
        return Path(override)
    sub = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
    return voice_tts.BASE.joinpath(".venv", *sub)


class VoiceClient(QObject):
    progress = Signal(str)
    finished = Signal(str)   # путь к готовому WAV
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, parent=None, program: list[str] | None = None):
        super().__init__(parent)
        self._program = program
        self._process: QProcess | None = None
        self._id = 0
        self.busy = False
        self._out = b""
        self._errors = b""

    def speak(self, text: str, voice: str, language: str, out: Path) -> None:
        process = self._ensure()
        if process is None:
            return
        self._id += 1
        self.busy = True
        self._send(cmd="speak", id=self._id, text=text, voice=voice,
                   language=language, out=str(out))

    def stop(self) -> None:
        if self.busy:
            self._send(cmd="stop", id=self._id)

    def shutdown(self) -> None:
        process, self._process = self._process, None
        self.busy = False
        if process is None:
            return
        process.blockSignals(True)
        process.write(b'{"cmd": "quit"}\n')
        process.closeWriteChannel()
        if not process.waitForFinished(1500):
            process.kill()
            process.waitForFinished(1500)

    # --- внутреннее -------------------------------------------------------
    def _send(self, **message) -> None:
        if self._process is not None:
            self._process.write((json.dumps(message) + "\n").encode("utf-8"))

    def _ensure(self) -> QProcess | None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            return self._process
        program = self._program
        if program is None:
            python = worker_python()
            if not python.is_file():
                self.failed.emit("Озвучка не установлена. Запустите install_voice.bat "
                                 "в папке программы.")
                return None
            program = [str(python), "-u", str(WORKER)]
        process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("HF_HOME", str(voice_tts.BASE / "models" / "hf_cache"))
        env.insert("HF_HUB_OFFLINE", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self._read_output)
        process.readyReadStandardError.connect(self._read_errors)
        process.finished.connect(self._exited)
        self._out = self._errors = b""
        process.start(program[0], program[1:])
        if not process.waitForStarted(10000):
            self.failed.emit(f"Не удалось запустить озвучку: {process.errorString()}")
            return None
        self._process = process
        return process

    def _read_errors(self) -> None:
        # Поток надо вычитывать всегда; храним только хвост для сообщения об ошибке.
        if self._process is not None:
            self._errors = (self._errors + bytes(self._process.readAllStandardError()))[-3000:]

    def _read_output(self) -> None:
        if self._process is None:
            return
        self._out += bytes(self._process.readAllStandardOutput())
        *lines, self._out = self._out.split(b"\n")
        for line in lines:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("id") != self._id or not self.busy:
                continue   # ответ на уже отменённый запрос
            event = message.get("event")
            if event == "progress":
                self.progress.emit(message["text"])
                continue
            self.busy = False
            if event == "done":
                self.finished.emit(message["path"])
            elif event == "stopped":
                self.stopped.emit()
            else:
                self.failed.emit(message.get("text", "Неизвестная ошибка"))

    def _exited(self, code: int, _status) -> None:
        self._read_output()
        self._read_errors()
        was_busy, self.busy, self._process = self.busy, False, None
        if was_busy:
            tail = self._errors.decode("utf-8", "replace").strip()[-1200:]
            self.failed.emit(f"Процесс озвучки завершился (код {code}).\n{tail}")
