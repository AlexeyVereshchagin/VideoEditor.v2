# debug_demo.py
"""
Автоматический сценарий: показывает все возможности движка на тестовом файле.
Запуск: python debug_demo.py [путь_к_видео]
Если путь не указан — генерируется тестовый клип (5 сек, цветные кадры + тон).
"""
import sys
import time
import subprocess
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication

from video_engine import (
    MainWindow, Timeline, Fragment, Marker, WaveformData,
    VideoEngine, MPV_AVAILABLE
)


def generate_test_video(path: str, duration: float = 5.0):
    """Сгенерировать тестовый клип через ffmpeg (если есть)."""
    try:
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"testsrc=duration={duration}:size=640x360:rate=30",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", path
        ], check=True, capture_output=True)
        return True
    except Exception as e:
        print("Не удалось сгенерировать тестовое видео:", e)
        return False


class DemoRunner:
    def __init__(self, video_path: str):
        self.app = QApplication(sys.argv)
        self.win = MainWindow()
        self.win.show()
        self.video_path = video_path
        self.steps = []
        self.step_index = 0
        self._build_steps()
        QTimer.singleShot(800, self._run_next)

    def _build_steps(self):
        w = self.win
        tl = w.timeline

        def step(desc, fn, delay=1200):
            self.steps.append((desc, fn, delay))

        step("1. Загрузка файла и создание фрагмента",
             lambda: self._load_and_fragment())

        step("2. Воспроизведение первого фрагмента",
             lambda: w.engine.play_fragment(0) if w.engine else None)

        step("3. Пауза (щелчок мышью)",
             lambda: w.engine.toggle_pause() if w.engine else None)

        step("4. Seek в середину (установка курсора)",
             lambda: w.engine.seek_timeline(2.0) if w.engine else None)

        step("5. Добавление метки",
             lambda: (tl.add_marker(1.5, "M1"), w.timeline_widget.update()))

        step("6. Разбиение фрагмента",
             lambda: (tl.split_at(2.5), w.timeline_widget.update()))

        step("7. Пометка фрагмента как невоспроизводимого",
             lambda: self._mute_second())

        step("8. Воспроизведение только выделенного фрагмента",
             lambda: self._play_only_first())

        step("9. Масштабирование (эмуляция колесика)",
             lambda: self._zoom())

        step("10. Переход к следующей метке",
             lambda: self._jump_marker())

        step("11. Остановка",
             lambda: w.engine.stop() if w.engine else None, 500)

    def _load_and_fragment(self):
        tl = self.win.timeline
        tl.add_fragment(Fragment(self.video_path, 0.0, 5.0, speed=1.0))
        self.win.timeline_widget.update()
        if AV_AVAILABLE:
            wf = WaveformData.from_file(self.video_path)
            self.win.timeline_widget.set_waveform(wf)
        if self.win.engine:
            self.win.engine.load_file(self.video_path)

    def _mute_second(self):
        tl = self.win.timeline
        if len(tl.fragments) >= 2:
            tl.fragments[1].muted = True
        self.win.timeline_widget.update()

    def _play_only_first(self):
        tl = self.win.timeline
        if tl.fragments and self.win.engine:
            f = tl.fragments[0]
            self.win.engine.play_fragment(0, f.start, f.end)

    def _zoom(self):
        # эмуляция: изменяем view вручную
        tw = self.win.timeline_widget
        tw.view_start, tw.view_end = 0.5, 3.5
        tw.update()

    def _jump_marker(self):
        tl = self.win.timeline
        m = tl.next_marker(self.win.timeline_widget.cursor_time, 1)
        if m and self.win.engine:
            self.win.engine.seek_timeline(m.time)

    def _run_next(self):
        if self.step_index >= len(self.steps):
            print("Демонстрация завершена.")
            QTimer.singleShot(1500, self.app.quit)
            return
        desc, fn, delay = self.steps[self.step_index]
        print(f"[DEMO] {desc}")
        try:
            fn()
        except Exception as e:
            print(f"  Ошибка на шаге: {e}")
        self.step_index += 1
        QTimer.singleShot(delay, self._run_next)


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else None
    if video is None:
        video = "debug_test.mp4"
        if not Path(video).exists():
            print("Генерация тестового видео...")
            if not generate_test_video(video):
                print("ffmpeg не найден. Укажите путь к видео вручную.")
                sys.exit(1)
    if not MPV_AVAILABLE:
        print("ВНИМАНИЕ: python-mpv не установлен — видео не будет воспроизводиться.")
    DemoRunner(video)
    sys.exit(QApplication.exec())


if __name__ == "__main__":
    main()