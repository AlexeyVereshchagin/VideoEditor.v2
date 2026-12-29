# debug_demo.py
"""
Демонстрация возможностей Video Engine.

Способы запуска:
  * Меню «Демо» → любой шаг (ручной запуск по одному пункту).
  * Меню «Демо» → «▶ Старт авто-демо» (последовательный прогон).
  * Пункт меню «Старт» (F5) — воспроизведение таймлайна с начала.
  * Меню «Файл» → «Открыть видео…».
  * Кнопки в нижней панели — дублируют основные действия.

Запуск из консоли:
    python debug_demo.py [path_to_video] [--manual]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Tuple

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from video_engine import (
    AV_AVAILABLE,
    Fragment,
    MainWindow,
    MPV_AVAILABLE,
    WaveformData,
)


def generate_test_video(path: str, duration: float = 6.0) -> bool:
    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i",
                f"testsrc=duration={duration}:size=640x360:rate=30",
                "-f", "lavfi", "-i",
                f"sine=frequency=440:duration={duration}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                path,
            ],
            check=True, capture_output=True,
        )
        return True
    except Exception as e:
        print("Не удалось сгенерировать тестовое видео:", e)
        return False


class DemoWindow(MainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Video Engine — демо")

        # --- нижняя панель: подпись + кнопки ---
        central = self.centralWidget()
        layout = central.layout()

        self.caption = QLabel("Готово. Используйте меню «Демо» или пункт «Старт».")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setStyleSheet(
            "font-size: 16px; padding: 6px; background: #2b2b2b; color: #fff;"
        )
        layout.addWidget(self.caption)

        btn_row = QHBoxLayout()
        self.btn_auto = QPushButton("▶ Авто-демо")
        self.btn_pause = QPushButton("⏸ Пауза демо")
        self.btn_manual = QPushButton("✋ Ручной режим")
        self.btn_open = QPushButton("📂 Открыть видео")

        self.btn_auto.clicked.connect(self.start_auto_demo)
        self.btn_pause.clicked.connect(self.toggle_demo_pause)
        self.btn_manual.clicked.connect(self.enter_manual_mode)
        self.btn_open.clicked.connect(self.open_video_dialog)

        btn_row.addWidget(self.btn_auto)
        btn_row.addWidget(self.btn_pause)
        btn_row.addWidget(self.btn_manual)
        btn_row.addWidget(self.btn_open)
        layout.addLayout(btn_row)

        # --- состояние демо ---
        self.steps: List[Tuple[str, Callable[[], None], int]] = []
        self.step_index = 0
        self.demo_timer = QTimer(self)
        self.demo_timer.setSingleShot(True)
        self.demo_timer.timeout.connect(self._run_next_step)
        self.demo_paused = False
        self.video_path = ""
        self._demo_active = False

        # --- меню ---
        self.menu_demo = None  # заполняется в _build_menu_bar
        self._build_steps()
        self._build_menu_bar()

    # ------------------------------------------------------------------
    # Меню
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        # --- Файл ---
        file_menu = mb.addMenu("Файл")
        file_menu.addAction("📂 Открыть видео…", self.open_video_dialog)
        file_menu.addAction("🧪 Загрузить/сгенерировать тестовое видео", self.load_or_generate_test)
        file_menu.addSeparator()
        file_menu.addAction("Выход", self.close)

        # --- Старт (верхний пункт строки меню) ---
        start_act = QAction("Старт", self)
        start_act.setShortcut(QKeySequence("F5"))
        start_act.setStatusTip("Воспроизведение таймлайна с начала")
        start_act.triggered.connect(self._on_start_playback)
        mb.addAction(start_act)

        # --- Демо (подменю с ручными шагами) ---
        self.menu_demo = mb.addMenu("Демо")
        self._populate_demo_menu()

        # --- Ручной режим ---
        manual_act = QAction("Ручной режим", self)
        manual_act.triggered.connect(self.enter_manual_mode)
        mb.addAction(manual_act)

    def _populate_demo_menu(self) -> None:
        """Заполнить меню «Демо» пунктами: авто-демо + каждый шаг вручную."""
        m = self.menu_demo
        if m is None:
            return
        m.clear()

        m.addAction("▶ Старт авто-демо", self.start_auto_demo)
        m.addAction("⏸ Пауза/продолжить демо", self.toggle_demo_pause)
        m.addAction("🔄 Сброс состояния (очистить таймлайн)", self.reset_timeline_state)
        m.addSeparator()

        # Ручной запуск каждого шага
        for i, (caption, _fn, _delay) in enumerate(self.steps, 1):
            act = QAction(f"{i}. {caption}", self)
            act.triggered.connect(self._make_manual_step_runner(i - 1))
            m.addAction(act)

        m.addSeparator()
        m.addAction("✋ Перейти в ручной режим", self.enter_manual_mode)

    def _make_manual_step_runner(self, idx: int) -> Callable[[], None]:
        def _run() -> None:
            self.run_step_manual(idx)
        return _run

    # ------------------------------------------------------------------
    # Ручной запуск отдельного шага
    # ------------------------------------------------------------------
    def run_step_manual(self, idx: int) -> None:
        """
        Выполнить один шаг демонстрации по индексу (0-based).
        Авто-демо при этом останавливается.
        """
        if idx < 0 or idx >= len(self.steps):
            return
        # остановить автопрогон, если идёт
        self.demo_timer.stop()
        self._demo_active = False
        self.demo_paused = False

        caption, fn, _delay = self.steps[idx]
        self.set_caption(caption)
        try:
            fn()
        except Exception as e:
            self.set_caption(f"Ошибка на шаге {idx + 1}: {e}")
            print(f"[DEMO] Ошибка на шаге {idx + 1}: {e}")

    def reset_timeline_state(self) -> None:
        """Сбросить таймлайн/метки/выделения/курсор, оставив загруженный файл."""
        self.demo_timer.stop()
        self._demo_active = False
        self.demo_paused = False
        self.engine.pause()
        self.timeline.clear()
        self.timeline_widget.set_waveform(None)
        self.timeline_widget.set_cursor_vis(0.0)
        self.timeline_widget.view_start = 0.0
        self.timeline_widget.view_end = 10.0
        self.timeline_widget.update()
        self._refresh_status()
        if self.video_path:
            self.load_video(self.video_path)
        self.set_caption("Состояние сброшено.")

    # ------------------------------------------------------------------
    # Пункт меню «Старт»
    # ------------------------------------------------------------------
    def _on_start_playback(self) -> None:
        """Пункт меню «Старт»: воспроизведение с начала таймлайна."""
        if self.timeline.visual_duration() <= 0:
            if self.video_path:
                self.load_video(self.video_path)
            elif Path("debug_test.mp4").exists():
                self.load_video("debug_test.mp4")
            else:
                self.set_caption("Нет видео: Файл → Открыть видео…")
                return

        # остановить автодемо
        self.demo_timer.stop()
        self._demo_active = False
        self.demo_paused = False

        self.engine.play_from_vis(0.0)
        self.set_caption("Старт: воспроизведение с начала")

    # ------------------------------------------------------------------
    # Загрузка видео
    # ------------------------------------------------------------------
    def set_caption(self, text: str) -> None:
        self.caption.setText(text)
        print(f"[DEMO] {text}")

    def load_video(self, path: str) -> None:
        self.video_path = path
        self.timeline.clear()
        self.timeline_widget.waveform = None
        self.timeline_widget.view_start = 0.0
        self.timeline_widget.view_end = 10.0

        dur = self.timeline.probe_duration(path)
        if dur <= 0:
            dur = 6.0
        frag = self.timeline.read_file_as_fragment(
            path, 0.0, dur, speed=1.0, muted=False, label="main"
        )
        self.timeline.add_fragment(frag)

        if AV_AVAILABLE:
            self.set_caption("Анализ аудиодорожки...")
            QApplication.processEvents()
            wf = WaveformData.from_file(path)
            self.timeline_widget.set_waveform(wf)

        self.timeline_widget.view_start = 0.0
        self.timeline_widget.view_end = max(0.1, self.timeline.visual_duration())
        self.timeline_widget.set_cursor_vis(0.0)
        self.timeline_widget.update()
        self._refresh_status()

    def load_or_generate_test(self) -> None:
        path = "debug_test.mp4"
        if not Path(path).exists():
            self.set_caption("Генерация тестового видео через ffmpeg...")
            QApplication.processEvents()
            if not generate_test_video(path):
                self.set_caption("ffmpeg не найден. Используйте «Открыть видео…».")
                return
        self.load_video(path)
        self.set_caption(f"Загружено: {Path(path).name}")

    def open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть видео", "",
            "Видео (*.mp4 *.mkv *.avi *.mov *.webm);;Все файлы (*)"
        )
        if path:
            self.load_video(path)
            self.set_caption(f"Загружено: {Path(path).name}")

    # ------------------------------------------------------------------
    # Ручной режим
    # ------------------------------------------------------------------
    def enter_manual_mode(self) -> None:
        self.demo_timer.stop()
        self._demo_active = False
        self.demo_paused = False
        self.engine.pause()
        self.set_caption(
            "Ручной режим: клик — пауза/установка курсора, ПКМ — меню, колесо — масштаб"
        )
        if not self.video_path and self.timeline.visual_duration() <= 0:
            self.open_video_dialog()

    def toggle_demo_pause(self) -> None:
        self.demo_paused = not self.demo_paused
        if self.demo_paused:
            self.demo_timer.stop()
            self.set_caption("Демо приостановлено")
        else:
            self.set_caption("Демо продолжено")
            if self._demo_active:
                self._run_next_step()

    # ------------------------------------------------------------------
    # Авто-демо
    # ------------------------------------------------------------------
    def start_auto_demo(self) -> None:
        if not self.video_path:
            if not Path("debug_test.mp4").exists():
                self.set_caption("Генерация тестового видео через ffmpeg...")
                QApplication.processEvents()
                if not generate_test_video("debug_test.mp4"):
                    self.set_caption("ffmpeg не найден. Нажмите «Открыть видео».")
                    return
            self.load_video("debug_test.mp4")
        else:
            # чистое состояние перед прогоном
            self.load_video(self.video_path)

        self.demo_paused = False
        self._demo_active = True
        self.step_index = 0
        self._run_next_step()

    def _build_steps(self) -> None:
        self.steps.clear()
        tl = self.timeline
        w = self

        def step(caption: str, fn: Callable[[], None], delay_ms: int = 1400) -> None:
            self.steps.append((caption, fn, delay_ms))

        step("Файл прочитан как фрагмент; волна построена", lambda: None, 1200)

        step(
            "Разбиваем фрагмент на два (split в середине)",
            lambda: w.api_split_at(tl.visual_duration() / 2.0),
            1200,
        )

        step(
            "Задаём скорость второму блоку 1.5x",
            lambda: self._set_second_speed(1.5),
            1000,
        )

        step(
            "Добавляем три метки",
            lambda: self._add_demo_markers(),
            1100,
        )

        step(
            "Выделяем фрагмент на аудиоэкране цветом и штриховкой",
            lambda: w.api_highlight(0.3, 1.3, "#ff8800", True, "HL"),
            1100,
        )

        step(
            "Воспроизводим таймлайн (gapless между фрагментами)",
            lambda: w.engine.play_from_vis(0.0),
            2200,
        )

        step(
            "Клик во время воспроизведения = пауза",
            lambda: w.engine.pause(),
            1100,
        )

        step(
            "Клик при паузе = установка курсора + показ кадра; API даёт абсолютное время и позицию в блоке",
            lambda: self._demo_cursor_api(),
            1600,
        )

        step(
            "Помечаем второй блок как невоспроизводимый (muted, штриховка)",
            lambda: self._mute_second(),
            1300,
        )

        step(
            "Воспроизведение таймлайна: muted-блок пропускается",
            lambda: w.engine.play_from_vis(0.0),
            2000,
        )

        step(
            "Ставим курсор на muted-блок — показывается соответствующий кадр",
            lambda: self._cursor_on_muted(),
            1600,
        )

        step(
            "Отдельное воспроизведение muted-фрагмента",
            lambda: w.api_play_fragment(1),
            1800,
        )

        step(
            "Шаг по меткам вперёд",
            lambda: w.api_step_marker(+1, False),
            1100,
        )

        step(
            "Шаг по меткам через одну назад",
            lambda: w.api_step_marker(-1, True),
            1100,
        )

        step(
            "Переход в начало",
            lambda: w.api_goto_start(),
            1100,
        )

        step(
            "Переход в конец",
            lambda: w.api_goto_end(),
            1100,
        )

        step(
            "Масштабирование колесом относительно курсора (эмуляция)",
            lambda: self._demo_zoom(),
            1300,
        )

        step(
            "Вставка фрагмента из того же файла (split+insert)",
            lambda: self._demo_insert(),
            1300,
        )

        step(
            "Внешнее контекстное меню задаётся объектом (провайдером)",
            lambda: self._demo_menu_provider(),
            1500,
        )

        step(
            "Демонстрация завершена. Можно продолжить вручную.",
            lambda: None,
            600,
        )

    # ------------------------------------------------------------------
    # Реализации шагов
    # ------------------------------------------------------------------
    def _set_second_speed(self, speed: float) -> None:
        if len(self.timeline.fragments) >= 2:
            self.timeline.fragments[1].speed = speed
            self.timeline_widget.update()

    def _add_demo_markers(self) -> None:
        total = self.timeline.visual_duration()
        if total <= 0:
            return
        self.api_add_marker(total * 0.2, "M1")
        self.api_add_marker(total * 0.5, "M2", "#66ff66")
        self.api_add_marker(total * 0.8, "M3", "#ff66ff")

    def _demo_cursor_api(self) -> None:
        total = self.timeline.visual_duration()
        if total <= 0:
            return
        t_vis = total * 0.35
        self.api_set_cursor_vis(t_vis)
        abs_s = self.api_get_cursor_absolute()
        idx, local = self.api_get_cursor_in_block()
        self.set_caption(
            f"API курсора: absolute={abs_s:.3f} c, "
            f"block #{idx} local={local:.3f} c"
        )
        self.timeline_widget.set_cursor_vis(t_vis)

    def _mute_second(self) -> None:
        if len(self.timeline.fragments) >= 2:
            self.timeline.fragments[1].muted = True
            self.timeline_widget.update()
            self._refresh_status()

    def _cursor_on_muted(self) -> None:
        if len(self.timeline.fragments) >= 2:
            acc = self.timeline.fragments[0].duration
            mid = acc + self.timeline.fragments[1].duration * 0.5
            self.engine.show_frame_at_vis(mid)
            self.timeline_widget.set_cursor_vis(mid)

    def _demo_zoom(self) -> None:
        tw = self.timeline_widget
        total = self.timeline.visual_duration()
        if total > 0:
            tw.view_start = total * 0.15
            tw.view_end = total * 0.65
            tw.update()

    def _demo_insert(self) -> None:
        if not self.video_path:
            return
        total = self.timeline.visual_duration()
        pos = total * 0.5
        dur = self.timeline.probe_duration(self.video_path) or 2.0
        frag = self.timeline.read_file_as_fragment(
            self.video_path,
            start=min(1.0, dur * 0.2),
            end=min(2.0, dur),
            speed=1.25,
            muted=False,
            label="inserted",
        )
        self.api_insert_fragment(frag, pos)

    def _demo_menu_provider(self) -> None:
        def provider(pos, window):
            return {
                "Внешний пункт 1: добавить метку": lambda: window.api_add_marker(),
                "Внешний пункт 2: в начало": lambda: window.api_goto_start(),
                "Внешний пункт 3: в конец": lambda: window.api_goto_end(),
            }

        self.set_context_menu_provider(provider)
        self.set_caption(
            "Провайдер контекстного меню установлен: ПКМ по таймлайну покажет внешние пункты"
        )

    # ------------------------------------------------------------------
    # Авто-прогон по таймеру
    # ------------------------------------------------------------------
    def _run_next_step(self) -> None:
        if self.demo_paused or not self._demo_active:
            return
        if self.step_index >= len(self.steps):
            self._demo_active = False
            return
        caption, fn, delay = self.steps[self.step_index]
        self.set_caption(f"[авто] {caption}")
        try:
            fn()
        except Exception as e:
            print(f"[DEMO] Ошибка на шаге {self.step_index + 1}: {e}")
        self.step_index += 1
        self.demo_timer.start(delay)


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------
def main() -> None:
    manual = "--manual" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    video_path = args[0] if args else None

    app = QApplication(sys.argv)
    win = DemoWindow()
    win.show()

    if not MPV_AVAILABLE:
        win.set_caption("ВНИМАНИЕ: python-mpv/libmpv не загружены — видео не будет воспроизводиться")
    elif not AV_AVAILABLE:
        win.set_caption("ВНИМАНИЕ: PyAV не установлен — волна не будет построена")

    if video_path and Path(video_path).exists():
        win.load_video(video_path)
        if manual:
            win.enter_manual_mode()
    elif manual:
        QTimer.singleShot(300, win.enter_manual_mode)
    else:
        # при обычном запуске просто открываем демо-окно в ручном режиме;
        # авто-демо доступно из меню «Демо»
        QTimer.singleShot(300, win.enter_manual_mode)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()