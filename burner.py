"""Впечатывание субтитров в копии видео. Исходные файлы не меняются.

Имя копии — хэш входных данных, поэтому пересчитывается только изменившееся.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from Render import _ffmpeg_executable
from subtitles import layout, paint_cue

IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
NOWINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Burner:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._sizes: dict[str, tuple[int, int] | None] = {}

    def size(self, path: str):
        """(ширина, высота) кадра или None, если картинки нет."""
        if path not in self._sizes:
            text = subprocess.run([_ffmpeg_executable(), "-hide_banner", "-i", path], capture_output=True,
                                  creationflags=NOWINDOW).stderr.decode("utf-8", "replace")
            m = re.search(r"Video:.*?[ ,](\d{2,5})x(\d{2,5})", text)
            self._sizes[path] = (int(m[1]) // 2 * 2, int(m[2]) // 2 * 2) if m else None
        return self._sizes[path]

    def job(self, media: str, start: float, end: float, cues: list, style: dict):
        """cues — в миллисекундах от начала копии. Возвращает (путь, задание)."""
        size = self.size(media)
        if not size or not cues or end - start <= 0:
            return None
        width, height = size
        stat = Path(media).stat()
        key = hashlib.sha1(f"{Path(media).resolve()}|{stat.st_mtime_ns}|{stat.st_size}|"
                           f"{start:.4f}|{end:.4f}|qt|{cues}|{sorted(style.items())}".encode()).hexdigest()[:20]
        return str(self.folder / f"sub_{key}.mp4"), (media, start, end, cues, dict(style), width, height)

    def _overlay_track(self, folder: Path, cues, style, width, height, length) -> Path:
        """Прозрачные PNG с надписями и список их длительностей для ffmpeg."""
        folder.mkdir(exist_ok=True)
        edges = {0.0, length}
        for c in cues:
            edges |= {min(max(c[k] / 1000.0, 0.0), length) for k in ("start_ms", "end_ms")}
        edges = sorted(edges)
        names: dict[str, str] = {}
        lines, name = ["ffconcat version 1.0"], ""
        for a, b in zip(edges, edges[1:]):
            mid = (a + b) * 500.0
            text = next((c["text"] for c in cues if c["start_ms"] <= mid < c["end_ms"]), "")
            if text not in names:
                image = QImage(width, height, QImage.Format.Format_ARGB32)
                image.fill(Qt.GlobalColor.transparent)
                if text:
                    font, rect = layout(text, style, width, height)
                    painter = QPainter(image)
                    paint_cue(painter, rect, text, font, style)
                    painter.end()
                names[text] = f"{len(names)}.png"
                image.save(str(folder / names[text]))
            name = names[text]
            lines += [f"file {name}", f"duration {b - a:.6f}"]
        lines.append(f"file {name}")        # иначе последняя длительность теряется
        track = folder / "list.txt"
        track.write_text("\n".join(lines), encoding="ascii")
        return track

    def build(self, output: str, job, cancelled) -> None:
        media, start, end, cues, style, width, height = job
        part = Path(output).with_suffix(".part.mp4")
        work = Path(output).with_suffix(".d")
        track = self._overlay_track(work, cues, style, width, height, end - start)
        image = Path(media).suffix.lower() in IMAGES
        source = ["-loop", "1"] if image else ["-ss", f"{start:.6f}"]
        cmd = [_ffmpeg_executable(), "-y", "-loglevel", "error", *source, "-i", str(Path(media).resolve()),
               "-f", "concat", "-safe", "0", "-i", str(track),
               "-filter_complex", f"[0:v]scale={width}:{height},setpts=PTS-STARTPTS[v];"
                                  "[v][1:v]overlay=eof_action=repeat:format=auto",
               "-t", f"{end - start:.6f}", "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(part)]
        log = Path(output).with_suffix(".log")
        with log.open("wb") as err:
            proc = subprocess.Popen(cmd, stderr=err, creationflags=NOWINDOW)
            while proc.poll() is None:
                QApplication.processEvents()
                if cancelled():
                    proc.kill(); proc.wait()
                    break
                try:
                    proc.wait(0.05)
                except subprocess.TimeoutExpired:
                    pass
        shutil.rmtree(work, ignore_errors=True)
        if proc.returncode or cancelled():
            part.unlink(missing_ok=True)
            raise RuntimeError(log.read_text("utf-8", "replace")[-600:] or "Отменено")
        part.replace(output)
