"""Настройки приложения разметки аудио/видео.

Файл хранит только пользовательские настройки. Данные разметки конкретного
медиафайла сохраняются отдельно рядом с исходником либо в папке projects/.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = BASE_DIR / "settings.json"
PROJECTS_DIR = BASE_DIR / "projects"
CACHE_DIR = BASE_DIR / "cache"

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

@dataclass
class AppSettings:
    # Window / session
    window_width: int = 1440
    window_height: int = 960
    video_height: int = 390
    reopen_last_file: bool = True
    last_file: str = ""
    recent_files: list[str] = field(default_factory=list)
    recent_files_limit: int = 12
    last_position_ms: float = 0.0
    last_zoom_start_ms: float = 0.0
    last_zoom_end_ms: float = 10000.0
    playback_speed: float = 1.0
    autosave_interval_ms: int = 30000

    # Marking
    class_count: int = 10
    mark_min_gap_ms: float = 5.0
    mark_deduplicate_ms: float = 20.0
    mark_hit_pixels: int = 7
    pause_safety_margin_ms: float = 30.0

    # Pause detector
    pause_level_pct: float = 3.0
    pause_keep_ms: float = 300.0
    pause_frame_ms: float = 10.0
    pause_merge_gap_ms: float = 20.0
    pause_auto_mode: bool = False   # режим каждой паузы выбирается по кадрам
    pause_mode: str = "cut"  # cut | accelerate | motion | rife

    # Clustering / embeddings
    embedding_model: str = "microsoft/wavlm-base-plus"
    embedding_layer: int = 6
    embedding_window_ms: int = 500
    embedding_step_ms: int = 250
    compute_embeddings_on_open: bool = False
    clusters_k: int = 4  # 0 = auto
    cluster_rms_filter: float = 0.05
    cluster_piece_ms: float = 250.0
    cluster_similarity_distance: float = 0.5

    # Text-to-speech
    voice_name: str = ""
    voice_language: str = "ru"

    # Audio level / recording
    level_default_pct: float = 60.0
    pause_level_floor_pct: float = 3.0
    recording_sample_rate: int = 48000
    recording_channels: int = 1
    recording_context_ms: float = 1500.0
    recording_trim_silence: bool = True
    recording_match_level: bool = True
    max_gain_db: float = 24.0
    output_audio_codec: str = "aac"
    output_video_codec: str = "libx264"

    def validate(self) -> "AppSettings":
        self.window_width = max(800, int(self.window_width))
        self.window_height = max(600, int(self.window_height))
        self.video_height = max(120, int(self.video_height))
        self.class_count = 10  # формат проекта фиксирует ровно десять слоёв
        self.mark_min_gap_ms = max(0.1, float(self.mark_min_gap_ms))
        self.mark_deduplicate_ms = max(self.mark_min_gap_ms, float(self.mark_deduplicate_ms))
        self.pause_safety_margin_ms = max(0.0, float(self.pause_safety_margin_ms))
        self.pause_level_pct = min(10.0, max(0.1, float(self.pause_level_pct)))
        self.pause_keep_ms = max(30.0, float(self.pause_keep_ms))
        self.pause_frame_ms = min(100.0, max(2.0, float(self.pause_frame_ms)))
        self.pause_merge_gap_ms = max(0.0, float(self.pause_merge_gap_ms))
        if self.pause_mode in ("smooth", "fade"):
            self.pause_mode = "motion"
        if self.pause_mode not in {"cut", "accelerate", "motion", "rife"}:
            self.pause_mode = "cut"
        self.playback_speed = min(3.0, max(0.1, float(self.playback_speed)))
        self.autosave_interval_ms = max(5000, int(self.autosave_interval_ms))
        self.recent_files_limit = min(30, max(5, int(self.recent_files_limit)))
        # Нормализуем список последних файлов и устраняем дубликаты без
        # потери порядка. Несуществующие пути оставляем: GUI покажет их
        # отключёнными, чтобы пользователь видел, какой файл переместили.
        recent = self.recent_files if isinstance(self.recent_files, list) else []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in recent:
            try:
                value = str(Path(item).expanduser().resolve())
            except Exception:
                continue
            key = value.casefold()
            if value and key not in seen:
                seen.add(key)
                cleaned.append(value)
        self.recent_files = cleaned[:self.recent_files_limit]
        self.embedding_window_ms = max(100, int(self.embedding_window_ms))
        self.embedding_step_ms = max(50, min(self.embedding_window_ms, int(self.embedding_step_ms)))
        self.embedding_layer = max(0, int(self.embedding_layer))
        self.clusters_k = 0 if int(self.clusters_k) == 0 else min(50, max(2, int(self.clusters_k)))
        self.cluster_rms_filter = max(0.0, min(1.0, float(self.cluster_rms_filter)))
        self.level_default_pct = max(1.0, min(100.0, float(self.level_default_pct)))
        self.pause_level_floor_pct = max(0.1, min(50.0, float(self.pause_level_floor_pct)))
        self.recording_sample_rate = max(8000, int(self.recording_sample_rate))
        self.recording_channels = 1 if int(self.recording_channels) == 1 else 2
        self.max_gain_db = max(0.0, min(36.0, float(self.max_gain_db)))
        return self


class SettingsStore:
    """Загрузка/сохранение JSON с сохранением значений по умолчанию."""
    def __init__(self, path: str | Path = SETTINGS_FILE):
        self.path = Path(path)
        self.value = AppSettings()

    def load(self) -> AppSettings:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                allowed = {f.name for f in fields(AppSettings)}
                clean = {k: v for k, v in raw.items() if k in allowed} if isinstance(raw, dict) else {}
                # Migration from settings files created before the recent-files
                # list existed. A deliberate empty list in newer settings stays
                # empty even though last_file is retained for startup restore.
                if isinstance(raw, dict) and "recent_files" not in raw and clean.get("last_file"):
                    clean["recent_files"] = [clean["last_file"]]
                self.value = AppSettings(**clean)
            except Exception:
                # Повреждённые настройки не мешают запуску: остаются defaults.
                self.value = AppSettings()
        return self.value.validate()

    def save(self, value: AppSettings | None = None) -> None:
        if value is not None:
            self.value = value
        self.value.validate()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self.value), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


def project_state_path(media_path: str | Path) -> Path:
    """Безопасное имя sidecar-файла разметки для исходной записи."""
    p = Path(media_path)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    canonical = str(p.expanduser().resolve()).casefold().encode("utf-8", errors="replace")
    token = hashlib.sha256(canonical).hexdigest()[:10]
    return PROJECTS_DIR / f"{p.stem}_{token}.annotation.json"
