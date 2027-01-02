"""Все модели хранятся в папке проекта: models/<автор>--<имя>/.

Если модели там нет: переносим из общего кэша Hugging Face (старая копия
удаляется только после проверки новой), а если нет и там — скачиваем.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"


def is_complete(folder: Path) -> bool:
    """Есть ли в папке всё нужное для загрузки модели."""
    def has(name: str) -> bool:
        path = folder / name
        return path.is_file() and path.stat().st_size > 0

    if not has("config.json"):
        return False
    if has("model.bin"):                       # Whisper (CTranslate2)
        return has("tokenizer.json") and any(folder.glob("vocabulary.*"))
    if has("model.safetensors") or has("pytorch_model.bin"):
        return has("preprocessor_config.json")
    for index in folder.glob("*.index.json"):  # веса, разбитые на части
        import json
        shards = set(json.loads(index.read_text("utf-8")).get("weight_map", {}).values())
        return bool(shards) and all(map(has, shards)) and has("preprocessor_config.json")
    return False


def old_caches() -> list[Path]:
    """Папки, где библиотеки искали и сохраняли модели раньше."""
    env = os.environ.get
    home = Path(env("HF_HOME") or Path(env("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface")
    found = [env("HF_HUB_CACHE"), env("HUGGINGFACE_HUB_CACHE"), env("TRANSFORMERS_CACHE"),
             home / "hub", Path.home() / ".cache" / "huggingface" / "hub"]
    return list(dict.fromkeys(Path(p).expanduser() for p in found if p))


def _move_from_cache(repo: str, target: Path) -> bool:
    name = "models--" + repo.replace("/", "--")
    for cache in old_caches():
        source = cache / name
        snapshots = source / "snapshots"
        if not snapshots.is_dir():
            continue
        main = source / "refs" / "main"
        head = main.read_text().strip() if main.is_file() else ""
        temp = target.with_name(target.name + ".tmp")
        shutil.rmtree(temp, ignore_errors=True)
        # Сначала основная ревизия; остальные только дополняют недостающее.
        for snapshot in sorted(snapshots.iterdir(), key=lambda p: p.name != head):
            for file in snapshot.rglob("*"):
                copy = temp / file.relative_to(snapshot)
                if file.is_file() and not copy.exists():
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, copy)      # ссылки кэша разворачиваются
        if not temp.is_dir() or not is_complete(temp):
            shutil.rmtree(temp, ignore_errors=True)  # неполную копию не трогаем на старом месте
            continue
        shutil.rmtree(target, ignore_errors=True)
        temp.rename(target)
        shutil.rmtree(source, ignore_errors=True)
        return True
    return False


def ensure_model(repo: str) -> str:
    """Путь к модели внутри проекта. Готовую локальную папку возвращает как есть."""
    if Path(repo).is_dir():
        return repo
    target = MODELS_DIR / repo.replace("/", "--")
    if is_complete(target):
        return str(target)
    MODELS_DIR.mkdir(exist_ok=True)
    try:
        if _move_from_cache(repo, target):
            return str(target)
        from huggingface_hub import snapshot_download
        snapshot_download(repo, local_dir=str(target),
                          allow_patterns=["*.json", "*.txt", "*.bin", "*.safetensors"])
    except Exception as exc:
        raise RuntimeError(f"Не удалось получить модель {repo} (нужен интернет и место на диске): {exc}") from exc
    if not is_complete(target):
        raise RuntimeError(f"Модель {repo} скачана не полностью: {target}")
    return str(target)
