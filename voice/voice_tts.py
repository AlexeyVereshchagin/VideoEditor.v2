"""Ядро озвучивания из VoiceClone (Chatterbox Multilingual V3, лицензия MIT, работает на CPU).

Верхний уровень модуля использует только стандартную библиотеку, поэтому окна
редактора импортируют его напрямую (команды, голоса, образцы). Модель загружает
отдельный процесс voice/worker.py из окружения voice/.venv.

Командная строка (из окружения voice/.venv):
    python voice/voice_tts.py --voice "Мой голос" --file book.txt --out book.wav
    python voice/voice_tts.py --download-models
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "chatterbox"
VOICES_DIR = BASE / "voices"
OUTPUT_DIR = BASE / "outputs"
T3_FILE = "t3_mtl23ls_v3.safetensors"
MODEL_FILES = ["ve.pt", T3_FILE, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json",
               "conds.pt", "Cangjie5_TC.json"]
SAMPLE_RATE = 24000
MAX_CHARS = 180  # длинные куски модель озвучивает менее стабильно
AUDIO_EXT = (".wav", ".flac", ".ogg", ".mp3")
DEFAULT_VOICE = "Мой голос"


@dataclass(frozen=True)
class Style:
    title: str
    speed: float
    volume: float
    exaggeration: float  # выразительность: 0.5 обычная, выше эмоциональнее
    cfg_weight: float  # ниже - медленнее и свободнее речь


# Тембр и манеру задаёт ваш образец voices/<ключ>/, числа ниже подчёркивают эмоцию.
STYLES = {
    "neutral": Style("нейтрально", 1.00, 1.00, 0.50, 0.50),
    "happy": Style("радость", 1.04, 1.05, 0.70, 0.40),
    "sad": Style("грусть", 0.92, 0.85, 0.35, 0.40),
    "angry": Style("злость", 1.05, 1.20, 0.85, 0.35),
    "surprised": Style("удивление", 1.02, 1.08, 0.80, 0.40),
    "calm": Style("спокойно", 0.94, 0.90, 0.30, 0.50),
    "whisper": Style("шепот", 0.94, 0.45, 0.30, 0.50),
}

ALIASES = {s.title: key for key, s in STYLES.items()}
ALIASES.update({key: key for key in STYLES})
ALIASES.update({
    "шёпот": "whisper", "радостно": "happy", "весело": "happy", "грустно": "sad",
    "зло": "angry", "сердито": "angry", "удивленно": "surprised",
    "удивлённо": "surprised", "спокойствие": "calm",
})

SAMPLE_PHRASES = {
    "neutral": "Сегодня обычный день. Я читаю этот текст ровным голосом, не спеша "
               "и отчётливо, чтобы программа запомнила, как я говорю.",
    "happy": "Ура, получилось! Это просто замечательная новость! Я так рад, "
             "что всё сложилось именно так, лучше и придумать нельзя!",
    "sad": "Жаль, что всё так вышло. Я долго ждал и надеялся, а теперь "
           "остаётся только вспоминать, как хорошо было раньше.",
    "angry": "Сколько можно! Я уже три раза объяснял, и опять всё то же самое! "
             "Немедленно прекратите это безобразие!",
    "surprised": "Что?! Не может быть! Ты серьёзно? Вот это да, никогда бы "
                 "не подумал, что такое вообще возможно!",
    "calm": "Всё хорошо. Торопиться некуда. Сделаем глубокий вдох, медленный выдох "
            "и спокойно продолжим с того места, где остановились.",
    "whisper": "Тише, пожалуйста. Все уже спят, поэтому я расскажу тебе это "
               "по секрету, совсем тихо, чтобы никто не услышал.",
}


@dataclass
class Segment:
    text: str = ""
    emotion: str = "neutral"
    speed: float = 1.0
    volume: float = 1.0
    pause: float = 0.0  # если больше 0, это пауза без текста


# ---------------------------------------------------------------- разбор текста
TAG_RE = re.compile(r"\[([^\[\]]*)\]")


def _number(value: str, low: float, high: float, tag: str) -> float:
    try:
        number = float(value.replace(",", "."))
    except ValueError:
        raise ValueError(f"В команде [{tag}] нужно число") from None
    return min(max(number, low), high)


def split_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Делит текст на куски по предложениям, затем по запятым и словам."""
    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?…])\s+|\n+", text):
        sentence = " ".join(sentence.split())
        while len(sentence) > limit:
            head = sentence[:limit + 1]
            cut = max(head.rfind(mark) for mark in (", ", "; ", ": ", " — "))
            if cut < limit // 3:
                cut = head.rfind(" ") - 1
            if cut < 0:
                cut = limit - 1
            pieces.append(sentence[:cut + 1].strip())
            sentence = sentence[cut + 1:].strip()
        # куски без букв и цифр модель озвучивает мусорными звуками
        if re.search(r"\w", sentence):
            pieces.append(sentence)
    return pieces


def parse_script(text: str) -> list[Segment]:
    """Превращает текст с командами [..] в список фрагментов."""
    segments: list[Segment] = []
    emotion, speed, volume = "neutral", 1.0, 1.0

    for index, part in enumerate(TAG_RE.split(text)):
        if index % 2 == 0:  # обычный текст
            segments += [Segment(p, emotion, speed, volume) for p in split_text(part)]
            continue

        tag = " ".join(part.lower().split())
        name, _, value = tag.partition(" ")
        if name in ALIASES and not value:
            emotion = ALIASES[name]
        elif name in ("пауза", "pause"):
            segments.append(Segment(pause=_number(value or "0.5", 0.05, 30, tag)))
        elif name in ("скорость", "speed"):
            speed = _number(value, 0.5, 2.0, tag)
        elif name in ("громкость", "volume"):
            volume = _number(value, 0.1, 2.0, tag)
        elif name in ("сброс", "reset", "/") and not value:
            emotion, speed, volume = "neutral", 1.0, 1.0
        else:
            raise ValueError(f"Неизвестная команда: [{part}]")
    return segments


# ---------------------------------------------------------------- ударения
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"


def apply_stress(text: str, accentor) -> str:
    """Расставляет ударения в формате модели. «+» перед гласной задаёт своё."""
    marked = accentor(text)

    def convert(match: re.Match) -> str:
        word = match.group()
        single = sum(c in VOWELS for c in word) < 2  # в таких словах знак не нужен

        def mark(m: re.Match) -> str:
            vowel = m.group(1)
            return vowel if single or vowel in "ёЁ" else vowel + "\u0301"

        word = re.sub(rf"\+([{VOWELS}])", mark, word)
        return re.sub(r"(?<=[^\W\d])\+(?=[^\W\d])", "", word)  # «+» не на месте

    return re.sub(r"[\w+-]+", convert, marked)


# ---------------------------------------------------------------- голоса и образцы
# Раскладка: voices/<имя голоса>/<эмоция>/sample_*.wav
BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def check_voice_name(name: str) -> str:
    name = " ".join(name.split())
    if not name or name.startswith(".") or name.endswith(".") or len(name) > 60:
        raise ValueError("Имя голоса: от 1 до 60 символов, без точки в начале и в конце.")
    if BAD_NAME.search(name) or name.split(".")[0].lower() in RESERVED or name.lower() in STYLES:
        raise ValueError(f"Имя «{name}» не годится для папки. Выберите другое.")
    return name


def list_voices() -> list[str]:
    if not VOICES_DIR.is_dir():
        return []
    return sorted((p.name for p in VOICES_DIR.iterdir()
                   if p.is_dir() and p.name.lower() not in STYLES), key=str.lower)


def create_voice(name: str) -> str:
    name = check_voice_name(name)
    if name.lower() in (v.lower() for v in list_voices()):
        raise ValueError(f"Голос «{name}» уже есть.")
    (VOICES_DIR / name).mkdir(parents=True)
    return name


def delete_voice(name: str) -> None:
    shutil.rmtree(VOICES_DIR / check_voice_name(name))


def _unique(path: Path) -> Path:
    number, result = 1, path
    while result.exists():
        number += 1
        result = path.with_name(f"{path.stem}_{number}{path.suffix}")
    return result


def import_voice_folder(source: Path, name: str) -> int:
    """Копирует образцы из папки voices программы VoiceClone. Возвращает их число."""
    found = [(key, p) for key in STYLES if (source / key).is_dir()
             for p in (source / key).iterdir() if p.suffix.lower() in AUDIO_EXT]
    if not found:
        raise ValueError("В папке нет образцов: нужны подпапки neutral, happy и т. д.")
    name = create_voice(name)
    for key, path in found:
        folder = VOICES_DIR / name / key
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, folder / path.name)
    return len(found)


def adopt_legacy_samples() -> None:
    """Образцы, скопированные прямо как voices/<эмоция>/, становятся голосом по умолчанию."""
    for key in STYLES:
        folder = VOICES_DIR / key
        if not folder.is_dir():
            continue
        target = VOICES_DIR / DEFAULT_VOICE / key
        for path in [p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT]:
            target.mkdir(parents=True, exist_ok=True)
            path.replace(_unique(target / path.name))
        if not any(folder.iterdir()):
            folder.rmdir()


def voice_files(voice: str, emotion: str) -> list[Path]:
    folder = VOICES_DIR / voice / emotion
    if not voice or not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT]
    return sorted(files, key=lambda p: (p.stat().st_mtime, p.name))


def reference_for(voice: str, emotion: str) -> Path:
    """Самый новый образец эмоции, а если их нет, то нейтральный."""
    files = voice_files(voice, emotion) or voice_files(voice, "neutral")
    if not files:
        raise ValueError(f"У голоса «{voice}» нет образца. Запишите или добавьте образец «нейтрально».")
    return files[-1]


def new_sample_path(voice: str, emotion: str) -> Path:
    folder = VOICES_DIR / check_voice_name(voice) / emotion
    folder.mkdir(parents=True, exist_ok=True)
    return _unique(folder / f"sample_{time.strftime('%Y%m%d_%H%M%S')}.wav")


# ---------------------------------------------------------------- модель
def model_ready() -> bool:
    return all((MODEL_DIR / name).is_file() for name in MODEL_FILES)


def download_models() -> None:
    if model_ready():
        print("Модель уже скачана:", MODEL_DIR)
        return
    print("Скачиваю Chatterbox Multilingual V3 (лицензия MIT)...")
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download("ResembleAI/chatterbox", local_dir=str(MODEL_DIR),
                      allow_patterns=MODEL_FILES)
    if not model_ready():
        raise SystemExit("Модель скачана не полностью, запустите установку ещё раз.")
    print("Модель сохранена в", MODEL_DIR)


class Engine:
    def __init__(self) -> None:
        self.model = None
        self.accentor = None
        self._conditionals: dict[tuple, object] = {}

    def load(self) -> None:
        if self.model is not None:
            return
        if not model_ready():
            raise ValueError(f"Модель не найдена в {MODEL_DIR}. Запустите install_voice.bat.")
        # Китайский сегментатор не нужен, а при загрузке он лезет в интернет.
        sys.modules["spacy_pkuseg"] = None
        import os
        import torch
        from chatterbox import mtl_tts
        from chatterbox.models.tokenizers import tokenizer
        from silero_stress import load_accentor

        # ударения расставляем сами в apply_stress
        tokenizer.add_russian_stress = lambda text: text
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        self.accentor = load_accentor()
        self.model = mtl_tts.ChatterboxMultilingualTTS.from_local(
            MODEL_DIR, "cpu", t3_model=T3_FILE)

    def _use_voice(self, sample: Path) -> None:
        key = (str(sample), sample.stat().st_mtime_ns)
        if key not in self._conditionals:
            self.model.prepare_conditionals(str(sample))
            self._conditionals[key] = self.model.conds
        self.model.conds = self._conditionals[key]

    def synthesize(self, script: str, out_path: Path, language: str = "ru",
                   progress=print, stop: threading.Event | None = None,
                   voice: str = DEFAULT_VOICE) -> Path | None:
        """Озвучивает сценарий в WAV. Возвращает None, если остановлено."""
        import numpy as np
        import soundfile as sf

        segments = parse_script(script)  # ошибки в командах видны до долгой работы
        if not any(s.text for s in segments):
            raise ValueError("Нет текста для озвучивания.")
        for emotion in {s.emotion for s in segments if s.text}:
            reference_for(voice, emotion)

        progress("Загружаю модель (первый раз это долго)...")
        self.load()
        rate = self.model.sr

        audio: list = []
        total = sum(1 for s in segments if s.text)
        done = 0
        for segment in segments:
            if stop is not None and stop.is_set():
                return None
            if segment.pause:
                audio.append(np.zeros(int(segment.pause * rate), dtype=np.float32))
                continue

            done += 1
            style = STYLES[segment.emotion]
            own = "" if voice_files(voice, segment.emotion) else " (нет образца, взят нейтральный)"
            progress(f"Фрагмент {done}/{total}: {style.title}{own}")

            self._use_voice(reference_for(voice, segment.emotion))
            text = segment.text
            if language == "ru":
                text = apply_stress(text, self.accentor)
            result = self.model.generate(
                text, language_id=language,
                exaggeration=style.exaggeration, cfg_weight=style.cfg_weight,
            )
            wave = np.asarray(result, dtype=np.float32).reshape(-1)
            speed = min(max(style.speed * segment.speed, 0.5), 2.0)
            if abs(speed - 1.0) > 0.01:
                import librosa
                wave = librosa.effects.time_stretch(wave, rate=speed)
            audio.append(wave * style.volume * segment.volume)
            audio.append(np.zeros(int(0.2 * rate), dtype=np.float32))

        full = np.concatenate(audio)
        peak = float(np.abs(full).max())
        if peak > 0.99:
            full *= 0.99 / peak  # защита от перегрузки без потери соотношения громкости
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), full, rate, subtype="PCM_16")
        return out_path


def default_output() -> Path:
    return _unique(OUTPUT_DIR / f"tts_{time.strftime('%Y%m%d_%H%M%S')}.wav")


def import_sample(source: Path, voice: str, emotion: str) -> Path:
    import soundfile as sf
    data, rate = sf.read(str(source), dtype="float32", always_2d=True)
    if len(data) / rate < 3:
        raise ValueError("Слишком коротко: нужно хотя бы 3 секунды.")
    target = new_sample_path(voice, emotion)
    sf.write(str(target), data.mean(axis=1), rate, subtype="PCM_16")
    return target


# ---------------------------------------------------------------- командная строка
def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1251")


def main() -> None:
    parser = argparse.ArgumentParser(description="Озвучивание текста своим голосом")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--text", help="текст с командами")
    parser.add_argument("--file", type=Path, help="текстовый файл со сценарием")
    parser.add_argument("--out", type=Path, help="куда сохранить WAV")
    parser.add_argument("--lang", default="ru")
    args = parser.parse_args()

    adopt_legacy_samples()
    if args.download_models:
        download_models()
    elif args.text is not None or args.file is not None:
        script = args.text if args.text is not None else read_text(args.file)
        try:
            result = Engine().synthesize(script, args.out or default_output(), args.lang,
                                         voice=args.voice)
        except ValueError as error:
            raise SystemExit(f"Ошибка: {error}")
        print("Сохранено:", result)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
