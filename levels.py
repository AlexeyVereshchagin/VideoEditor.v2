"""Иерархия классов: уровень n работает с результатом уровня n-1.

Метки уровня заданы во времени его входа. Чтобы они переезжали вместе с
содержимым, когда нижние уровни меняются, для каждого входа строится «привязка»:
список участков {"source", "a", "b", "ms"} — какой отрезок какого исходника
(секунды a..b) лежит в очередных ms миллисекундах входа.

Неизменённые куски результата уровня остаются ссылками на исходник, изменённые
(ускорение, замена, громкость и т. п.) один раз рендерятся в кэш тем же кодом,
что и экспорт. Имя файла — хэш описания, поэтому пересчитывается только то,
что действительно изменилось.

Модуль не зависит от Qt.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from video_engine import Fragment

EPS_MS = 0.5        # точность совпадения точек
EPS_S = 0.0005


# --- привязка ---------------------------------------------------------------
def from_pieces(pieces) -> list[dict]:
    return merge([{"source": f.source, "a": f.start, "b": f.end, "ms": f.duration * 1000.0}
                  for f in pieces])


def total(anchor) -> float:
    return sum(e["ms"] for e in anchor)


def merge(anchor) -> list[dict]:
    """Склеивает соседние участки одного источника с одинаковым темпом."""
    out: list[dict] = []
    for e in anchor:
        if e["ms"] <= 1e-6:
            continue
        last = out[-1] if out else None
        if (last and last["source"] == e["source"] and abs(last["b"] - e["a"]) < EPS_S
                and abs((last["b"] - last["a"]) / last["ms"] - (e["b"] - e["a"]) / e["ms"]) < 1e-9):
            last["b"], last["ms"] = e["b"], last["ms"] + e["ms"]
        else:
            out.append(dict(e))
    return out


def same(first, second) -> bool:
    return len(first) == len(second) and all(
        x["source"] == y["source"] and abs(x["a"] - y["a"]) < EPS_S
        and abs(x["b"] - y["b"]) < EPS_S and abs(x["ms"] - y["ms"]) < EPS_MS
        for x, y in zip(first, second))


def cut_out(anchor, x: float, y: float) -> list[dict]:
    """Участки, лежащие в [x, y] мс."""
    out, start = [], 0.0
    for e in anchor:
        lo, hi = max(x, start), min(y, start + e["ms"])
        if hi - lo > 1e-6:
            rate = (e["b"] - e["a"]) / e["ms"]
            out.append({"source": e["source"], "a": e["a"] + (lo - start) * rate,
                        "b": e["a"] + (hi - start) * rate, "ms": hi - lo})
        start += e["ms"]
    return out


def through(anchor, composed) -> list[dict]:
    """Привязка результата уровня: composed — его фрагменты в порядке входа."""
    out, at = [], 0.0
    for f, length_ms in composed:
        part = cut_out(anchor, at, at + length_ms)
        at += length_ms
        if f.muted or not part:
            continue
        scale = f.playback_duration * 1000.0 / max(total(part), 1e-9)
        out += [dict(e, ms=e["ms"] * scale) for e in part]
    return merge(out)


def content_at(anchor, t: float, left: bool = False):
    """(номер участка, источник, секунды) под точкой t. На стыке — правый участок."""
    start = 0.0
    for i, e in enumerate(anchor):
        end = start + e["ms"]
        inside = t <= end + EPS_MS if left else t < end - EPS_MS
        if inside or i == len(anchor) - 1:
            q = min(max((t - start) / e["ms"], 0.0), 1.0)
            return i, e["source"], e["a"] + (e["b"] - e["a"]) * q
        start = end
    return None


def place(anchor, source: str, second: float, expected: float = 0.0, left: bool = False):
    """Время во входе, где лежит этот момент источника, или None, если его вырезали."""
    best, start = None, 0.0
    for e in anchor:
        if e["source"] == source and e["a"] - EPS_S <= second <= e["b"] + EPS_S:
            q = min(max((second - e["a"]) / max(e["b"] - e["a"], 1e-9), 0.0), 1.0)
            value = start + q * e["ms"]
            # начало участка важнее конца предыдущего (для конца файла — наоборот)
            edge = second <= e["a"] + EPS_S if left else second >= e["b"] - EPS_S
            rank = (edge, abs(value - expected))
            if best is None or rank < best[0]:
                best = (rank, value)
        start += e["ms"]
    return None if best is None else best[1]


def move_point(old, new, t: float, expected: float | None = None) -> float:
    """Перенести точку из старого входа в новый вместе с содержимым."""
    if not old or not new:
        return min(t, total(new))
    at_end = t >= total(old) - EPS_MS
    index, source, second = content_at(old, t, left=at_end)
    found = place(new, source, second, t if expected is None else expected, left=at_end)
    if found is not None:
        return found
    # Содержимое вырезано: точка встаёт на начало первого уцелевшего после него.
    for number in range(index, len(old)):
        e = old[number]
        low = second if number == index else e["a"]
        start, options = 0.0, []
        for n in new:
            if n["source"] == e["source"] and n["b"] > low + EPS_S and n["a"] < e["b"] - EPS_S:
                q = max(low - n["a"], 0.0) / max(n["b"] - n["a"], 1e-9)
                options.append((max(n["a"], low), start + q * n["ms"]))
            start += n["ms"]
        if options:
            return min(options)[1]
    return total(new)


def _key(a: float, b: float) -> str:
    return f"{float(a):.3f}:{float(b):.3f}"


def remap_layer(layer: dict, old, new, default_meta: dict) -> int:
    """Перенести метки и фрагменты слоя. Возвращает число исчезнувших фрагментов."""
    marks = sorted(float(m) for m in layer["marks_ms"])
    moved: list[float] = []
    shift = 0.0
    for mark in marks:
        value = move_point(old, new, mark, mark + shift)
        shift = value - mark
        if moved and value < moved[-1] + 1.0:     # схлопнулись
            value = moved[-1]
        moved.append(value)
    fragments, lost = {}, 0
    for (a, b), (na, nb) in zip(zip(marks, marks[1:]), zip(moved, moved[1:])):
        meta = layer["fragments"].get(_key(a, b))
        if meta is None:
            continue
        if nb <= na:
            lost += meta != default_meta
            continue
        meta = dict(meta)
        if meta.get("target_duration_ms"):
            meta["target_duration_ms"] = min(float(meta["target_duration_ms"]), nb - na)
        if meta.get("level_offset_ms"):
            meta["level_offset_ms"] = min(float(meta["level_offset_ms"]), nb - na)
        fragments[_key(na, nb)] = meta
    layer["marks_ms"] = sorted(set(moved))
    layer["fragments"] = fragments
    return lost


# --- результат уровня -------------------------------------------------------
def modified(f: Fragment) -> bool:
    return bool(abs(f.speed - 1.0) > 1e-9 or f.play_duration_override is not None
                or f.playback_source or f.audio_source or f.audio_muted
                or abs(f.audio_gain_db) > 0.001)


def segment_row(f: Fragment, kind_of) -> dict:
    """Описание куска для Render (то же, что при экспорте)."""
    row = {"source": f.source, "start": f.start, "end": f.end, "cut": bool(f.muted),
           "speed": f.speed, "target_duration": f.playback_duration,
           "audio_muted": bool(f.audio_muted), "audio_gain_db": float(f.audio_gain_db)}
    if f.playback_source and f.playback_source != f.source:
        row["replacement_path"] = f.playback_source
        row["replacement_kind"] = f.replacement_kind or kind_of(f.playback_source)
        row["replacement_start"] = f.playback_start or 0.0
        row["replacement_end"] = f.playback_end
    if f.audio_source:
        row["audio_replacement_path"] = f.audio_source
        row["audio_replacement_start"] = f.audio_start or 0.0
        row["audio_replacement_end"] = f.audio_end
    return row


def node_path(folder: Path, row: dict, fmt: dict) -> str:
    """Имя файла куска: зависит от описания и от содержимого входящих файлов."""
    stamps = []
    for name in ("source", "replacement_path", "audio_replacement_path"):
        path = Path(row[name]) if row.get(name) else None
        if path and path.parent != folder and path.is_file():   # свои имена уже хэши
            stat = path.stat()
            stamps.append([stat.st_size, stat.st_mtime_ns])
    text = json.dumps([row, fmt, stamps], sort_keys=True, default=str)
    name = hashlib.sha1(text.encode("utf-8")).hexdigest()[:24]
    return str(folder / f"lv_{name}{'.mkv' if fmt['has_video'] else '.wav'}")


def flatten(composed, folder: Path, fmt: dict, kind_of, jobs: dict,
            burned: set | None = None) -> list[Fragment]:
    """Результат уровня как вход следующего: простые куски без эффектов.

    В jobs складываются изменённые куски, файлов которых ещё нет, в burned —
    имена кусков с уже впечатанными надписями (копии Burner называются sub_*).
    """
    out: list[Fragment] = []
    for f, _length in composed:
        if f.muted:
            continue
        if modified(f):
            row = segment_row(f, kind_of)
            path = node_path(folder, row, fmt)
            if not Path(path).is_file():
                jobs[path] = row
            if burned is not None and (f.source in burned or (
                    f.playback_source and Path(f.playback_source).name.startswith("sub_"))):
                burned.add(path)
            out.append(Fragment(path, 0.0, f.playback_duration, label=f.label))
        elif out and out[-1].source == f.source and abs(out[-1].end - f.start) < EPS_S:
            out[-1].end = f.end
        else:
            out.append(Fragment(f.source, f.start, f.end, label=f.label))
    return out


def signature(pieces, a: float, b: float) -> str:
    """Отпечаток содержимого входа на участке [a, b] мс."""
    parts = [[e["source"], round(e["a"], 3), round(e["b"], 3)]
             for e in cut_out(from_pieces(pieces), a, b)]
    return hashlib.sha1(json.dumps(parts).encode("utf-8")).hexdigest()[:16]
