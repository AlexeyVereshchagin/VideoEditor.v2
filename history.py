"""Неограниченная история Undo/Redo на снимках состояния. Без зависимости от Qt.

History не знает, что именно редактируется. Ей передают три функции:

* capture() -> object   снимок состояния (должен поддерживать pickle);
* restore(state)        вернуть состояние из снимка;
* key(state) -> str     то, по чему определяется, изменилось ли что-нибудь.

Операция, не изменившая состояние (отмена диалога, ошибка до правки),
в историю не попадает и ветку «Вернуть» не стирает. Вложенные операции
объединяются в один шаг.
"""
from __future__ import annotations

import functools
import inspect
import pickle
import zlib
from contextlib import contextmanager
from typing import Any, Callable


def _pack(state: Any) -> bytes:
    # Сжатые байты: независимая копия, компактная при большой глубине.
    return zlib.compress(pickle.dumps(state, pickle.HIGHEST_PROTOCOL), 1)


def _unpack(blob: bytes) -> Any:
    return pickle.loads(zlib.decompress(blob))


class History:
    def __init__(self, capture: Callable[[], Any], restore: Callable[[Any], None],
                 key: Callable[[Any], str], changed: Callable[[], None] | None = None,
                 validate: Callable[[Any], str | None] | None = None,
                 rejected: Callable[[str], None] | None = None):
        self._capture, self._restore, self._key = capture, restore, key
        self._changed = changed or (lambda: None)
        self._validate, self._rejected = validate, rejected
        self._undo: list[tuple[str, bytes]] = []
        self._redo: list[tuple[str, bytes]] = []
        self._depth = 0
        self._pending: tuple[str, str, bytes] | None = None

    # --- запись ---------------------------------------------------------
    def begin(self, label: str) -> None:
        if self._depth == 0:
            state = self._capture()
            self._pending = (label, self._key(state), _pack(state))
        self._depth += 1

    def commit(self) -> None:
        if self._depth == 0:
            return
        self._depth -= 1
        if self._depth or self._pending is None:
            return
        label, old_key, blob = self._pending
        self._pending = None
        if self._key(self._capture()) != old_key:
            error = self._validate(_unpack(blob)) if self._validate else None
            if error:                       # откат запрещённой операции
                self._restore(_unpack(blob))
                self._rejected(error)
                return
            self._undo.append((label, blob))
            self._redo.clear()
            self._changed()

    @contextmanager
    def record(self, label: str):
        self.begin(label)
        try:
            yield
        finally:
            # И при исключении: частичную правку тоже можно отменить.
            self.commit()

    # --- отмена / возврат -----------------------------------------------
    def _step(self, source: list, target: list) -> str | None:
        if self._depth or not source:
            return None
        label, blob = source[-1]
        current = _pack(self._capture())
        self._restore(_unpack(blob))
        source.pop()
        target.append((label, current))
        self._changed()
        return label

    def undo(self) -> str | None:
        return self._step(self._undo, self._redo)

    def redo(self) -> str | None:
        return self._step(self._redo, self._undo)

    def clear(self) -> None:
        self._undo.clear(); self._redo.clear()
        self._depth, self._pending = 0, None
        self._changed()

    @property
    def undo_label(self) -> str | None:
        return self._undo[-1][0] if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1][0] if self._redo else None


def undoable(label: str):
    """Декоратор метода объекта, у которого есть атрибут history."""
    def decorate(func):
        limit = len(inspect.signature(func).parameters)

        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            # Qt-сигналы (triggered, clicked) могут передать лишний checked.
            with self.history.record(label):
                return func(self, *args[:limit - 1], **kwargs)
        return wrapper
    return decorate
