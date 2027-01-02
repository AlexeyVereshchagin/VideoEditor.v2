"""Процесс озвучивания для редактора. Держит модель в памяти между запросами.

Протокол — по одной строке JSON:
  stdin:  {"cmd": "speak", "id": 1, "text": ..., "voice": ..., "language": "ru", "out": ...}
          {"cmd": "stop", "id": 1} | {"cmd": "quit"}
  stdout: {"event": "progress", "id": 1, "text": ...}
          {"event": "done", "id": 1, "path": ...} | {"event": "stopped", "id": 1}
          {"event": "error", "id": 1, "text": ...}
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_tts  # noqa: E402


def serve(engine, source, sink) -> None:
    requests: queue.Queue = queue.Queue()
    stops: dict[int, threading.Event] = {}
    lock = threading.Lock()

    def send(**message) -> None:
        with lock:
            sink.write(json.dumps(message) + "\n")
            sink.flush()

    def read() -> None:
        """Читает команды и во время озвучивания, чтобы «Стоп» срабатывал сразу."""
        for line in source:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("cmd") == "speak":
                stops[message["id"]] = threading.Event()
                requests.put(message)
            elif message.get("cmd") == "stop" and message.get("id") in stops:
                stops[message["id"]].set()
            elif message.get("cmd") == "quit":
                break
        for event in list(stops.values()):
            event.set()
        requests.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (request := requests.get()) is not None:
        number = request["id"]
        stop = stops[number]
        try:
            result = None
            if not stop.is_set():
                result = engine.synthesize(
                    request["text"], Path(request["out"]), request.get("language", "ru"),
                    progress=lambda text: send(event="progress", id=number, text=text),
                    stop=stop, voice=request["voice"])
            if result is None or stop.is_set():
                Path(request["out"]).unlink(missing_ok=True)
                send(event="stopped", id=number)
            else:
                send(event="done", id=number, path=str(result))
        except Exception as error:
            traceback.print_exc()
            send(event="error", id=number, text=str(error) or type(error).__name__)
        finally:
            stops.pop(number, None)


def isolate_stdio():
    """Уводит протокол на копии дескрипторов и освобождает стандартные.

    В Windows поток, ждущий команду на stdin, может намертво подвесить загрузку
    numpy/torch в соседнем потоке. Заодно вывод библиотек (в том числе из их
    машинного кода) уходит в stderr и не портит протокол.
    """
    source = open(os.dup(0), "r", encoding="utf-8")
    sink = open(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return source, sink


def main() -> None:
    source, sink = isolate_stdio()
    serve(voice_tts.Engine(), source, sink)


if __name__ == "__main__":
    main()
