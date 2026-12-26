# Программный интерфейс (API)

## Модель
### `Fragment(source, start, end, speed=1.0, muted=False, label="")`
Фрагмент. `start`/`end` — секунды в исходном файле.

### `Timeline`
- `add_fragment(frag)` — добавить фрагмент.
- `total_duration() -> float` — длина без muted.
- `timeline_to_absolute(t) -> (index, local_time)` — из времени таймлайна
  в индекс фрагмента и локальное время.
- `absolute_to_timeline(source, abs_time) -> float | None` — обратное
  преобразование.
- `split_at(t)` — разбить фрагмент в позиции `t`.
- `insert_fragment(frag, t)` — вставить с разбиением.
- `add_marker(time, label="")` — добавить метку.
- `next_marker(t, step=1) -> Marker | None` — следующая/предыдущая метка.

## Движок
### `VideoEngine(video_widget, timeline)`
- `load_file(path)` — загрузить файл.
- `play_fragment(index, start=None, end=None)` — воспроизвести фрагмент.
- `toggle_pause()` — пауза/продолжить.
- `stop()` — остановить.
- `seek_timeline(t)` — seek по времени таймлайна.
- `seek_absolute(source_time)` — seek в абсолютное время исходника.
- `set_speed(speed)` — скорость.
- `get_position() -> float` — текущее время таймлайна.

Сигналы: `positionChanged(float)`, `durationChanged(float)`.

## Виджет таймлайна
### `TimelineWidget`
- `set_waveform(wf)` — установить волну.
- `set_cursor(t)` — переместить курсор.
- Сигналы: `seekRequested(float)`, `contextMenuRequested(QPointF)`.

## Утилиты
### `WaveformData.from_file(path, max_points=20000)`
Возвращает `WaveformData(samples: np.ndarray, duration: float)`.