# Программный интерфейс GUI.py

## Главная точка входа

После создания главного окна все внешние модули получают фасад:

```python
from GUI import MainWindow

window = MainWindow()
api = window.api
```

`window.api` — объект `EditorAPI`. Он намеренно скрывает `Timeline`, `Fragment`, mpv и детали внутренней модели. Внешнему модулю достаточно передать путь к файлу или массив PCM.

Все методы, которые меняют состояние GUI или таймлайна, вызывайте из главного Qt-потока. Результаты фонового анализа передавайте в GUI через Qt-сигнал или queued connection.

## Методы EditorAPI

### Управление проектом

```python
api.open_media(path: str, ask_prepare: bool = True) -> bool
api.close_media() -> None
api.save_annotations(path: str | None = None) -> str | None
api.export_result(path: str)
```

`open_media` открывает исходный файл и загружает sidecar-разметку, если она существует. При `ask_prepare=True` показывается `PrepareFileDialog` с параметрами модели Hugging Face, слоя, длины и шага окна, а также флажком «Считать эмбеддинги». При отмене диалога текущий проект остаётся открытым. При `ask_prepare=False` файл открывается без диалога (этот режим используется для автозагрузки и результатов объединения). Если эмбеддинги не рассчитаны и кэш отсутствует, кнопки кластеризации и групп отключены; их можно включить через «Эмбеддинг → Настройки…».

`close_media` сохраняет проект и закрывает его. `save_annotations` сохраняет JSON-разметку; при `path=None` используется путь проекта в `projects/`. `export_result` запускает фоновый экспорт, не перезаписывая источник; если есть субтитры, рядом пишется SRT. Для впечатывания используйте `window.export_result(path, "burn")`.

### Позиция и текущий фрагмент

```python
api.get_cursor_ms() -> float
api.set_cursor_ms(position_ms: float) -> None
api.get_fragment(position_ms: float | None = None) -> dict | None
api.create_fragment_from_selection(start_ms: float, end_ms: float) -> bool
```

Время в API задаётся в миллисекундах визуальной шкалы уровня текущего класса. Если `position_ms` не передан, `get_fragment` возвращает фрагмент под курсором. Словарь фрагмента содержит `class_index`, `class_name`, `index`, `start_ms`, `end_ms`, `duration_ms`, `meta`, `deleted_elsewhere`.

`create_fragment_from_selection` создаёт границы фрагмента в текущем классе. Близкие к существующим меткам границы привязываются к ним, а новые метки добавляются в разметку с сохранением метаданных исходных интервалов. Метод возвращает `False`, если диапазон слишком короткий или проект не открыт.

### Флажки и режим удаления

```python
api.set_fragment_flags(
    selected: bool | None = None,
    pause: bool | None = None,
    deleted: bool | None = None,
    delete_mode: str | None = None,
) -> None
```

Допустимые `delete_mode`: `"cut"`, `"accelerate"`, `"motion"`, `"rife"`.

- `cut`: фрагмент исключается из обычного воспроизведения и итогового файла.
- `accelerate`: сохраняется заданная короткая длительность, исходный звук заглушается, видео ускоряется.
- `motion`, `rife`: то же сокращение, а вместо картинки подставляется переход (см. ниже).

Снятие `deleted` убирает пометку и созданный для неё переход. Ручная замена остаётся; отменить её можно только через историю.

Операции действуют на уровень текущего класса; время задаётся по его входу, то есть по результату предыдущего уровня. Повторная обработка фрагмента заменяет несовместимую прежнюю.

### Вставка файлов или PCM-блоков

```python
api.insert_file(
    path: str,
    at_ms: float | None = None,
    label: str = "",
    media_kind: str = "auto",
) -> int

api.insert_block(
    block: numpy.ndarray,
    sample_rate: int,
    at_ms: float | None = None,
    label: str = "Audio insert",
) -> int
```

`insert_file` вставляет источник в монтажную последовательность перед позицией `at_ms`. Если позиция не указана, используется курсор. `media_kind`: `auto`, `audio`, `video`, `image`. `insert_block` принимает PCM-массив `float32` (mono или массив формы `(samples, channels)`) с указанной частотой дискретизации; блок записывается во временный WAV в `cache/`.

Возвращаемое значение — индекс вставленного базового фрагмента в монтажной последовательности.

### Замена аудио или видео размеченного фрагмента

```python
api.replace_fragment_with_file(
    path: str,
    start_ms: float | None = None,
    end_ms: float | None = None,
    media_kind: str = "auto",
)

api.replace_fragment_with_block(
    block: numpy.ndarray,
    sample_rate: int,
    start_ms: float | None = None,
    end_ms: float | None = None,
)
```

`replace_fragment_with_file(..., with_audio=True)` берёт из видеофайла и картинку, и звук; по умолчанию меняется только картинка.

`save_fragment(path, start_ms=None, end_ms=None)` записывает фрагмент текущего уровня в файл (в фоне).

Если `start_ms` и `end_ms` указаны, они должны соответствовать границам фрагмента текущего класса. В противном случае используется фрагмент под курсором.

- Аудиофайл назначается отдельной звуковой дорожкой; исходный видеоряд сохраняется.
- Видеофайл или картинка назначаются видеорядом; исходная звуковая дорожка сохраняется.
- Замену звука и видеоряда можно назначить двумя последовательными вызовами для того же размеченного интервала: данные двух дорожек хранятся независимо.
- Изображение удерживается на экране в течение интервала. Если видео короче длительности интервала, конечный кадр удерживается; если длиннее — длительность результата может увеличиться.
- Если аудиозамена длиннее исходного слота, длительность результата увеличивается; изображение/видео на это время удерживается или замедляется в соответствии с монтажным сегментом.

### Замена картинки для переходов (`motion`, `rife`)

```python
api.set_replacement_provider(callback: Callable[[dict], Any] | None)
```

По умолчанию установлен встроенный поставщик (`smoother.py`). Свой callback заменяет его; `None` отключает переходы, и картинка только ускоряется. Callback вызывается синхронно при назначении `motion` или `rife` и при изменении целевой длительности:

```python
{
    "reason": "smoothing",
    "start_ms": 1200.0,
    "end_ms": 2350.0,
    "class_index": 0,
    "fragment": {...}
}
```

Callback может синхронно вернуть:

```python
"D:/media/replacement.mp4"
# или
{"path": "D:/media/replacement.mp4", "kind": "video"}
```

Поддерживаются `audio`, `video`, `image`, `auto`. Возврат `None` означает, что автоматическая подмена не назначена. Асинхронный обработчик может подписаться на `MainWindow.replacementRequested`; когда внешний файл будет готов, он вызывает `api.replace_fragment_with_file(...)` в GUI-потоке.

`MainWindow` также публикует сигналы:

```python
replacementRequested(dict)
fragmentChanged(dict)
mediaOpened(str)
mediaClosed()
```

### Буфер фрагмента CUT / COPY / PASTE

```python
api.cut_fragment() -> None
api.copy_fragment() -> None
api.paste_fragment(at_ms: float | None = None) -> None
```

Операции применяются к текущему размеченному фрагменту. Буфер содержит исходные медиадиапазоны и фрагментные данные разметки всех классов, хранящиеся внутри выбранного диапазона. `cut_fragment` удаляет фрагмент из монтажной последовательности и сохраняет его в буфере; `paste_fragment` вставляет содержимое в позицию курсора или `at_ms`. COPY можно вставлять несколько раз. CUT после вставки перемещает исходный участок.

### Субтитры и история (методы `MainWindow`, не входят в `EditorAPI`)

```python
window.set_subtitles([{"start_ms": 0, "end_ms": 2000, "text": "..."}], "название шага")
window.set_subtitle_embed(True)       # вшитые субтитры (копии видео)
window.set_subtitles_hidden(True)     # скрыть только на экране
window.undo(); window.redo()
```

## События изменения

Если внешнему модулю требуется знать о новых выбранных фрагментах, изменении меток или открытии проекта, подключайтесь к сигналам `MainWindow`:

```python
window.fragmentChanged.connect(on_fragment_changed)
window.mediaOpened.connect(on_media_opened)
window.replacementRequested.connect(on_replacement_requested)
```

Сигналы не заменяют публичные методы `EditorAPI`; они уведомляют о событии, но не предоставляют право напрямую менять внутренний список `Timeline.fragments`.

## Подготовка и кэш эмбеддингов

`PrepareFileDialog(settings)` предоставляет поля `model_edit`, `layer_spin`, `window_spin`, `step_spin` и `compute_check`. Вызов `apply_to(settings)` переносит выбранные значения в `AppSettings`. Параметр `compute_embeddings_on_open` сохраняется в `settings.json` и определяет начальное состояние флажка. Кэш эмбеддингов имеет имя по SHA-256 от путей/сигнатур исходников, монтажной последовательности и параметров модели; поэтому одноимённые файлы в разных каталогах не конфликтуют.

Для внешнего кода штатный метод подготовки — `MainWindow._calculate_embeddings_with_progress()`; это метод интерфейса приложения, не часть стабильного внешнего фасада `EditorAPI`.

## Независимые API вычислительных модулей

### `Pauses.py`

```python
find_pauses(samples, sample_rate, level_pct=3.0,
            min_pause_ms=300.0, frame_ms=10.0, merge_gap_ms=20.0)
make_pause_markings(pauses, mode="cut", keep_ms=300.0,
                    margin_ms=30.0, duration_ms=None)
detect_pauses_from_file(path, level_pct=3.0, min_pause_ms=300.0,
                        frame_ms=10.0, merge_gap_ms=20.0)
```

`find_pauses` возвращает список `PauseInterval(start_ms, end_ms, rms_pct, quiet_ranges_ms)`. `quiet_ranges_ms` содержит отдельные непрерывные интервалы, где RMS не выше порога. Интервалы, разделённые коротким промежутком выше порога, могут объединяться только для подсчёта/навигации; этот промежуток никогда не включается в разметку. `make_pause_markings` возвращает `PauseMarking`, в котором указаны границы размечаемого участка и конкретного непрерывного тихого интервала. Для каждого такого интервала сохраняются защитные поля по краям (по умолчанию 30 мс с каждой стороны). Порог обнаружения рассчитывается по 99,9-му процентилю активных RMS-окон (почти нулевые окна исключаются). Для непрерывной тишины 200 мс размечается интервал 140 мс, смещённый на 30 мс от начала.

### `Clasters.py`

```python
compute_embeddings(samples, sample_rate, model_name, layer,
                   window_ms, step_ms, progress=None)
cluster_embeddings(embeddings, rms, window_centers_ms, duration_ms,
                   k=4, window_ms=500.0, rms_filter_frac=0.05,
                   merge_gap_ms=0.0)
find_similar_windows(embeddings, rms, window_centers_ms, duration_ms,
                     anchor_ms, distance_limit=0.5,
                     window_ms=500.0, rms_filter_frac=0.05)
```

`k=0` или `k="auto"` включает автоматический выбор количества кластеров. `compute_embeddings` требует PyTorch и Transformers; остальные функции кластеризации работают с готовыми NumPy-массивами и SciPy.

### `Level.py`

```python
build_gain_curve(samples, sample_rate, settings=None)
apply_gain_curve(samples, sample_rate, curve)
apply_level(samples, sample_rate, settings=None)
analyse_level(samples, sample_rate, target_pct=60.0, pause_floor_pct=3.0)
```

`LevelSettings.reference_peak` позволяет нормировать фрагмент относительно пика всей записи, а не только относительно пика этого фрагмента. Кривая не поднимает окна тишины выше порога паузы и имеет ограничение максимального усиления.

### `Record.py`

Чистые функции `trim_silence` и `match_loudness` доступны без GUI. `RecordDialog` (если доступен Qt Multimedia) отдаёт `result_audio` и `result_sample_rate`; главное окно передаёт этот PCM-блок через `api.replace_fragment_with_block`.

### `Render.py`

```python
render_project(source_path, output_path, segments,
               progress=None, cancel=None) -> dict
```

Каждый элемент `segments` содержит `source`, `start`, `end`, при необходимости `cut`, `speed`, `target_duration`, `audio_muted`, `audio_gain_db`, `replacement_path`, `replacement_kind`, `audio_replacement_path` и временные offsets замен. Функция собирает монтаж из нескольких источников и возвращает словарь с итоговым путём и длительностями.


### `smoother.py`, `autopause.py`, `models.py`

```python
smoother.has_gpu() -> bool
smoother.make(folder, method, a, b, target_s, size, cancelled) -> str   # method: "motion" | "rife"
autopause.frame(media, seconds) -> numpy.ndarray
autopause.choose(frame_a, frame_b, gpu) -> str                          # "cut" | "accelerate" | "motion" | "rife"
models.ensure_model(repo_id) -> str                                     # путь к модели в models/
```

`a` и `b` — пары `(файл, секунда)`, `size` — `(ширина, высота)`, `cancelled` — функция без аргументов.

## Проект VideoEditor (.pve)

`.pve` — ZIP-контейнер с `project.json`, сохранённым состоянием всех классов, монтажной последовательностью, настройками проекта, отчётом кластеризации, кэшем рассчитанных эмбеддингов и вложенными файлами замен/вставок. Исходный медиафайл остаётся внешним: в проект записываются его имя, исходный путь и сигнатура (размер и время изменения); при переносе проекта приложение предлагает указать файл заново. Видео-экспорт сохраняется отдельно, по умолчанию как `<имя исходного файла>.edited.<расширение>`, а файл проекта — как `<имя исходного файла>.edited.pve`. Экспорт меток создаёт CSV в UTF-8 с BOM и обязательной колонкой `Класс`.
