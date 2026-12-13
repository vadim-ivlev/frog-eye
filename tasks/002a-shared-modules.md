# 002a. Общие модули `src/` для экспериментов

Статус: done

Задача написана задним числом (2026-12-13). Модули появились по ходу задач 003–008 (2026-12-08 … 2026-12-12) без отдельной задачи. При пересборке их нужно создать до скриптов OCR, потому что задачи 003–008 на них опираются.

## Цель

Создать общие модули, которыми пользуются все скрипты `experiments/ocr_*.py`: Keras с бэкендом torch, подготовку данных MNIST, параметры командной строки, печать результатов и графику. Добавить наглядную проверку перестановки `experiments/digits.py`.

## Зависимости

- Spec: `docs/spec/01-data.md`, `docs/spec/02-permutation.md`, `docs/spec/03-params.md`, `docs/spec/04-report.md`, `docs/spec/05-plotting.md`
- ADR: 0002 (бэкенд Keras), 0004 (аннотации типов)
- Предыдущие задачи: 002

## Что сделать

- `src/keras_setup.py`: `import_keras()` по ADR 0002 (константа `BACKEND = "torch"`, `os.environ.setdefault`, `RuntimeError` при другом бэкенде).
- `src/mnist_data.py`: `prepare_data` по контракту `01-data.md`.
- `src/params.py`: `Params` и `read_command_line_params` по контракту `03-params.md`.
- `src/report.py`: `OCRResult`, `print_result` и `format_results_table` по контракту `04-report.md`.
- `src/plotting.py`: функции из `05-plotting.md`.
- `experiments/digits.py`: берёт первые `N_IMAGES = 10` обучающих изображений, переставляет клетки перестановкой `make_permutation((28 // CELL_SIZE) ** 2, SEED)` (`CELL_SIZE = 1`, `SEED = 0`), восстанавливает их через `unpermute`, печатает `restored == original: True` и показывает `display_image_grid` с сеткой `N_IMAGES × 3`: в строке исходное, переставленное и восстановленное изображение.
- Скрипты из `experiments/` добавляют `src/` в `sys.path` сами (ADR 0002), тестам его даёт `pytest.ini`.

## Критерии приёмки

- [x] `tests/test_mnist_data.py`: формы и `dtype`, разные `cell_size` дают разные изображения, обе выборки переставлены одной перестановкой и восстанавливаются `unpermute`.
- [x] `tests/test_params.py`: значения по умолчанию, переопределение из командной строки, `all` → `None`, `--show-incorrect`.
- [x] `tests/test_report.py`: формат строки `print_result` и таблицы `format_results_table`.
- [x] `tests/test_plotting.py`: `display_image` вызывает `plt.show` один раз, заголовок `label: <метка>`, серая палитра, данные не искажаются, оси выключены, размер 2×2.
- [x] `.venv/bin/python experiments/digits.py` печатает `restored == original: True`.
- [x] Все тесты проходят: `.venv/bin/python -m pytest`.

## Заметки по выполнению

- `keras_setup.py` и `plotting.py` — 2026-12-08 (ADR 0002). `mnist_data.py` выделен из `ocr_knn.py` 2026-12-11. `params.py` и `report.py` — 2026-12-12 (см. `docs/log.md`).
- Тесты покрывают только `display_image` из `plotting.py`, HTML-страницы с ошибками не тестируются.
- В `01-data.md` сказано, что `prepare_data` печатает параметры перестановки и размеры выборок, но текущий код ничего не печатает. Нужно решить, что верно: spec или код.
