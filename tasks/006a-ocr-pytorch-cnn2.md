# 006a - OCR with PyTorch CNN, вариант 2

Статус: done

Задача написана задним числом (2026-12-13). Скрипт появился в тот же день без задачи. В сравнение `ocr_all.py` (задача 008) он не входит.

## Цель

Вариант CNN на PyTorch с другими гиперпараметрами, чтобы оценить, насколько потеря точности CNN при перестановке клеток зависит от архитектуры.

## Зависимости

- Spec: `docs/spec/01-data.md`, `docs/spec/03-params.md`, `docs/spec/04-report.md`, `docs/spec/05-plotting.md`
- ADR: 0005 (действуют только выбор устройства и seed)
- Предыдущие задачи: 006

## Что сделать

- Скрипт `experiments/ocr_pytorch_cnn2.py` по образцу `ocr_pytorch_cnn.py` (тот же цикл обучения и оценки, тот же выбор устройства CUDA → MPS → CPU, `torch.manual_seed` и отдельный `torch.Generator` для перемешивания).
- `build_model`: `Conv2d(1, 32, 3, padding=1)` + ReLU → `MaxPool2d(2)` → `Conv2d(32, 64, 3, padding=1)` + ReLU → `MaxPool2d(2)` → `Flatten` → `Linear(64·7·7, 128)` + ReLU → `Linear(128, 10)`. Без Dropout, инициализация PyTorch по умолчанию.
- Adam (`lr=0.001`), `CrossEntropyLoss`, `EPOCHS = 5`, `BATCH_SIZE = 64`.
- Название метода `PyTorch CNN2`, страница ошибок `pytorch2_errors_cell{cell_size}.html`.
- Тест `tests/test_ocr_pytorch_cnn2.py`.

## Критерии приёмки

- [x] Выход модели на входе `(3, 1, 28, 28)` имеет форму `(3, 10)`, число параметров 421 642.
- [x] Все тесты проходят: `.venv/bin/python -m pytest`.

## Заметки по выполнению

- Seed 0, accuracy при cell_size 28 / 1: на 6000/1000 — 0.974 / 0.899 (PyTorch CNN: 0.946 / 0.853), на 60000/10000 — 0.991 / 0.965 (PyTorch CNN: 0.989 / 0.956).
