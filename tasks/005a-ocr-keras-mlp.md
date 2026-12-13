# 005a - OCR with Keras MLP

Статус: done

Задача написана задним числом (2026-12-13). Скрипт появился 2026-12-11 без задачи, а задачи 007 и 008 на него опираются.

## Цель

Реализовать OCR рукописных цифр MNIST полносвязной нейронной сетью (MLP) на Keras. Изображения обучающего и тестового набора переставляются функцией `permute()` из `src/permutation.py` до обучения и вычисления accuracy.

Код сделать по аналогии с `experiments/ocr_keras_cnn.py`. Работающий код сохранить в `experiments/ocr_keras_mlp.py`.

## Зависимости

- Spec: `docs/spec/01-data.md`, `docs/spec/03-params.md`, `docs/spec/04-report.md`, `docs/spec/05-plotting.md`
- ADR: 0002
- Предыдущие задачи: 002a, 005

## Что сделать

- Keras берётся через `import_keras()`, данные — через `prepare_data`.
- `preprocess`: пиксели `float32 / 255`, форма `(N, 28, 28)` сохраняется.
- `build_model`: `Input(28, 28)` → `Flatten` → `Dense(128, relu)` → `Dense(10, softmax)`.
- `train_keras_mlp(x_train, y_train, epochs, batch_size, seed)`: `keras.utils.set_random_seed(seed)`, `compile(optimizer="adam", loss="sparse_categorical_crossentropy")` без `metrics`, `fit(..., verbose=0)`. Возвращает `(модель, train_time)`.
- `evaluate_keras_mlp(model, x_test, y_test)`: `predict(batch_size=1000, verbose=0)`, затем `argmax`. Возвращает `(accuracy, predict_time, predictions)`.
- `main(n_train=6000, n_test=1000, cell_sizes=(28, 14, 7, 4, 2, 1))` по `03-params.md`: `EPOCHS = 5`, `BATCH_SIZE = 128`, название метода `Keras MLP`, печать через `print_result`, возврат `list[OCRResult]`. С `--show-incorrect` страница `keras_mlp_errors_cell{cell_size}.html` в `experiments/output/`.

## Критерии приёмки

- [x] `.venv/bin/python experiments/ocr_keras_mlp.py` печатает строку результата для каждого `cell_size`.
- [x] На 6000/1000, seed 0, accuracy 0.903–0.913 при всех `cell_size` (таблица в задаче 007): перестановка клеток почти не влияет на MLP.
- [x] Все тесты проходят: `.venv/bin/python -m pytest`.

## Заметки по выполнению

- Отдельного теста для скрипта нет. `tests/test_ocr_all.py` только импортирует модуль и подменяет его `main`, поэтому модель тестами не проверяется.
- 2026-12-13: убрана метрика `accuracy` из `compile`, `predict` вызывается с `batch_size=1000`, чтобы времена можно было сравнивать с PyTorch (`docs/log.md`).
