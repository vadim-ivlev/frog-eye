# 007 - OCR with PyTorch MLP

Статус: done

## Цель
Реализовать алгоритм оптического распознавания (OCR) рукописных цифр из набора MNIST  
с использованием библиотеки PyTorch и алгоритма (MLP).

Добаввить преобразование изображений обучающего и тестового набора с помощью функции permute() определенной в src/permutation.py перед обучением и вычислением accuracy.

Код сделать по аналогии с `experiments/ocr_keras_mlp.py`, но с использованием PyTorch.
Работающий код сохранить в файле ocr_pytorch_mlp.py.

## Зависимости

- Spec: `docs/spec/01-data.md`, `docs/spec/03-params.md`, `docs/spec/04-report.md`
- ADR: 0005
- Предыдущие задачи: 002a, 005a, 006


## Заметки по выполнению

- Код: `experiments/ocr_pytorch_mlp.py`, тесты `tests/test_ocr_pytorch_mlp.py`. Данные готовит `prepare_data`, где применяется `permute`.
- Модель та же, что в `ocr_keras_mlp.py`: Flatten → Linear(784, 128) + ReLU → Linear(128, 10), на выходе логиты (softmax входит в `CrossEntropyLoss`). Инициализация, выбор устройства и seed — по ADR 0005, новый ADR не нужен. 5 эпох, batch 128, seed 0. Цикл обучения и оценки такой же, как в `ocr_pytorch_cnn.py`.
- В `docs/spec/04-report.md` добавлено название метода `PyTorch MLP`.
- Результаты на 6000 train / 1000 test, seed 0 (MPS); повторный запуск дал ту же accuracy:

| cell_size | PyTorch MLP | Keras MLP |
|---|---|---|
| 28 | 0.904 | 0.903 |
| 14 | 0.908 | 0.913 |
| 7 | 0.900 | 0.908 |
| 4 | 0.903 | 0.908 |
| 2 | 0.898 | 0.906 |
| 1 | 0.904 | 0.903 |

- Как и ожидалось, перестановка клеток почти не влияет на accuracy MLP: разброс ±0.005 объясняется тем, что при одном и том же seed начальные веса попадают на другие пиксели.
