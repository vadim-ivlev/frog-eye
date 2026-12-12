# 005 - OCR with Keras

Статус: done

## Цель
Реализовать алгоритм оптического распознавания (OCR) рукописных цифр из набора MNIST  
с использованием библиотеки Keras. 

Добаввить преобразование изображений обучающего и тестового набора с помощью функции permute() определенной в src/permutation.py перед обучением и вычислением accuracy.

Код сделать по аналогии с `experiments/ocr_knn.py` и `experiments/ocr_svm.py`.
Работающий код сохранить в файле ocr_keras_cnn.py.


## Заметки по выполнению

- Код: `experiments/ocr_keras_cnn.py` (по аналогии с `ocr_knn.py`/`ocr_svm.py`: `train_keras`, `evaluate_keras`, `main`; данные через `prepare_data`, где применяется `permute`). Keras берётся через `import_keras()` (ADR 0002).
- Модель: CNN (Conv32-Pool-Conv64-Pool-Flatten-Dropout 0.5-Dense 10 softmax), Adam, 5 эпох, batch 128, `set_random_seed(0)`. Пиксели делятся на 255, добавляется ось канала.
- Результат на выборке 6000 train / 1000 test, seed 0: cell_size 28 — accuracy 0.9540; cell_size 14 — 0.9190. В отличие от KNN и SVM, перестановка клеток снижает точность CNN, так как она использует соседство пикселей.
- Гиперпараметры не подбирались; запуск на полном наборе не делался (N_TRAIN/N_TEST как у остальных скриптов). Spec и ADR не менялись.
