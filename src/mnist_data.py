"""
Подготовка данных MNIST: загрузка, обрезка выборок, перестановка клеток
(docs/spec/01-data.md).
"""

import numpy as np

from keras_setup import import_keras
from permutation import make_permutation, permute

keras = import_keras()


def prepare_data(
    cell_size: int, seed: int, n_train: int | None, n_test: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Готовит обучающие и тестовые данные для KNN.

    Загружает MNIST, берёт первые n_train/n_test изображений, переставляет
    клетки одной перестановкой (cell_size, seed) у обеих выборок. Разворачивание
    в векторы и нормализация выполняются позже, в train_knn и evaluate_knn.

    Args:
        cell_size: размер клетки для permute: 1, 2, 4, 7, 14 или 28.
        seed: seed перестановки клеток.
        n_train: сколько обучающих изображений взять (None — все 60000).
        n_test: сколько тестовых изображений взять (None — все 10000).

    Returns:
        Кортеж (x_train, y_train, x_test, y_test): x_* имеют форму (N, 28, 28),
        тип uint8 (значения 0..255, клетки переставлены), y_* — метки-цифры 0..9.
    """
    # Загружаем MNIST: изображения 28x28 (uint8, 0..255) и метки-цифры 0..9
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Берём первые n_train обучающих и n_test тестовых изображений вместе с метками
    x_train, y_train = x_train[:n_train], y_train[:n_train]
    x_test, y_test = x_test[:n_test], y_test[:n_test]

    # Одна и та же перестановка клеток применяется к обучающим и тестовым изображениям
    perm = make_permutation((28 // cell_size) ** 2, seed)
    # permute принимает изображения формы (N, 28, 28), поэтому переставляем до разворачивания в векторы
    x_train = permute(x_train, cell_size, perm)
    x_test = permute(x_test, cell_size, perm)

    # Выводим информацию о параметрах перестановки и размерах выборок
    print(f"cell_size={cell_size}, seed={seed}, train length={len(x_train)}, test length={len(x_test)}")

    return x_train, y_train, x_test, y_test
