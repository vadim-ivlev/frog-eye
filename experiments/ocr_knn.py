"""
OCR рукописных цифр MNIST алгоритмом KNN (k ближайших соседей).

Суть алгоритма KNN:
- Обучения в обычном смысле нет: алгоритм просто запоминает все обучающие
  изображения вместе с метками.
- Чтобы классифицировать новое изображение, считается евклидово расстояние
  от него до каждого запомненного (изображение — вектор из 784 пикселей),
  выбираются K ближайших, и побеждает класс, который среди них встречается чаще всего.
- K — единственный главный гиперпараметр: малое K чувствительно к шуму,
  большое сглаживает границы между классами.
- Плюсы: простота, нет обучения. Минусы: медленное предсказание (расстояния до
  всей обучающей выборки) и большой расход памяти.
- Расстояние зависит от положения каждого пикселя, поэтому перестановка клеток
  сильно меняет соседей. Это и проверяет проект.

Обучает KNeighborsClassifier на обучающей части MNIST и считает accuracy
на тестовой. Пиксели нормализуются в [0, 1] и разворачиваются в векторы длиной 784.
Для скорости можно ограничить размеры выборок (N_TRAIN, N_TEST).
"""

import os
import sys
import time

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from keras_setup import import_keras  # noqa: E402
from permutation import make_permutation, permute  # noqa: E402

keras = import_keras()

K = 3            # Число соседей
N_TRAIN = None   # Сколько обучающих изображений взять (None — все 60000)
N_TEST = None    # Сколько тестовых изображений взять (None — все 10000)

def prepare_data(cell_size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Готовит обучающие и тестовые данные для KNN.

    Загружает MNIST, берёт первые N_TRAIN/N_TEST изображений, переставляет
    клетки одной перестановкой (cell_size, seed) у обеих выборок, разворачивает
    изображения в векторы по 784 пикселя и нормализует значения в [0, 1].

    Args:
        cell_size: размер клетки для permute: 1, 2, 4, 7, 14 или 28.
        seed: seed перестановки клеток.

    Returns:
        Кортеж (x_train, y_train, x_test, y_test): x_* имеют форму (N, 784),
        тип float, y_* — метки-цифры 0..9.
    """
    # Загружаем MNIST: изображения 28x28 (uint8, 0..255) и метки-цифры 0..9
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Берём первые N_TRAIN обучающих и N_TEST тестовых изображений вместе с метками
    x_train, y_train = x_train[:N_TRAIN], y_train[:N_TRAIN]
    x_test, y_test = x_test[:N_TEST], y_test[:N_TEST]

    # Одна и та же перестановка клеток применяется к обучающим и тестовым изображениям
    perm = make_permutation((28 // cell_size) ** 2, seed)
    # permute принимает изображения формы (N, 28, 28), поэтому переставляем до разворачивания в векторы
    x_train = permute(x_train, cell_size, perm)
    x_test = permute(x_test, cell_size, perm)

    # Выводим информацию о параметрах перестановки и размерах выборок
    print(f" cell_size={cell_size}, seed={seed}, train length={len(x_train)}, test length={len(x_test)}")


    return x_train, y_train, x_test, y_test


def main() -> float:
    # Готовим данные: загрузка, перестановка клеток, нормализация
    x_train, y_train, x_test, y_test = prepare_data(cell_size=1, seed=0)
    
    # Разворачиваем каждое изображение в вектор из 784 пикселей
    # и приводим значения к диапазону [0, 1]
    x_train = x_train.reshape(len(x_train), -1) / 255.0
    x_test = x_test.reshape(len(x_test), -1) / 255.0
    
    # Создаём классификатор: K соседей, расчёт на всех ядрах процессора
    knn = KNeighborsClassifier(n_neighbors=K, n_jobs=-1)
    # «Обучение» KNN: классификатор запоминает обучающие векторы и метки
    knn.fit(x_train, y_train)

    # Засекаем время начала предсказания
    start = time.time()
    # Оцениваем качество на тестовой выборке. 
    # accuracy = число верных ответов / число тестовых изображений.
    # Тестовые изображения при этом в «обучении» не участвуют.
    # score(X, y) делает predict(X) и считает долю совпадений с y. 
    # То есть knn.score(x_test, y_test) эквивалентно (knn.predict(x_test) == y_test).mean().
    accuracy = knn.score(x_test, y_test)

    # Выводим accuracy и время предсказания
    print(f"accuracy: {accuracy:.4f} (predict time: {time.time() - start:.1f} s)")
    # Возвращаем accuracy, чтобы использовать его из другого кода
    return accuracy


if __name__ == "__main__":
    main()
