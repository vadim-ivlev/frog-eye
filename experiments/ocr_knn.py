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
    print(f" cell_size={cell_size}, seed={seed}, train length={len(x_train)}, test length={len(x_test)}")


    return x_train, y_train, x_test, y_test


def train_knn(
    x_train: np.ndarray, y_train: np.ndarray
) -> tuple[KNeighborsClassifier, float]:
    """Подготавливает векторы и «обучает» KNN на обучающей выборке.

    Изображения (N, 28, 28) разворачиваются в векторы по 784 пикселя, значения
    нормализуются в [0, 1], после чего классификатор запоминает обучающие данные.

    Args:
        x_train: обучающие изображения (N, 28, 28), возможно с переставленными клетками.
        y_train: метки обучающих изображений.

    Returns:
        Кортеж (обученный классификатор, время обучения в секундах).
    """
    # Разворачиваем каждое изображение в вектор из 784 пикселей
    # и приводим значения к диапазону [0, 1]
    x_train = x_train.reshape(len(x_train), -1) / 255.0

    # Создаём классификатор: K соседей, расчёт на всех ядрах процессора
    knn = KNeighborsClassifier(n_neighbors=K, n_jobs=-1)
    # Засекаем время начала обучения
    start = time.time()
    # «Обучение» KNN: классификатор запоминает обучающие векторы и метки
    knn.fit(x_train, y_train)
    # вычисляем длительность
    train_time = time.time() - start
    print(f"train time: {train_time:.1f} s")
    return knn, train_time


def evaluate_knn(
    knn: KNeighborsClassifier, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[float, float]:
    """Считает accuracy обученного KNN на тестовой выборке.

    Изображения (N, 28, 28) разворачиваются в векторы по 784 пикселя, значения
    нормализуются в [0, 1]. Возвращаемое время — это время предсказания
    (у KNN именно оно значимо, обучение лишь запоминает данные).

    Args:
        knn: обученный классификатор.
        x_test: тестовые изображения (N, 28, 28), клетки переставлены так же, как у обучающих.
        y_test: метки тестовых изображений.

    Returns:
        Кортеж (accuracy, время предсказания в секундах).
    """
    # Тестовые изображения тоже разворачиваем в векторы по 784 и нормализуем
    x_test = x_test.reshape(len(x_test), -1) / 255.0

    # Засекаем время начала предсказания
    start = time.time()
    # Оцениваем качество на тестовой выборке.
    # accuracy = число верных ответов / число тестовых изображений.
    # Тестовые изображения при этом в «обучении» не участвуют.
    # score(X, y) делает predict(X) и считает долю совпадений с y.
    # То есть knn.score(x_test, y_test) эквивалентно (knn.predict(x_test) == y_test).mean().
    accuracy = knn.score(x_test, y_test)
    predict_time = time.time() - start

    # Выводим accuracy и время предсказания
    print(f"accuracy: {accuracy:.4f} (predict time: {predict_time:.1f} s)")
    return accuracy, predict_time


def main() -> float:
    # Готовим данные: загрузка, перестановка клеток, нормализация
    x_train, y_train, x_test, y_test = prepare_data(cell_size=1, seed=0, n_train=N_TRAIN, n_test=N_TEST)
    
    # Обучаем классификатор 
    knn, train_time = train_knn(x_train, y_train)

    # Оцениваем обученный классификатор на тестовой выборке
    accuracy, predict_time = evaluate_knn(knn, x_test, y_test)
    # Возвращаем accuracy, чтобы использовать его из другого кода
    return accuracy


if __name__ == "__main__":
    main()
