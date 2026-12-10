"""
OCR рукописных цифр MNIST алгоритмом KNN (k ближайших соседей).

Обучает KNeighborsClassifier на обучающей части MNIST и считает accuracy
на тестовой. Пиксели нормализуются в [0, 1] и разворачиваются в векторы длиной 784.
Для скорости можно ограничить размеры выборок (N_TRAIN, N_TEST).
"""

import os
import sys
import time

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import sklearn  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from keras_setup import import_keras  # noqa: E402
keras = import_keras()

K = 3            # Число соседей
N_TRAIN = None   # Сколько обучающих изображений взять (None — все 60000)
N_TEST = None    # Сколько тестовых изображений взять (None — все 10000)


def main() -> float:
    # Загружаем MNIST: изображения 28x28 (uint8, 0..255) и метки-цифры 0..9
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    # Берём первые N_TRAIN изображений, разворачиваем каждое в вектор из 784
    # пикселей и приводим значения к диапазону [0, 1]
    x_train = x_train[:N_TRAIN].reshape(len(x_train[:N_TRAIN]), -1) / 255.0
    # Обрезаем метки обучающей выборки так же, как изображения
    y_train = y_train[:N_TRAIN]
    # То же для тестовых изображений: первые N_TEST, векторы по 784, нормализация
    x_test = x_test[:N_TEST].reshape(len(x_test[:N_TEST]), -1) / 255.0
    # Обрезаем тестовые метки
    y_test = y_test[:N_TEST]

    # Выводим версию sklearn, k и размеры выборок для воспроизводимости
    print(f"sklearn {sklearn.__version__}, k={K}, train={len(x_train)}, test={len(x_test)}")

    # Создаём классификатор: K соседей, расчёт на всех ядрах процессора
    knn = KNeighborsClassifier(n_neighbors=K, n_jobs=-1)
    # «Обучение» KNN: классификатор запоминает обучающие векторы и метки
    knn.fit(x_train, y_train)

    # Засекаем время начала предсказания
    start = time.time()
    # Предсказываем классы тестовых изображений и считаем долю верных ответов
    accuracy = knn.score(x_test, y_test)
    # Выводим accuracy и время предсказания
    print(f"accuracy: {accuracy:.4f} (predict time: {time.time() - start:.1f} s)")
    # Возвращаем accuracy, чтобы использовать его из другого кода
    return accuracy


if __name__ == "__main__":
    main()
