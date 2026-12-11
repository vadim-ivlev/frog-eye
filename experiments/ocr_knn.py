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
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from mnist_data import prepare_data  # noqa: E402
from plotting import show_incorrect_predictions  # noqa: E402
from plotting import save_and_show_incorrect_predictions_html  # noqa: E402


def train_knn(
    x_train: np.ndarray, y_train: np.ndarray, k: int
) -> tuple[KNeighborsClassifier, float]:
    """Подготавливает векторы и «обучает» KNN на обучающей выборке.

    Изображения (N, 28, 28) разворачиваются в векторы по 784 пикселя, значения
    нормализуются в [0, 1], после чего классификатор запоминает обучающие данные.

    Args:
        x_train: обучающие изображения (N, 28, 28), возможно с переставленными клетками.
        y_train: метки обучающих изображений.
        k: число ближайших соседей.
        
    Returns:
        Кортеж (обученный классификатор, время обучения в секундах).
    """
    # Разворачиваем каждое изображение в вектор из 784 пикселей
    # и приводим значения к диапазону [0, 1]
    x_train = x_train.reshape(len(x_train), -1) / 255.0

    # Создаём классификатор: K соседей, расчёт на всех ядрах процессора
    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    # Засекаем время начала обучения
    start = time.time()
    # «Обучение» KNN: классификатор запоминает обучающие векторы и метки
    knn.fit(x_train, y_train)
    # вычисляем длительность
    train_time = time.time() - start
    return knn, train_time


def evaluate_knn(
    knn: KNeighborsClassifier, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Считает accuracy обученного KNN на тестовой выборке.

    Изображения (N, 28, 28) разворачиваются в векторы по 784 пикселя, значения
    нормализуются в [0, 1]. Возвращаемое время — это время предсказания
    (у KNN именно оно значимо, обучение лишь запоминает данные).

    Args:
        knn: обученный классификатор.
        x_test: тестовые изображения (N, 28, 28), клетки переставлены так же, как у обучающих.
        y_test: метки тестовых изображений.

    Returns:
        Кортеж (accuracy, время предсказания в секундах, предсказанные метки).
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
    # accuracy = knn.score(x_test, y_test)
    
    # Предсказания классов для тестовых изображений
    predictions = knn.predict(x_test)
    # accuracy = число верных ответов / число тестовых изображений.
    accuracy = (predictions == y_test).mean()
        
    predict_time = time.time() - start

    return accuracy, predict_time, predictions



def main() -> None:
    K = 3            # Число соседей для голосования KNN
    N_TRAIN = 6000   # Сколько обучающих изображений взять (None — все 60000)
    N_TEST = 1000    # Сколько тестовых изображений взять (None — все 10000)
    CELL_SIZES = [28, 14] # Размеры клеток для перестановки изображения [28, 14, 7, 4, 2, 1]
    SEED = 0         # Фиксируем seed для воспроизводимости
    # Каталог для HTML-страниц с ошибками (в .gitignore, создаётся при запуске)
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    
    for cell_size in CELL_SIZES:
        # Готовим данные: загрузка, перестановка клеток, нормализация
        x_train, y_train, x_test, y_test = prepare_data(cell_size=cell_size, seed=SEED, n_train=N_TRAIN, n_test=N_TEST)
        # Обучаем классификатор 
        knn, train_time = train_knn(x_train, y_train, k=K)
        
        # Оцениваем обученный классификатор на тестовой выборке
        accuracy, predict_time, predictions = evaluate_knn(knn, x_test, y_test)        
        print(f"cell_size: {cell_size:2d}, accuracy: {accuracy:.4f}, train_time: {train_time:.4f}, predict_time: {predict_time:.4f}")
    
        # Показываем первые неверно классифицированные изображения для некоторых клеточных перестановок
        if cell_size in [28, 14]:
            # show_incorrect_predictions(x_test, predictions, y_test, n_first=10, cell_size=cell_size, seed=SEED)
            save_and_show_incorrect_predictions_html(
                x_test, predictions, y_test,
                n_first=10, cell_size=cell_size, seed=SEED,
                output_dir=OUTPUT_DIR, filename=f"knn_errors_cell{cell_size}.html",
                title_text=f"KNN Неверные предсказания <br>N_TRAIN={N_TRAIN}, N_TEST={N_TEST}, accuracy={accuracy:.4f}, train_time={train_time:.4f}"
            )
            


if __name__ == "__main__":
    main()
