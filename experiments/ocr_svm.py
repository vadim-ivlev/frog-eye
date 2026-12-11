"""
OCR рукописных цифр MNIST алгоритмом SVM (метод опорных векторов).

Суть алгоритма SVM:
- Алгоритм ищет границу между классами, максимально удалённую от ближайших
  обучающих объектов (опорных векторов): чем шире «зазор», тем лучше обобщение.
- Ядро (kernel) позволяет строить нелинейные границы. Здесь используется
  радиальное ядро RBF: сходство двух изображений убывает с ростом расстояния между ними.
- Многоклассовая задача (10 цифр) сводится к набору бинарных «один против одного».
- Главные гиперпараметры: C (штраф за ошибки) и gamma (ширина ядра RBF).
- Плюсы: высокая точность на MNIST, быстрое предсказание относительно KNN.
  Минусы: обучение сильно растёт с размером выборки (примерно квадратично).

Обучает SVC на обучающей части MNIST и считает accuracy на тестовой.
Пиксели нормализуются в [0, 1] и разворачиваются в векторы длиной 784.
Для скорости можно ограничить размеры выборок (N_TRAIN, N_TEST).
"""

import os
import sys
import time

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from mnist_data import prepare_data  # noqa: E402
from plotting import save_and_show_incorrect_predictions_html  # noqa: E402


def train_svm(
    x_train: np.ndarray, y_train: np.ndarray, c: float, gamma: str | float
) -> tuple[SVC, float]:
    """Подготавливает векторы и обучает SVM на обучающей выборке.

    Изображения (N, 28, 28) разворачиваются в векторы по 784 пикселя, значения
    нормализуются в [0, 1], после чего обучается SVC с ядром RBF.

    Args:
        x_train: обучающие изображения (N, 28, 28), возможно с переставленными клетками.
        y_train: метки обучающих изображений.
        c: штраф за ошибки классификации.
        gamma: ширина ядра RBF.

    Returns:
        Кортеж (обученный классификатор, время обучения в секундах).
    """
    # Разворачиваем каждое изображение в вектор из 784 пикселей
    # и приводим значения к диапазону [0, 1]
    x_train = x_train.reshape(len(x_train), -1) / 255.0

    svm = SVC(kernel="rbf", C=c, gamma=gamma)
    start = time.time()
    svm.fit(x_train, y_train)
    train_time = time.time() - start
    return svm, train_time


def evaluate_svm(
    svm: SVC, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Считает accuracy обученного SVM на тестовой выборке.

    Args:
        svm: обученный классификатор.
        x_test: тестовые изображения (N, 28, 28), клетки переставлены так же, как у обучающих.
        y_test: метки тестовых изображений.

    Returns:
        Кортеж (accuracy, время предсказания в секундах, предсказанные метки).
    """
    x_test = x_test.reshape(len(x_test), -1) / 255.0

    start = time.time()
    # Предсказания классов для тестовых изображений
    predictions = svm.predict(x_test)
    # accuracy = доля верных ответов
    accuracy = (predictions == y_test).mean()
    predict_time = time.time() - start

    return accuracy, predict_time, predictions


def main() -> None:
    C = 5.0          # Штраф за ошибки классификации
    GAMMA = "scale"  # Ширина ядра RBF (scale = 1 / (n_features * X.var()))
    N_TRAIN = 6000   # Сколько обучающих изображений взять (None — все 60000)
    N_TEST = 1000    # Сколько тестовых изображений взять (None — все 10000)
    CELL_SIZES = [28,14]  # Размеры клеток для перестановки изображения [28, 14, 7, 4, 2, 1]
    SEED = 0         # Фиксируем seed для воспроизводимости
    # Каталог для HTML-страниц с ошибками (в .gitignore, создаётся при запуске)
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    for cell_size in CELL_SIZES:
        # Готовим данные: загрузка и перестановка клеток
        x_train, y_train, x_test, y_test = prepare_data(
            cell_size=cell_size, seed=SEED, n_train=N_TRAIN, n_test=N_TEST
        )
        svm, train_time = train_svm(x_train, y_train, c=C, gamma=GAMMA)
        accuracy, predict_time, predictions = evaluate_svm(svm, x_test, y_test)
        print(
            f"cell_size: {cell_size:2d}, accuracy: {accuracy:.4f}, "
            f"train_time: {train_time:.4f}, predict_time: {predict_time:.4f}"
        )

        # Показываем первые неверно классифицированные изображения для некоторых клеточных перестановок
        if cell_size in [28]:
            save_and_show_incorrect_predictions_html(
                x_test, predictions, y_test,
                n_first=10, cell_size=cell_size, seed=SEED,
                output_dir=OUTPUT_DIR, filename=f"svm_errors_cell{cell_size}.html",
                title_text=f"SVM Неверные предсказания <br>N_TRAIN={N_TRAIN}, N_TEST={N_TEST}, accuracy={accuracy:.4f}, train_time={train_time:.4f}"
            )


if __name__ == "__main__":
    main()
