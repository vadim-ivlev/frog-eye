"""
OCR рукописных цифр MNIST свёрточной нейронной сетью (CNN) на Keras.

Суть алгоритма:
- Свёрточные слои скользят небольшими фильтрами 3x3 по изображению и ищут локальные
  узоры (штрихи, дуги). Слои MaxPooling уменьшают карту признаков и дают устойчивость
  к небольшим сдвигам.
- Полносвязный слой с softmax выдаёт вероятности 10 классов; обучение — градиентный
  спуск (Adam) по кросс-энтропии.
- Сеть использует пространственную структуру изображения (соседство пикселей), поэтому,
  в отличие от KNN и SVM (RBF), перестановка клеток должна заметно снижать её accuracy.

Обучает сеть на обучающей части MNIST (клетки переставлены функцией permute) и считает
accuracy на тестовой. Пиксели нормализуются в [0, 1], добавляется ось канала (N, 28, 28, 1).
Для скорости можно ограничить размеры выборок (N_TRAIN, N_TEST).
"""

import os
import sys
import time

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

from keras_setup import import_keras  # noqa: E402
from mnist_data import prepare_data  # noqa: E402
from plotting import save_and_show_incorrect_predictions_html  # noqa: E402

keras = import_keras()


def preprocess(x: np.ndarray) -> np.ndarray:
    """Нормализует в [0, 1] и добавляет ось канала: (N, 28, 28) -> (N, 28, 28, 1)."""
    return (x.astype("float32") / 255.0)[..., np.newaxis]


def build_model():
    """Строит CNN: 2 свёрточных блока и полносвязный классификатор."""
    return keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(10, activation="softmax"),
    ])


def train_keras_cnn(
    x_train: np.ndarray, y_train: np.ndarray, epochs: int, batch_size: int, seed: int
):
    """Обучает CNN на обучающей выборке.

    Args:
        x_train: обучающие изображения (N, 28, 28), возможно с переставленными клетками.
        y_train: метки обучающих изображений.
        epochs: число проходов по обучающей выборке.
        batch_size: размер мини-батча.
        seed: seed инициализации весов и перемешивания.

    Returns:
        Кортеж (обученная модель, время обучения в секундах).
    """
    # Фиксируем seed инициализации весов и перемешивания
    keras.utils.set_random_seed(seed)
    model = build_model()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    start = time.time()
    model.fit(preprocess(x_train), y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    train_time = time.time() - start
    return model, train_time


def evaluate_keras_cnn(
    model, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Считает accuracy обученной сети на тестовой выборке.

    Args:
        model: обученная модель.
        x_test: тестовые изображения (N, 28, 28), клетки переставлены так же, как у обучающих.
        y_test: метки тестовых изображений.

    Returns:
        Кортеж (accuracy, время предсказания в секундах, предсказанные метки).
    """
    x_test = preprocess(x_test)

    start = time.time()
    # Вероятности классов -> класс с максимальной вероятностью
    predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
    accuracy = (predictions == y_test).mean()
    predict_time = time.time() - start

    return accuracy, predict_time, predictions


def main() -> None:
    EPOCHS = 5       # Число проходов по обучающей выборке
    BATCH_SIZE = 128  # Размер мини-батча
    N_TRAIN = 6000   # Сколько обучающих изображений взять (None — все 60000)
    N_TEST = 1000    # Сколько тестовых изображений взять (None — все 10000)
    CELL_SIZES = [28, 14, 7, 4, 2, 1]  # Размеры клеток для перестановки изображения [28, 14, 7, 4, 2, 1]
    SEED = 0         # Фиксируем seed для воспроизводимости
    # Каталог для HTML-страниц с ошибками (в .gitignore, создаётся при запуске)
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    for cell_size in CELL_SIZES:
        # Готовим данные: загрузка и перестановка клеток
        x_train, y_train, x_test, y_test = prepare_data(
            cell_size=cell_size, seed=SEED, n_train=N_TRAIN, n_test=N_TEST
        )
        model, train_time = train_keras_cnn(
            x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED
        )
        accuracy, predict_time, predictions = evaluate_keras_cnn(model, x_test, y_test)
        print(
            f"cell_size: {cell_size:2d}, accuracy: {accuracy:.4f}, "
            f"train_time: {train_time:.4f}, predict_time: {predict_time:.4f}"
        )

        save_and_show_incorrect_predictions_html(
            x_test, predictions, y_test,
            n_first=10, cell_size=cell_size, seed=SEED,
            output_dir=OUTPUT_DIR, filename=f"keras_errors_cell{cell_size}.html",
            title_text=f"Keras CNN Неверные предсказания <br>N_TRAIN={N_TRAIN}, N_TEST={N_TEST}, accuracy={accuracy:.4f}, train_time={train_time:.4f}"
        )


if __name__ == "__main__":
    main()
