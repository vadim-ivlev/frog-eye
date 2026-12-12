"""
OCR рукописных цифр MNIST полносвязной нейронной сетью (MLP) на PyTorch.

Аналог experiments/ocr_keras_mlp.py без Keras: та же архитектура, те же гиперпараметры
и та же инициализация весов (ADR 0005), но цикл обучения написан явно.

Суть алгоритма:
- Изображение разворачивается в вектор из 784 пикселей и подаётся в скрытый слой из
  128 нейронов с активацией ReLU; каждый нейрон связан со всеми пикселями.
- Выходной слой выдаёт оценки (логиты) 10 классов; обучение — градиентный спуск (Adam)
  по кросс-энтропии (softmax входит в функцию потерь).
- Сеть не знает о соседстве пикселей: для неё перестановка пикселей сводится к
  перестановке столбцов первого весового слоя. Как и у KNN и SVM (RBF), accuracy при
  перестановке клеток должна почти не меняться (расхождения — из-за случайной инициализации).

Обучает сеть на обучающей части MNIST (клетки переставлены функцией permute) и считает
accuracy на тестовой. Пиксели нормализуются в [0, 1]; разворачивание в вектор делает слой Flatten.
Для скорости можно ограничить размеры выборок (--n-train, --n-test).
"""

import os
import sys
import time
from collections.abc import Sequence

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from mnist_data import prepare_data  # noqa: E402
from params import read_command_line_params  # noqa: E402
from plotting import save_and_show_incorrect_predictions_html  # noqa: E402
from report import OCRResult, print_result  # noqa: E402

# Тот же порядок выбора устройства, что и у Keras с бэкендом torch
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def preprocess(x: np.ndarray) -> torch.Tensor:
    """Нормализует значения пикселей в [0, 1], форма (N, 28, 28) сохраняется."""
    return torch.from_numpy(x.astype("float32") / 255.0)


def build_model() -> nn.Sequential:
    """Строит MLP: Flatten -> Linear(784, 128) + ReLU -> Linear(128, 10) (выход — логиты)."""
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128), nn.ReLU(),
        nn.Linear(128, 10),
    )
    # Инициализация как в Keras: веса Glorot uniform, смещения нулевые
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def train_pytorch_mlp(
    x_train: np.ndarray, y_train: np.ndarray, epochs: int, batch_size: int, seed: int
) -> tuple[nn.Sequential, float]:
    """Обучает MLP на обучающей выборке.

    Args:
        x_train: обучающие изображения (N, 28, 28), возможно с переставленными клетками.
        y_train: метки обучающих изображений.
        epochs: число проходов по обучающей выборке.
        batch_size: размер мини-батча.
        seed: seed инициализации весов и перемешивания.

    Returns:
        Кортеж (обученная модель, время обучения в секундах).
    """
    # Фиксируем seed инициализации весов, для перемешивания — свой генератор
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build_model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters())
    loss_fn = nn.CrossEntropyLoss()

    start = time.time()
    x = preprocess(x_train).to(DEVICE)
    y = torch.from_numpy(y_train.astype("int64")).to(DEVICE)
    model.train()
    for _ in range(epochs):
        # Новый случайный порядок изображений в каждой эпохе
        order = torch.randperm(len(x), generator=generator).to(DEVICE)
        for batch in order.split(batch_size):
            optimizer.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimizer.step()
    # MPS и CUDA выполняют операции асинхронно: дожидаемся их перед замером времени
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.time() - start
    return model, train_time


def evaluate_pytorch_mlp(
    model: nn.Sequential, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Считает accuracy обученной сети на тестовой выборке.

    Args:
        model: обученная модель.
        x_test: тестовые изображения (N, 28, 28), клетки переставлены так же, как у обучающих.
        y_test: метки тестовых изображений.

    Returns:
        Кортеж (accuracy, время предсказания в секундах, предсказанные метки).
    """
    x = preprocess(x_test)

    start = time.time()
    model.eval()
    with torch.no_grad():
        # Порциями, чтобы большая выборка помещалась в память устройства
        predictions = torch.cat(
            [model(batch.to(DEVICE)).argmax(dim=1).cpu() for batch in x.split(1000)]
        ).numpy()
    accuracy = (predictions == y_test).mean()
    predict_time = time.time() - start

    return accuracy, predict_time, predictions


def main(
    n_train: int | None = 6000,
    n_test: int | None = 1000,
    cell_sizes: Sequence[int] = (28, 14, 7, 4, 2, 1),
) -> list[OCRResult]:
    """Обучает и оценивает MLP для каждого размера клетки.

    Args:
        n_train: сколько обучающих изображений взять (None — все).
        n_test: сколько тестовых изображений взять (None — все).
        cell_sizes: размеры клеток перестановки.

    Аргументы задают значения по умолчанию: командная строка их переопределяет.

    Returns:
        Результаты по одному на размер клетки.
    """
    n_train, n_test, cell_sizes, seed, show_incorrect = read_command_line_params(
        n_train=n_train, n_test=n_test, cell_sizes=cell_sizes
    )
    results: list[OCRResult] = []
    EPOCHS = 5       # Число проходов по обучающей выборке
    BATCH_SIZE = 128  # Размер мини-батча
    # Каталог для HTML-страниц с ошибками (в .gitignore, создаётся при запуске)
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    for cell_size in cell_sizes:
        # Готовим данные: загрузка и перестановка клеток
        x_train, y_train, x_test, y_test = prepare_data(
            cell_size=cell_size, seed=seed, n_train=n_train, n_test=n_test
        )
        model, train_time = train_pytorch_mlp(
            x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, seed=seed
        )
        accuracy, predict_time, predictions = evaluate_pytorch_mlp(model, x_test, y_test)
        result = OCRResult("PyTorch MLP", cell_size, float(accuracy), train_time, predict_time)
        results.append(result)
        print_result(result)

        if show_incorrect:
            save_and_show_incorrect_predictions_html(
                x_test, predictions, y_test,
                n_first=10, cell_size=cell_size, seed=seed,
                output_dir=OUTPUT_DIR, filename=f"pytorch_mlp_errors_cell{cell_size}.html",
                title_text=f"PyTorch MLP Неверные предсказания <br>N_TRAIN={n_train}, N_TEST={n_test}, accuracy={accuracy:.4f}, train_time={train_time:.4f}"
            )

    return results


if __name__ == "__main__":
    main()
