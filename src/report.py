"""
Печать результатов экспериментов (docs/spec/04-report.md).
"""

from typing import NamedTuple


class OCRResult(NamedTuple):
    """Результат одного запуска метода (для одного размера клетки).

    Attributes:
        method: название метода: "KNN", "SVM", "Keras MLP", "Keras CNN",
            "PyTorch CNN" или "PyTorch CNN2".
        cell_size: размер клетки перестановки: 1, 2, 4, 7, 14 или 28
            (28 — одна клетка на всё изображение, то есть без перестановки).
        accuracy: доля верных ответов на тестовой выборке, число от 0 до 1.
        train_time: время обучения в секундах (у KNN — только запоминание данных).
        predict_time: время предсказания на тестовой выборке в секундах.
    """

    method: str
    cell_size: int
    accuracy: float
    train_time: float
    predict_time: float


def print_result(result: OCRResult) -> None:
    """Печатает строку с результатами одного запуска метода.
    
    Название метода выравнивается по левому краю в поле шириной 15 символов.

    Формат: `method: Keras CNN      , cell_size:  7, num_cells:  16, accuracy: 0.950, train_time: 1.425, predict_time: 0.605`.

    Args:
        result: результат запуска метода (название, размер клетки, accuracy и времена).
    """
    print(
        f"method: {result.method:<15}, cell_size: {result.cell_size:2d}, num_cells: {(28 // result.cell_size)**2:3d}, "
        f"accuracy: {result.accuracy:.3f}, train_time: {result.train_time:.3f}, "
        f"predict_time: {result.predict_time:.3f}"
    )
