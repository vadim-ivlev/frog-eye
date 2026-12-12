"""
Печать результатов экспериментов (docs/spec/04-report.md).
"""

from collections.abc import Sequence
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


def format_results_table(
    results: Sequence[OCRResult], n_train: int | None, n_test: int | None
) -> str:
    """Строит сравнительную таблицу accuracy в формате markdown.

    Args:
        results: результаты запусков разных методов.
        n_train: сколько обучающих изображений использовано (None — все).
        n_test: сколько тестовых изображений использовано (None — все).

    Returns:
        Markdown с заголовком, размерами выборок и таблицей: строки — cell_size,
        столбцы — методы, в порядке первого появления в `results`.
    """
    # dict.fromkeys убирает повторы и сохраняет порядок
    methods = list(dict.fromkeys(r.method for r in results))
    cell_sizes = list(dict.fromkeys(r.cell_size for r in results))
    accuracy = {(r.cell_size, r.method): f"{r.accuracy:.3f}" for r in results}

    lines = [
        "## Сравнительная таблица результатов OCR",
        "после случайных перестановок сегментов изображений разных размеров и различных методов.",
        "",
        f"количество обучающих изображений: {'all' if n_train is None else n_train}, "
        f"количество тестовых изображений: {'all' if n_test is None else n_test}",
        "",
        "| " + " | ".join(["cell_size", *methods]) + " |",
        "|" + " ---: |" * (len(methods) + 1),
    ]
    for cell_size in cell_sizes:
        cells = [accuracy.get((cell_size, method), "—") for method in methods]
        lines.append("| " + " | ".join([str(cell_size), *cells]) + " |")
    return "\n".join(lines) + "\n"
