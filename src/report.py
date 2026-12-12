"""
Печать результатов экспериментов (docs/spec/04-report.md).
"""


def print_result(
    method: str, cell_size: int, accuracy: float, train_time: float, predict_time: float
) -> None:
    """Печатает строку с результатами одного запуска метода.

    Название метода выравнивается по левому краю в поле шириной 20 символов.

    Формат: `method: Keras CNN           , cell_size:  7, accuracy: 0.9500, train_time: 1.4250, predict_time: 0.6045`.

    Args:
        method: название метода (например, "KNN", "SVM", "Keras MLP", "Keras CNN").
        cell_size: размер клетки перестановки.
        accuracy: доля верных ответов на тестовой выборке.
        train_time: время обучения в секундах.
        predict_time: время предсказания в секундах.
    """
    print(
        f"method: {method:<20}, cell_size: {cell_size:2d}, accuracy: {accuracy:.4f}, "
        f"train_time: {train_time:.4f}, predict_time: {predict_time:.4f}"
    )
