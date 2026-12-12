"""
Сравнение методов OCR на MNIST с перестановкой клеток.

По очереди запускает main из ocr_knn, ocr_svm, ocr_keras_mlp, ocr_pytorch_mlp,
ocr_keras_cnn и ocr_pytorch_cnn с одними и теми же параметрами и сводит accuracy
в одну таблицу: строки — размеры клеток, столбцы — методы. Таблица печатается
на экран и сохраняется в experiments/ocr_all_results.md.

Параметры командной строки те же, что у остальных скриптов (--n-train, --n-test,
--cell-sizes, --seed, --show-incorrect), и действуют на все методы.
"""

import os
import sys
from collections.abc import Sequence

from rich.console import Console
from rich.markdown import Markdown

# Добавляем в путь поиска модулей каталог src и каталог самого скрипта
EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(EXPERIMENTS_DIR, "..", "src"))
sys.path.insert(0, EXPERIMENTS_DIR)

import ocr_keras_cnn  # noqa: E402
import ocr_keras_mlp  # noqa: E402
import ocr_knn  # noqa: E402
import ocr_pytorch_cnn  # noqa: E402
import ocr_pytorch_mlp  # noqa: E402
import ocr_svm  # noqa: E402
from params import read_command_line_params  # noqa: E402
from report import OCRResult, format_results_table  # noqa: E402

# Куда сохраняется сравнительная таблица
RESULTS_PATH = os.path.join(EXPERIMENTS_DIR, "ocr_all_results.md")


def main(
    n_train: int | None = 6000,
    n_test: int | None = 1000,
    cell_sizes: Sequence[int] = (28, 14, 7, 4, 2, 1),
) -> list[OCRResult]:
    """Запускает все методы OCR и строит сравнительную таблицу accuracy.

    Args:
        n_train: сколько обучающих изображений взять (None — все).
        n_test: сколько тестовых изображений взять (None — все).
        cell_sizes: размеры клеток перестановки.

    Аргументы задают значения по умолчанию: командная строка их переопределяет.

    Returns:
        Результаты всех методов по всем размерам клеток одним списком.
    """
    # Итоговые значения нужны и для запуска методов, и для заголовка таблицы
    params = read_command_line_params(n_train=n_train, n_test=n_test, cell_sizes=cell_sizes)

    modules = (ocr_knn, ocr_svm, ocr_keras_mlp, ocr_pytorch_mlp, ocr_keras_cnn, ocr_pytorch_cnn)
    results: list[OCRResult] = []
    for module in modules:
        results += module.main(
            n_train=params.n_train, n_test=params.n_test, cell_sizes=params.cell_sizes
        )

    table = format_results_table(results, params.n_train, params.n_test)
    # На экране — отрендеренный markdown, в файле — исходный
    Console().print(Markdown(table))
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(table)

    return results


if __name__ == "__main__":
    main()
