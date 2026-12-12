"""
Чтение параметров командной строки для экспериментов (docs/spec/03-params.md).
"""

import argparse
from collections.abc import Sequence
from typing import NamedTuple


class Params(NamedTuple):
    """Параметры эксперимента, общие для всех скриптов ocr_*.py."""

    n_train: int | None  # Сколько обучающих изображений взять (None — все 60000)
    n_test: int | None  # Сколько тестовых изображений взять (None — все 10000)
    cell_sizes: list[int]  # Размеры клеток для перестановки изображения
    seed: int  # Seed перестановки и обучения
    show_incorrect: bool  # Показывать ли картинки неверно распознанных изображений


def _count(value: str) -> int | None:
    """Разбирает размер выборки: целое число или `all` (None — все изображения)."""
    if value.lower() == "all":
        return None
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"ожидалось целое число или 'all', получено {value!r}")
    if n <= 0:
        raise argparse.ArgumentTypeError(f"размер выборки должен быть > 0, получено {n}")
    return n


def read_command_line_params(
    argv: Sequence[str] | None = None,
    *,
    n_train: int | None = 6000,
    n_test: int | None = 1000,
    cell_sizes: Sequence[int] = (28, 14, 7, 4, 2, 1),
    seed: int = 0,
    show_incorrect: bool = False,
) -> Params:
    """Читает параметры эксперимента из командной строки.

    Именованные аргументы функции задают значения по умолчанию (у разных
    скриптов они различаются); командная строка их переопределяет.

    Args:
        argv: аргументы командной строки без имени программы (None — `sys.argv[1:]`).
        n_train: по умолчанию, сколько обучающих изображений взять (None — все).
        n_test: по умолчанию, сколько тестовых изображений взять (None — все).
        cell_sizes: по умолчанию, размеры клеток перестановки.
        seed: по умолчанию, seed перестановки и обучения.
        show_incorrect: по умолчанию, показывать ли картинки неверно распознанных
            изображений (в командной строке: `--show-incorrect` / `--no-show-incorrect`).

    Returns:
        Params с итоговыми значениями.

    Пример запуска (этот же пример выводит `--help`):

        .venv/bin/python experiments/ocr_keras_mlp.py --cell-sizes 28 14 7  --n-train 6000 --n-test 1000 --seed 0
    """
    example = "Пример запуска:\n\n    .venv/bin/python experiments/ocr_keras_mlp.py --cell-sizes 28 14 7  --n-train 6000 --n-test 1000 --seed 0"
    parser = argparse.ArgumentParser(
        description="Эксперимент OCR на MNIST с перестановкой клеток",
        epilog=example,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-train", type=_count, default=n_train,
        help="число обучающих изображений или 'all' (по умолчанию: %(default)s)",
    )
    parser.add_argument(
        "--n-test", type=_count, default=n_test,
        help="число тестовых изображений или 'all' (по умолчанию: %(default)s)",
    )
    parser.add_argument(
        "--cell-sizes", type=int, nargs="+", default=list(cell_sizes),
        help="размеры клеток через пробел (по умолчанию: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=seed, help="seed (по умолчанию: %(default)s)")
    parser.add_argument(
        "--show-incorrect", action=argparse.BooleanOptionalAction, default=show_incorrect,
        help="показывать картинки неверно распознанных изображений (по умолчанию: %(default)s)",
    )
    args = parser.parse_args(argv)
    return Params(args.n_train, args.n_test, args.cell_sizes, args.seed, args.show_incorrect)
