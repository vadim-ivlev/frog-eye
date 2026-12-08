# -*- coding: utf-8 -*-
"""Перестановка клеток изображений (docs/spec/02-permutation.md, ADR 0003).

Изображение 28×28 делится на клетки cell_size × cell_size, нумерованные
построчно. permute ставит на позицию i клетку perm[i] (gather),
unpermute выполняет обратную операцию.
"""

import numpy as np
import numpy.typing as npt

IMAGE_SIZE = 28
ALLOWED_CELL_SIZES = (1, 2, 4, 7, 14, 28)


def make_permutation(n_cells: int, seed: int | None) -> npt.NDArray[np.int64]:
    """Детерминированная перестановка чисел 0..n_cells-1."""
    if n_cells < 1:
        raise ValueError(f"n_cells должно быть положительным, получено {n_cells}")
    return np.random.default_rng(seed).permutation(n_cells)


def permute(images: npt.ArrayLike, cell_size: int, perm: npt.ArrayLike) -> np.ndarray:
    """Переставляет клетки изображений: out_cell[i] = in_cell[perm[i]].

    Args:
        images: одно изображение формы (28, 28) или батч формы (N, 28, 28),
            например ``x_train`` из ``keras.datasets.mnist.load_data()``.
            Ось -2 — строки (y, сверху вниз), ось -1 — столбцы (x, слева
            направо). Подходит любой массив NumPy или объект, приводимый
            к нему (список списков); dtype любой (uint8 0..255, float32
            0..1 и т. п.), значения пикселей не меняются и не проверяются.
            Не принимаются: развёрнутые векторы (N, 784), изображения
            с осью каналов (N, 28, 28, 1) или (N, 1, 28, 28) — их нужно
            предварительно привести к (N, 28, 28), например через
            ``reshape(-1, 28, 28)`` или ``squeeze``.
        cell_size: сторона клетки, одно из 1, 2, 4, 7, 14, 28.
        perm: перестановка 0..n_cells-1, n_cells = (28 // cell_size) ** 2;
            клетки нумеруются построчно. Одна perm применяется ко всем
            изображениям батча.

    Returns:
        Новый массив той же формы и dtype, что и images; вход не изменяется.

    Raises:
        ValueError: недопустимая форма images, cell_size или perm.
    """
    images, perm = _validate(images, cell_size, perm)
    return _gather(images, cell_size, perm)


def unpermute(images: npt.ArrayLike, cell_size: int, perm: npt.ArrayLike) -> np.ndarray:
    """Обратная к permute операция: out_cell[perm[i]] = in_cell[i].

    unpermute(permute(x, c, p), c, p) == x.

    Args:
        images: изображения, полученные из permute с теми же cell_size и
            perm: форма (28, 28) или (N, 28, 28), требования те же, что
            у permute (оси (y, x), любой dtype, без оси каналов и без
            развёрнутых векторов (N, 784)).
        cell_size: тот же размер клетки, что при вызове permute.
        perm: та же перестановка, что при вызове permute (не обратная).

    Returns:
        Новый массив той же формы и dtype, что и images; вход не изменяется.

    Raises:
        ValueError: недопустимая форма images, cell_size или perm.
    """
    images, perm = _validate(images, cell_size, perm)
    return _gather(images, cell_size, np.argsort(perm))


def _validate(
    images: npt.ArrayLike, cell_size: int, perm: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    images = np.asarray(images)
    is_int = isinstance(cell_size, (int, np.integer)) and not isinstance(cell_size, bool)
    if not is_int or cell_size not in ALLOWED_CELL_SIZES:
        raise ValueError(
            f"cell_size должен быть одним из {ALLOWED_CELL_SIZES}, получено {cell_size}"
        )
    if images.ndim not in (2, 3) or images.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"ожидается форма (28, 28) или (N, 28, 28), получено {images.shape}"
        )
    n_cells = (IMAGE_SIZE // cell_size) ** 2
    perm = np.asarray(perm)
    if perm.ndim != 1 or perm.shape[0] != n_cells:
        raise ValueError(
            f"perm должен быть одномерным длины {n_cells}, получена форма {perm.shape}"
        )
    if not np.issubdtype(perm.dtype, np.integer):
        raise ValueError(f"perm должен содержать целые числа, получен {perm.dtype}")
    if not np.array_equal(np.sort(perm), np.arange(n_cells)):
        raise ValueError(f"perm не является перестановкой 0..{n_cells - 1}")
    return images, perm


def _gather(images: np.ndarray, cell_size: int, order: np.ndarray) -> np.ndarray:
    single = images.ndim == 2
    batch = images[None] if single else images
    n = batch.shape[0]
    g = IMAGE_SIZE // cell_size
    # (N, g, c, g, c) -> (N, g, g, c, c) -> (N, g*g, c, c): клетки построчно.
    cells = batch.reshape(n, g, cell_size, g, cell_size).transpose(0, 1, 3, 2, 4)
    cells = cells.reshape(n, g * g, cell_size, cell_size)
    # Расширенная индексация возвращает копию: вход не изменяется.
    out = cells[:, order]
    out = out.reshape(n, g, g, cell_size, cell_size).transpose(0, 1, 3, 2, 4)
    out = out.reshape(n, IMAGE_SIZE, IMAGE_SIZE)
    return out[0] if single else out
