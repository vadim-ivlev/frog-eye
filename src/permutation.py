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
    """Проверяет аргументы permute/unpermute и приводит их к массивам NumPy.

    Общая проверка для обеих функций: ошибка во входных данных
    обнаруживается до перестановки, с понятным сообщением, а не падает
    позже внутри reshape или индексации.

    Returns:
        (images, perm) как np.ndarray. images не копируется: np.asarray
        возвращает исходный массив, если он уже ndarray.

    Raises:
        ValueError: недопустимый cell_size, форма images или perm.
    """
    # Списки и другие array-like превращаются в ndarray, чтобы дальше
    # можно было обращаться к .ndim и .shape. Копия не создаётся.
    images = np.asarray(images)

    # cell_size должен быть именно целым числом. Проверка `in` сама по себе
    # не годится: 2.0 == 2 и True == 1, поэтому `2.0 in (1, 2, ...)` истинно,
    # а 2.0 затем ломает reshape. bool — подкласс int, его отсекаем отдельно.
    # np.integer нужен, чтобы принимать, например, np.int64 из массивов.
    is_int = isinstance(cell_size, (int, np.integer)) and not isinstance(cell_size, bool)
    # Допустимы только делители 28: иначе изображение не делится на клетки нацело.
    if not is_int or cell_size not in ALLOWED_CELL_SIZES:
        raise ValueError(
            f"cell_size должен быть одним из {ALLOWED_CELL_SIZES}, получено {cell_size}"
        )

    # Одно изображение (28, 28) или батч (N, 28, 28). ndim отсекает
    # (N, 784) и (N, 28, 28, 1); shape[-2:] — размер самого изображения.
    if images.ndim not in (2, 3) or images.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"ожидается форма (28, 28) или (N, 28, 28), получено {images.shape}"
        )

    # Сетка g × g клеток, g = 28 // cell_size; perm задаёт порядок всех g² клеток.
    n_cells = (IMAGE_SIZE // cell_size) ** 2
    perm = np.asarray(perm)

    # perm — плоский список номеров клеток, ровно по одному на клетку.
    if perm.ndim != 1 or perm.shape[0] != n_cells:
        raise ValueError(
            f"perm должен быть одномерным длины {n_cells}, получена форма {perm.shape}"
        )

    # Номера клеток используются как индексы массива, поэтому только целые:
    # [0.0, 1.0, ...] отклоняется, а не приводится молча.
    if not np.issubdtype(perm.dtype, np.integer):
        raise ValueError(f"perm должен содержать целые числа, получен {perm.dtype}")

    # Перестановка: каждое число 0..n_cells-1 встречается ровно один раз.
    # Отсортированная perm должна совпасть с 0, 1, ..., n_cells-1; так ловятся
    # и повторы ([0, 1, 2, 2]), и выход за диапазон ([0, 1, 2, 4]), и
    # отрицательные индексы. Без этой проверки повтор дал бы изображение
    # с дублированными клетками, а unpermute не смог бы его восстановить.
    if not np.array_equal(np.sort(perm), np.arange(n_cells)):
        raise ValueError(f"perm не является перестановкой 0..{n_cells - 1}")

    return images, perm


def _gather(images: np.ndarray, cell_size: int, order: np.ndarray) -> np.ndarray:
    """Собирает изображения из клеток в порядке order: out_cell[i] = in_cell[order[i]].

    Общее ядро permute и unpermute: permute передаёт perm, unpermute —
    обратную перестановку argsort(perm). Аргументы уже проверены в
    _validate, поэтому здесь проверок нет.

    Работает без циклов Python: изображение раскладывается на клетки
    через reshape/transpose, клетки переставляются одной индексацией
    NumPy, затем собираются обратно теми же операциями в обратном порядке.

    Ниже c = cell_size, g = 28 // c (клеток по стороне), N — размер батча.

    Returns:
        Новый массив той же формы и dtype, что и images.
    """
    # Одиночное изображение (28, 28) временно превращаем в батч (1, 28, 28),
    # чтобы дальше работал один код для обоих случаев.
    single = images.ndim == 2
    batch = images[None] if single else images
    n = batch.shape[0]
    g = IMAGE_SIZE // cell_size

    # Разбиение на клетки. Номер строки пикселя y = gy * c + cy, где gy —
    # строка клетки в сетке, cy — строка внутри клетки; так же для x.
    # reshape (N, 28, 28) -> (N, g, c, g, c) раскладывает оси как (N, gy, cy, gx, cx).
    # transpose(0, 1, 3, 2, 4) ставит оси сетки рядом: (N, gy, gx, cy, cx),
    # то есть (N, g, g, c, c) — сетка клеток, каждая клетка c × c.
    cells = batch.reshape(n, g, cell_size, g, cell_size).transpose(0, 1, 3, 2, 4)
    # Склеиваем gy и gx в один номер клетки k = gy * g + gx — это и есть
    # построчная нумерация из spec: (N, g * g, c, c).
    cells = cells.reshape(n, g * g, cell_size, cell_size)

    # Сама перестановка: на позицию i каждого изображения встаёт клетка order[i].
    # Одна order применяется ко всему батчу (ось 0 берётся целиком).
    # Расширенная индексация всегда возвращает копию: вход не изменяется.
    out = cells[:, order]

    # Сборка обратно — те же шаги в обратном порядке:
    # (N, g * g, c, c) -> (N, gy, gx, cy, cx) -> transpose -> (N, gy, cy, gx, cx)
    # -> reshape -> (N, 28, 28). transpose(0, 1, 3, 2, 4) обратна сама себе,
    # так как лишь меняет местами оси 2 и 3.
    out = out.reshape(n, g, g, cell_size, cell_size).transpose(0, 1, 3, 2, 4)
    out = out.reshape(n, IMAGE_SIZE, IMAGE_SIZE)

    # Возвращаем ту же форму, что пришла: убираем добавленную ось батча.
    return out[0] if single else out
