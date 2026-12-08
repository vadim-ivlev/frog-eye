# Перестановка клеток

## Контракт

```python
import numpy as np
import numpy.typing as npt

def permute(images: npt.ArrayLike, cell_size: int, perm: npt.ArrayLike) -> np.ndarray: ...
def unpermute(images: npt.ArrayLike, cell_size: int, perm: npt.ArrayLike) -> np.ndarray: ...
def make_permutation(n_cells: int, seed: int | None) -> npt.NDArray[np.int64]: ...
```

- `permute`: делит изображение на клетки `cell_size × cell_size` и переставляет их согласно `perm`.
- `unpermute`: обратная операция.
- `make_permutation`: детерминированная генерация перестановки (`np.random.default_rng(seed).permutation(n_cells)`).
- Аннотации следуют ADR 0004; формы и допустимые значения описаны ниже и проверяются во время выполнения.

## Формы и типы

- `images` — массив `(N, 28, 28)` или одно изображение `(28, 28)` (как `x_train` из `keras.datasets.mnist`). Ось -2 — строки (y), ось -1 — столбцы (x). Принимается всё, что приводится через `np.asarray`. `dtype` любой, значения пикселей не проверяются.
- Не принимаются развёрнутые векторы `(N, 784)` и изображения с осью каналов `(N, 28, 28, 1)` / `(N, 1, 28, 28)`: их приводят к `(N, 28, 28)` до вызова.
- Результат имеет ту же форму и тот же `dtype`. Вход не изменяется.
- `perm` — одномерный массив целых чисел длины `n_cells = (28 // cell_size) ** 2`, перестановка `0..n_cells-1` (ADR 0003).

## Семантика (см. `docs/permutation.png`)

- Клетки нумеруются построчно (row-major): слева направо, сверху вниз, начиная с 0.
- `permute`: `out_cell[i] = in_cell[perm[i]]`. Пример: `cell_size = 14`, `perm = [1, 3, 0, 2]`, сетка `[[0, 1], [2, 3]]` превращается в `[[1, 3], [0, 2]]`.
- `unpermute`: `out_cell[perm[i]] = in_cell[i]`, то есть `permute` с `argsort(perm)`.

## Инварианты

- `unpermute(permute(x, c, p), c, p) == x` для любых допустимых входов.
- Одна и та же `perm` применяется ко всем изображениям набора.
- допустимые размеры клетки: 1, 2, 4, 7, 14, 28

## Ошибки

- `ValueError`, если `cell_size` не из допустимых, изображение не 28×28, `perm` не той длины или не является перестановкой.
