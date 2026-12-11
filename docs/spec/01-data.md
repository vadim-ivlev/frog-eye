# Данные

Статус: черновик

- Набор: MNIST (изображения 28×28, 10 классов).
- Источник и способ загрузки: 
- Разбиение train/val/test: TODO (размеры, seed)
- Нормализация и тип данных: TODO
- Где хранятся данные: TODO (не коммитятся, загрузка скриптом)

## Контракт `src/mnist_data.py`

```python
import numpy as np

def prepare_data(
    cell_size: int, seed: int, n_train: int | None, n_test: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...
```

- Загружает MNIST через `keras.datasets.mnist.load_data()` (стандартное разбиение 60000 / 10000), берёт первые `n_train` обучающих и `n_test` тестовых изображений (`None` — все).
- Переставляет клетки обеих выборок одной и той же перестановкой `make_permutation((28 // cell_size) ** 2, seed)` (см. `02-permutation.md`).
- Возвращает `(x_train, y_train, x_test, y_test)`: `x_*` формы `(N, 28, 28)`, `uint8`; `y_*` — метки 0..9. Нормализация и разворачивание в векторы — забота моделей.
- Печатает параметры перестановки и размеры выборок.
