# Параметры командной строки

Статус: черновик

## Контракт `src/params.py`

```python
from collections.abc import Sequence
from typing import NamedTuple

class Params(NamedTuple):
    n_train: int | None
    n_test: int | None
    cell_sizes: list[int]
    seed: int
    show_incorrect: bool

def read_command_line_params(
    argv: Sequence[str] | None = None,
    *,
    n_train: int | None = 6000,
    n_test: int | None = 1000,
    cell_sizes: Sequence[int] = (28, 14, 7, 4, 2, 1),
    seed: int = 0,
    show_incorrect: bool = False,
) -> Params: ...
```

- Читает через `argparse`: `--n-train`, `--n-test` (целое > 0 или `all` = `None`), `--cell-sizes` (список), `--seed`, `--show-incorrect` / `--no-show-incorrect` (показ картинок неверно распознанных изображений).
- Именованные аргументы функции — значения по умолчанию скрипта; командная строка их переопределяет.
- Пример запуска приводится в докстринге функции и в конце справки `--help`.
- Вызывается в `main` скриптов `experiments/ocr_*.py`. Остальные константы (`K`, `C`, `GAMMA`, `EPOCHS`, `BATCH_SIZE`, `OUTPUT_DIR`) остаются локальными переменными `main`.

## `main` в `experiments/ocr_*.py`

```python
def main(
    n_train: int | None = 6000,
    n_test: int | None = 1000,
    cell_sizes: Sequence[int] = (28, 14, 7, 4, 2, 1),
) -> list[OCRResult]: ...
```

- Аргументы передаются в `read_command_line_params` как значения по умолчанию: `--n-train`, `--n-test`, `--cell-sizes` в командной строке их переопределяют.
