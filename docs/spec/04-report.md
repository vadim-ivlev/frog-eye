# Печать результатов

Статус: черновик

## Контракт `src/report.py`

```python
from typing import NamedTuple

class OCRResult(NamedTuple):
    method: str
    cell_size: int
    accuracy: float
    train_time: float
    predict_time: float

def print_result(result: OCRResult) -> None: ...
```

- Печатает одну строку: `method: Keras CNN      , cell_size:  7, num_cells:  16, accuracy: 0.950, train_time: 1.425, predict_time: 0.605`.
- `method` выравнивается по левому краю в поле шириной 15 символов.
- `cell_size` выравнивается до двух символов.
- `num_cells` — число клеток `(28 // cell_size) ** 2`, выравнивается до трёх символов. Вычисляется при печати, в `OCRResult` не хранится.
- `accuracy` и времена — три знака после запятой.
- Названия методов: `KNN`, `SVM`, `Keras MLP`, `Keras CNN`, `PyTorch MLP`, `PyTorch CNN`, `PyTorch CNN2`. Вызывается в `main` скриптов `experiments/ocr_*.py`.
- `main` каждого скрипта возвращает `list[OCRResult]` — по одному элементу на размер клетки, в порядке `--cell-sizes`; в печатаемой строке те же поля и дополнительно `num_cells`.
