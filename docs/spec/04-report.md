# Печать результатов

Статус: черновик

## Контракт `src/report.py`

```python
from collections.abc import Sequence
from typing import NamedTuple

class OCRResult(NamedTuple):
    method: str
    cell_size: int
    accuracy: float
    train_time: float
    predict_time: float

def print_result(result: OCRResult) -> None: ...

def format_results_table(
    results: Sequence[OCRResult], n_train: int | None, n_test: int | None
) -> str: ...
```

- Печатает одну строку: `method: Keras CNN      , cell_size:  7, num_cells:  16, accuracy: 0.950, train_time: 1.425, predict_time: 0.605`.
- `method` выравнивается по левому краю в поле шириной 15 символов.
- `cell_size` выравнивается до двух символов.
- `num_cells` — число клеток `(28 // cell_size) ** 2`, выравнивается до трёх символов. Вычисляется при печати, в `OCRResult` не хранится.
- `accuracy` и времена — три знака после запятой.
- Названия методов: `KNN`, `SVM`, `Keras MLP`, `Keras CNN`, `PyTorch MLP`, `PyTorch CNN`, `PyTorch CNN2`. Вызывается в `main` скриптов `experiments/ocr_*.py`.
- `main` каждого скрипта возвращает `list[OCRResult]` — по одному элементу на размер клетки, в порядке `--cell-sizes`; в печатаемой строке те же поля и дополнительно `num_cells`.

## Сравнительная таблица

- `format_results_table` возвращает markdown: заголовок `## Сравнительная таблица результатов OCR`, пояснение о перестановке клеток с количеством обучающих и тестовых изображений (`None` выводится как `all`) и таблицу accuracy.
- Строки таблицы — `cell_size`, столбцы — названия методов; порядок тех и других — порядок первого появления в `results`.
- В ячейке — accuracy с тремя знаками после запятой; если результата для пары нет — `—`.

## `experiments/ocr_all.py`

```python
def main(
    n_train: int | None = 6000,
    n_test: int | None = 1000,
    cell_sizes: Sequence[int] = (28, 14, 7, 4, 2, 1),
) -> list[OCRResult]: ...
```

- Аргументы и командная строка работают так же, как в остальных `ocr_*.py` (`03-params.md`); все параметры командной строки действуют на каждый запускаемый скрипт.
- По очереди вызывает `main` из `ocr_knn`, `ocr_svm`, `ocr_keras_mlp`, `ocr_pytorch_mlp`, `ocr_keras_cnn`, `ocr_pytorch_cnn` и возвращает их результаты одним списком.
- Выводит таблицу на экран отрендеренной (`rich.markdown.Markdown`), а не исходным markdown, и сохраняет её в `experiments/ocr_all_results.md` (путь — константа модуля `RESULTS_PATH`; файл перезаписывается).
