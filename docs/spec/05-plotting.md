# Графика

Статус: черновик

## Контракт `src/plotting.py`

```python
from pathlib import Path
import numpy.typing as npt

def display_image(image, label): ...
def display_image_grid(images, labels, num_images=10, rows=3, cols=4): ...

def show_incorrect_predictions(
    x_test: npt.ArrayLike, predictions: npt.ArrayLike, y_test: npt.ArrayLike,
    n_first: int = 10, cell_size: int = 28, seed: int = 0,
) -> None: ...

def show_incorrect_predictions_html(
    x_test: npt.ArrayLike, predictions: npt.ArrayLike, y_test: npt.ArrayLike,
    n_first: int = 10, cell_size: int = 28, seed: int = 0,
    path: str | Path | None = None, open_browser: bool = True,
    title_text: str = "Неверные предсказания",
) -> Path | None: ...

def save_and_show_incorrect_predictions_html(
    x_test: npt.ArrayLike, predictions: npt.ArrayLike, y_test: npt.ArrayLike,
    output_dir: str | Path, filename: str,
    n_first: int = 10, cell_size: int = 28, seed: int = 0,
    title_text: str = "Неверные предсказания",
) -> Path | None: ...
```

`display_image` и `display_image_grid` пока без аннотаций: по ADR 0004 их аннотируют при следующем изменении.

## Простые изображения (matplotlib)

- `display_image`: одна фигура 2×2 дюйма, изображение в градациях серого (`cmap='gray'`), заголовок `label: <метка>`, оси выключены, затем `plt.show()`.
- `display_image_grid`: сетка `rows × cols` (фигура 8×6 дюймов), первые `num_images` изображений заполняют её по строкам, заголовок ячейки — метка. Оси выключены во всех ячейках, включая пустые. `num_images` не больше `rows * cols`.

## Неверные предсказания

- Берутся первые `n_first` индексов, где `predictions != y_test`. Если ошибок нет, печатается `Неверных предсказаний нет.` и функция ничего не рисует (HTML-варианты возвращают `None`).
- `x_test` — тестовые изображения `(N, 28, 28)` с уже переставленными клетками. Исходный вид восстанавливается через `unpermute` с `make_permutation((28 // cell_size) ** 2, seed)`, то есть той же перестановкой, что в `prepare_data` (`01-data.md`).
- `show_incorrect_predictions`: matplotlib, по строке на ошибку, четыре столбца: «исходное», «переставленное», «предсказание» (красным), «истинная метка» (зелёным).
- `show_incorrect_predictions_html`: самодостаточная HTML-страница (`lang="ru"`, изображения встроены как PNG в base64, отображаются 112×112 с `image-rendering: pixelated`). Столбцы: «№ в тесте», «исходное», «переставленное», «предсказание», «истинная метка». В заголовке страницы `title_text` и строка `(cell_size=…, seed=…)`. `path=None` — временный файл. При `open_browser=True` страница открывается в браузере по умолчанию. Возвращает путь к файлу.
- `save_and_show_incorrect_predictions_html`: создаёт `output_dir` при необходимости, сохраняет страницу в `output_dir / filename`, печатает `Страница с ошибками: <путь>` и возвращает путь.
- В скриптах `experiments/ocr_*.py` страницы строятся только с флагом `--show-incorrect` (`03-params.md`) и сохраняются в `experiments/output/` (каталог в `.gitignore`).
