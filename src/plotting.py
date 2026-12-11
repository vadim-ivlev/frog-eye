"""
Функции для отображения изображений MNIST.
"""

import base64
import html
import io
import tempfile
import webbrowser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from permutation import make_permutation, unpermute


def display_image(image, label):
    """Показывает одно изображение в градациях серого с меткой в заголовке.

    Args:
        image: двумерный массив (например, 28x28) со значениями пикселей.
        label: метка класса (цифра), которая выводится в заголовке.
    """
    plt.figure(figsize=(2, 2))
    plt.imshow(image, cmap='gray')
    plt.title(f"label: {label}")
    plt.axis('off')
    plt.show()


def display_image_grid(images, labels, num_images=10, rows=3, cols=4):
    """Показывает сетку изображений в градациях серого с метками в заголовках.

    Изображения берутся с начала последовательности и заполняют сетку по строкам
    слева направо, сверху вниз. Оси всех ячеек отключены, в том числе пустых.

    Args:
        images: последовательность двумерных массивов; нужны первые `num_images`.
        labels: последовательность меток, соответствующая `images`.
        num_images: сколько изображений показать. Не должно превышать `rows * cols`.
        rows: число строк в сетке.
        cols: число столбцов в сетке.
    """
    _, axes = plt.subplots(rows, cols, figsize=(8, 6))
    axes = axes.ravel()
    for i in range(num_images):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(f"{labels[i]}")

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def show_incorrect_predictions(
    x_test: npt.ArrayLike,
    predictions: npt.ArrayLike,
    y_test: npt.ArrayLike,
    n_first: int = 10,
    cell_size: int = 28,
    seed: int = 0,
) -> None:
    """Показывает первые n_first неверно классифицированные изображения.

    Решётка из n_first строк (меньше, если ошибок меньше). В каждой строке
    четыре ячейки: исходное изображение (после unpermute), переставленное
    изображение (как его видел классификатор), предсказанная и истинная метки.

    Args:
        x_test: тестовые изображения (N, 28, 28) с переставленными клетками.
        predictions: предсказанные метки (N,).
        y_test: истинные метки (N,).
        n_first: сколько первых неверных предсказаний показать.
        cell_size: размер клетки, с которым выполнена перестановка.
        seed: seed перестановки (тот же, что в prepare_data).
    """
    x_test = np.asarray(x_test)
    predictions = np.asarray(predictions)
    y_test = np.asarray(y_test)

    # Индексы первых n_first ошибок
    indices = np.where(predictions != y_test)[0][:n_first]
    if len(indices) == 0:
        print("Неверных предсказаний нет.")
        return

    # Та же перестановка, что в prepare_data, и обратная к ней для исходных изображений
    perm = make_permutation((28 // cell_size) ** 2, seed)
    permuted = x_test[indices]
    original = unpermute(permuted, cell_size, perm)

    # Одна строка на ошибку: исходное, переставленное, предсказание, истинная метка
    n = len(indices)
    # Подписи столбцов решётки (выводятся над первой строкой)
    titles = ["исходное", "переставленное", "предсказание", "истинная метка"]
    # Решётка n строк × 4 столбца; squeeze=False — axes всегда двумерный, даже при n == 1
    fig, axes = plt.subplots(n, 4, figsize=(7, 1.5 * n + 0.5), squeeze=False)
    # row — номер строки решётки, idx — индекс ошибки в исходных массивах
    for row, idx in enumerate(indices):
        # Столбец 0: исходное изображение, столбец 1: переставленное
        axes[row, 0].imshow(original[row], cmap='gray')
        axes[row, 1].imshow(permuted[row], cmap='gray')
        # Столбцы 2 и 3: метки крупным текстом по центру ячейки
        # (предсказание — красным, истинная метка — зелёным)
        for col, label, color in ((2, predictions[idx], "tab:red"), (3, y_test[idx], "tab:green")):
            axes[row, col].text(0.5, 0.5, str(label), ha="center", va="center",
                                fontsize=28, color=color, transform=axes[row, col].transAxes)
    # Убираем деления осей во всех ячейках, рамки оставляем
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    # Подписываем столбцы заголовками верхней строки
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=10)

    # Подгоняем отступы, чтобы заголовки не перекрывались, и показываем фигуру
    plt.tight_layout()
    plt.show()


def _png_data_uri(image: np.ndarray) -> str:
    """Кодирует изображение в градациях серого как data URI с PNG."""
    buf = io.BytesIO()
    plt.imsave(buf, image, cmap='gray', format='png')
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def show_incorrect_predictions_html(
    x_test: npt.ArrayLike,
    predictions: npt.ArrayLike,
    y_test: npt.ArrayLike,
    n_first: int = 10,
    cell_size: int = 28,
    seed: int = 0,
    path: str | Path | None = None,
    open_browser: bool = True,
    title_text: str = "Неверные предсказания",
) -> Path | None:
    """Показывает первые n_first неверно классифицированных изображений в браузере.

    Аналог show_incorrect_predictions: таблица из n_first строк, в каждой
    исходное изображение (после unpermute), переставленное изображение,
    предсказанная и истинная метки. Страница самодостаточна: изображения
    встроены в HTML как PNG в base64.

    Args:
        x_test: тестовые изображения (N, 28, 28) с переставленными клетками.
        predictions: предсказанные метки (N,).
        y_test: истинные метки (N,).
        n_first: сколько первых неверных предсказаний показать.
        cell_size: размер клетки, с которым выполнена перестановка.
        seed: seed перестановки (тот же, что в prepare_data).
        path: куда сохранить HTML; None — временный файл.
        open_browser: открыть ли страницу в браузере по умолчанию.
        title_text: заголовок HTML-страницы.

    Returns:
        Путь к созданному HTML-файлу или None, если неверных предсказаний нет.
    """
    x_test = np.asarray(x_test)
    predictions = np.asarray(predictions)
    y_test = np.asarray(y_test)

    # Индексы первых n_first ошибок
    indices = np.where(predictions != y_test)[0][:n_first]
    if len(indices) == 0:
        print("Неверных предсказаний нет.")
        return None

    # Та же перестановка, что в prepare_data, и обратная к ней
    perm = make_permutation((28 // cell_size) ** 2, seed)
    permuted = x_test[indices]
    original = unpermute(permuted, cell_size, perm)

    # Строки таблицы: номер в тесте, два изображения, предсказание, истинная метка
    rows = []
    for row, idx in enumerate(indices):
        rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td><img src=\"{_png_data_uri(original[row])}\" alt=\"исходное\"></td>"
            f"<td><img src=\"{_png_data_uri(permuted[row])}\" alt=\"переставленное\"></td>"
            f"<td class=\"pred\">{html.escape(str(predictions[idx]))}</td>"
            f"<td class=\"true\">{html.escape(str(y_test[idx]))}</td>"
            "</tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>{title_text}</title>
<style>
  body {{ font-family: sans-serif; margin: 24px; }}
  table {{ border-collapse: collapse; }}
  th, td {{ border: 1px solid #ccc; padding: 6px 14px; text-align: center; }}
  img {{ width: 112px; height: 112px; image-rendering: pixelated; display: block; }}
  .pred, .true {{ font-size: 40px; font-weight: bold; }}
  .pred {{ color: #d62728; }}
  .true {{ color: #2ca02c; }}
</style>
</head>
<body>
<h3>{title_text}</h3>
<h3>(cell_size={cell_size}, seed={seed})</h3>
<table>
<tr><th>№ в тесте</th><th>исходное</th><th>переставленное</th><th>предсказание</th><th>истинная метка</th></tr>
{chr(10).join(rows)}
</table>
</body>
</html>
"""

    if path is None:
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
            f.write(page)
            out = Path(f.name)
    else:
        out = Path(path)
        out.write_text(page, encoding="utf-8")

    if open_browser:
        webbrowser.open(out.resolve().as_uri())
    return out


def save_and_show_incorrect_predictions_html(
    x_test: npt.ArrayLike,
    predictions: npt.ArrayLike,
    y_test: npt.ArrayLike,
    output_dir: str | Path,
    filename: str,
    n_first: int = 10,
    cell_size: int = 28,
    seed: int = 0,
    title_text: str = "Неверные предсказания",
) -> Path | None:
    """Сохраняет HTML-страницу с неверными предсказаниями в каталог и открывает её в браузере.

    Обёртка над show_incorrect_predictions_html: создаёт каталог output_dir,
    если его нет, и печатает путь к странице.

    Args:
        x_test: тестовые изображения (N, 28, 28) с переставленными клетками.
        predictions: предсказанные метки (N,).
        y_test: истинные метки (N,).
        output_dir: каталог для страницы (создаётся при необходимости).
        filename: имя HTML-файла внутри output_dir.
        n_first: сколько первых неверных предсказаний показать.
        cell_size: размер клетки, с которым выполнена перестановка.
        seed: seed перестановки (тот же, что в prepare_data).
        title_text: заголовок HTML-страницы.

    Returns:
        Путь к созданному файлу или None, если неверных предсказаний нет.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = show_incorrect_predictions_html(
        x_test, predictions, y_test,
        n_first=n_first, cell_size=cell_size, seed=seed, path=output_dir / filename,
        title_text=title_text,
    )
    if html_path is not None:
        print(f"Страница с ошибками: {html_path}")
    return html_path

