"""
Функции для отображения изображений MNIST.
"""

import matplotlib.pyplot as plt
import numpy as np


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


def show_incorrect_predictions(x_test: np.ndarray, predictions: np.ndarray, y_test: np.ndarray, n_first: int = 10) -> None:
    """Показывает первые n_first неверно классифицированные изображения.

    Args:
        x_test: тестовые изображения (N, 28, 28).
        predictions: предсказанные метки.
        y_test: истинные метки.
        n_first: количество первых неверных предсказаний для отображения.
    """
    
    # Выбираем первые 10 предсказаний ошибочных предсказаний вместе с изображениями
    incorrect_indices = np.where(predictions != y_test)[0][:n_first]
    incorrect_predictions = predictions[incorrect_indices]
    incorrect_images = x_test[incorrect_indices]
    unpermuted_incorrect_images = incorrect_images.reshape(len(incorrect_images), 28, 28)
    for i, (img, pred) in enumerate(zip(incorrect_images, incorrect_predictions)):
        plt.subplot(2, 5, i + 1)
        plt.imshow(img.reshape(28, 28), cmap='gray')
        plt.title(f"Pred: {pred}")
        plt.axis('off')
    plt.show()
