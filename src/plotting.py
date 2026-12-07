# -*- coding: utf-8 -*-
"""
Функции для отображения изображений MNIST.
"""

import matplotlib.pyplot as plt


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
