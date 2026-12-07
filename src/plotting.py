# -*- coding: utf-8 -*-
"""
Функции для отображения изображений MNIST.
"""

import matplotlib.pyplot as plt


# Display the image
def display_image(image, label):
    plt.figure(figsize=(2, 2))
    plt.imshow(image, cmap='gray')
    plt.title(f"label: {label}")
    plt.axis('off')
    plt.show()


# Display a grid of images with their labels
def display_image_grid(images, labels, num_images=10, rows=3, cols=4):
    fig, axes = plt.subplots(rows, cols, figsize=(8, 6))
    axes = axes.ravel()
    for i in range(num_images):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(f"{labels[i]}")

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()
