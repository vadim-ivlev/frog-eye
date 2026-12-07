# -*- coding: utf-8 -*-
"""
Просмотр примеров из набора MNIST: одна картинка и сетка из первых 10 изображений.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
import keras


import matplotlib.pyplot as plt

# Load MNIST dataset
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Display the image
def display_image(image,label):
    plt.figure(figsize=(2, 2))
    plt.imshow(image, cmap='gray')
    plt.title(f"label: {label}")
    plt.axis('off')
    plt.show()

# Display a grid of images with their labels
def display_image_grid(images, labels, num_images=10, rows=3, cols=4):
    fig, axes = plt.subplots(rows, cols, figsize=(8,6))
    axes = axes.ravel()
    for i in range(num_images):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(f"{labels[i]}")

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()



# Get the third picture (index 2)
display_image(x_train[2], y_train[2])

display_image_grid(x_train, y_train, num_images=10, rows=3, cols=4)