# -*- coding: utf-8 -*-
"""
    
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
import torch, keras

print("MPS available:", torch.backends.mps.is_available())    



# import tensorflow as tf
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


# Get the third picture (index 2)
third_image = x_train[2]
third_label = y_train[2]


display_image(third_image,third_label)

# Plot the first 10 images
fig, axes = plt.subplots(3, 4, figsize=(8,6))
axes = axes.ravel()


for i in range(10):
    axes[i].imshow(x_train[i], cmap='gray')
    axes[i].set_title(f"{y_train[i]}")
    axes[i].axis('off')

plt.tight_layout()
plt.show()