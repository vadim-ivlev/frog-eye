# -*- coding: utf-8 -*-
"""
Просмотр примеров из набора MNIST: одна картинка и сетка из первых 10 изображений.
"""

import sys
import os
import keras

# Add the src directory to the Python path for custom modules
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
# Set the Keras backend to use PyTorch
os.environ["KERAS_BACKEND"] = "torch"



from plotting import display_image, display_image_grid

# Load MNIST dataset
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()


# Get the third picture (index 2)
display_image(x_train[2], y_train[2])

display_image_grid(x_train, y_train, num_images=10, rows=3, cols=4)