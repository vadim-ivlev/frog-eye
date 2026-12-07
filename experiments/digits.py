# -*- coding: utf-8 -*-
"""
Просмотр примеров из набора MNIST: одна картинка и сетка из первых 10 изображений.
"""

import sys
import os

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# Бэкенд Keras нужно задать до импорта keras
os.environ["KERAS_BACKEND"] = "torch"
import keras

# from keras_setup import import_keras
# keras = import_keras()

from plotting import display_image, display_image_grid

# Загружаем набор данных MNIST 
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()


# Показываем третье изображение из обучающего набора (индекс 2)
display_image(x_train[2], y_train[2])

# Показываем сетку из первых 10 изображений обучающего набора
display_image_grid(x_train, y_train, num_images=10, rows=3, cols=4)