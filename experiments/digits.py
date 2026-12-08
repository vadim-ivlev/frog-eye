# -*- coding: utf-8 -*-
"""
Наглядная проверка перестановки клеток на MNIST.

Берёт первые 5 изображений обучающего набора, переставляет их клетки
одной и той же перестановкой и показывает сетку 5 × 2:
слева исходные изображения, справа переставленные.
"""

import os
import sys

import numpy as np

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from keras_setup import import_keras  # noqa: E402
from permutation import make_permutation, permute  # noqa: E402
from plotting import display_image_grid  # noqa: E402

keras = import_keras()

CELL_SIZE = 1  # Размер клетки: одно из 1, 2, 4, 7, 14, 28
SEED = 0        # Seed перестановки: эксперимент воспроизводим
N_IMAGES = 5    # Сколько изображений показать

# Загружаем набор данных MNIST (тестовая часть здесь не нужна)
(x_train, y_train), _ = keras.datasets.mnist.load_data()

# Задаём перестановку клеток изображения
n_cells = (28 // CELL_SIZE) ** 2
perm = make_permutation(n_cells, SEED)
print(f"number of cells: {n_cells}, permutation: {perm}")

images = x_train[:N_IMAGES]
labels = y_train[:N_IMAGES]
images_permuted = permute(images, CELL_SIZE, perm)

# Сетка заполняется по строкам, поэтому чередуем пары
# (исходное, переставленное): слева исходные, справа переставленные.
pairs = np.stack([images, images_permuted], axis=1).reshape(-1, 28, 28)
pair_labels = np.repeat(labels, 2)

display_image_grid(pairs, pair_labels, num_images=2 * N_IMAGES, rows=N_IMAGES, cols=2)
