# -*- coding: utf-8 -*-
"""
Наглядная проверка перестановки клеток на MNIST.

Берёт N_IMAGES первых  изображений обучающего набора, переставляет их клетки
одной и той же перестановкой, восстанавливает исходный порядок
и показывает сетку N_IMAGES × 3: в каждой строке исходное, переставленное
и восстановленное изображение.
"""

import os
import sys

import numpy as np

# Добавляем каталог src в путь поиска модулей
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from keras_setup import import_keras  # noqa: E402
from permutation import make_permutation, permute, unpermute  # noqa: E402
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
images_restored = unpermute(images_permuted, CELL_SIZE, perm)

print(f"restored == original: {np.array_equal(images_restored, images)}")

# Сетка заполняется по строкам, поэтому чередуем тройки
# (исходное, переставленное, восстановленное): по одной тройке в строке.
triples = np.stack([images, images_permuted, images_restored], axis=1).reshape(-1, 28, 28)
triple_labels = np.repeat(labels, 3)

display_image_grid(triples, triple_labels, num_images=3 * N_IMAGES, rows=N_IMAGES, cols=3)
