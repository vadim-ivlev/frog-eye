"""Тесты для src/mnist_data.py (docs/spec/01-data.md)."""

import numpy as np

from mnist_data import prepare_data
from permutation import make_permutation, unpermute


def test_shapes_and_dtype():
    x_train, y_train, x_test, y_test = prepare_data(7, 0, 50, 20)
    assert x_train.shape == (50, 28, 28) and x_test.shape == (20, 28, 28)
    assert x_train.dtype == np.uint8
    assert y_train.shape == (50,) and y_test.shape == (20,)


def test_cell_size_changes_images():
    whole = prepare_data(28, 0, 10, 10)[0]  # одна клетка: перестановка тождественна
    pixels = prepare_data(1, 0, 10, 10)[0]
    assert not np.array_equal(whole, pixels)


def test_same_permutation_for_both_sets_and_restorable():
    x_train, _, x_test, _ = prepare_data(4, 3, 10, 10)
    plain_train, _, plain_test, _ = prepare_data(28, 3, 10, 10)
    perm = make_permutation(49, 3)
    assert np.array_equal(unpermute(x_train, 4, perm), plain_train)
    assert np.array_equal(unpermute(x_test, 4, perm), plain_test)
