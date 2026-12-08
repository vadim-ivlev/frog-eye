# -*- coding: utf-8 -*-
"""Тесты для src/permutation.py (docs/spec/02-permutation.md)."""

import numpy as np
import pytest

from permutation import ALLOWED_CELL_SIZES, make_permutation, permute, unpermute


def n_cells_for(cell_size):
    return (28 // cell_size) ** 2


def labeled_image(cell_size):
    """Изображение 28×28, где клетка k (построчно) залита значением k."""
    g = 28 // cell_size
    grid = np.arange(g * g).reshape(g, g)
    return np.kron(grid, np.ones((cell_size, cell_size), dtype=int))


def cell_grid(image, cell_size):
    """Значения левого верхнего пикселя каждой клетки."""
    return image[::cell_size, ::cell_size]


@pytest.fixture
def batch():
    return np.random.default_rng(0).random((5, 28, 28)).astype(np.float32)


def test_example_from_picture():
    img = labeled_image(14)
    out = permute(img, 14, [1, 3, 0, 2])
    np.testing.assert_array_equal(cell_grid(out, 14), [[1, 3], [0, 2]])
    np.testing.assert_array_equal(out, np.kron([[1, 3], [0, 2]], np.ones((14, 14), dtype=int)))


@pytest.mark.parametrize("cell_size", ALLOWED_CELL_SIZES)
def test_gather_semantics(cell_size):
    perm = make_permutation(n_cells_for(cell_size), seed=1)
    out = permute(labeled_image(cell_size), cell_size, perm)
    g = 28 // cell_size
    np.testing.assert_array_equal(cell_grid(out, cell_size), perm.reshape(g, g))


@pytest.mark.parametrize("cell_size", ALLOWED_CELL_SIZES)
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_roundtrip(batch, cell_size, seed):
    perm = make_permutation(n_cells_for(cell_size), seed)
    np.testing.assert_array_equal(unpermute(permute(batch, cell_size, perm), cell_size, perm), batch)
    np.testing.assert_array_equal(permute(unpermute(batch, cell_size, perm), cell_size, perm), batch)


@pytest.mark.parametrize("cell_size", ALLOWED_CELL_SIZES)
def test_identity(batch, cell_size):
    perm = np.arange(n_cells_for(cell_size))
    np.testing.assert_array_equal(permute(batch, cell_size, perm), batch)


@pytest.mark.parametrize("cell_size", [2, 7])
def test_same_perm_for_whole_batch(batch, cell_size):
    perm = make_permutation(n_cells_for(cell_size), seed=3)
    out = permute(batch, cell_size, perm)
    for i in range(len(batch)):
        np.testing.assert_array_equal(out[i], permute(batch[i], cell_size, perm))


@pytest.mark.parametrize("func", [permute, unpermute])
def test_shape_dtype_and_no_mutation(batch, func):
    perm = make_permutation(n_cells_for(4), seed=0)
    for x in (batch, batch[0], (batch * 255).astype(np.uint8)):
        before = x.copy()
        out = func(x, 4, perm)
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        np.testing.assert_array_equal(x, before)
        assert not np.shares_memory(out, x)


def test_make_permutation_deterministic():
    a = make_permutation(49, seed=7)
    np.testing.assert_array_equal(a, make_permutation(49, seed=7))
    assert not np.array_equal(a, make_permutation(49, seed=8))
    np.testing.assert_array_equal(np.sort(a), np.arange(49))


@pytest.mark.parametrize("cell_size", [0, 3, 5, 29, 2.0, True])
def test_invalid_cell_size(cell_size):
    # perm корректной длины для «похожего» размера: ошибка должна быть именно из-за cell_size.
    perm = np.arange(n_cells_for(int(cell_size)) if int(cell_size) in ALLOWED_CELL_SIZES else 1)
    with pytest.raises(ValueError, match="cell_size"):
        permute(np.zeros((28, 28)), cell_size, perm)


def test_numpy_int_cell_size_accepted():
    out = permute(labeled_image(14), np.int64(14), [1, 3, 0, 2])
    np.testing.assert_array_equal(cell_grid(out, 14), [[1, 3], [0, 2]])


@pytest.mark.parametrize(
    "perm",
    [[0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 4], [[0, 1], [2, 3]], [0.0, 1.0, 2.0, 3.0]],
)
def test_invalid_perm(perm):
    with pytest.raises(ValueError):
        permute(np.zeros((28, 28)), 14, perm)


@pytest.mark.parametrize("shape", [(27, 27), (28, 27), (2, 28, 27), (28,), (1, 1, 28, 28), (3, 784), (3, 28, 28, 1), (3, 1, 28, 28)])
def test_invalid_image_shape(shape):
    with pytest.raises(ValueError):
        permute(np.zeros(shape), 14, [0, 1, 2, 3])
