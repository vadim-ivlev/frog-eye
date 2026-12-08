# -*- coding: utf-8 -*-
"""Тесты для src/plotting.py."""

import matplotlib

# Бэкенд без графического интерфейса: окна не открываются, тесты работают
# и на машине без дисплея (например, в CI). Нужно выбрать до импорта pyplot.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from plotting import display_image


@pytest.fixture(autouse=True)
def close_figures():
    """Закрывает все фигуры до и после каждого теста.

    Тесты не влияют друг на друга: plt.gcf() всегда возвращает фигуру,
    созданную в текущем тесте, а память не накапливается.
    """
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def show_calls(monkeypatch):
    """Подменяет plt.show и запоминает фигуру в момент каждого вызова.

    Настоящий plt.show() блокирует выполнение и может закрыть фигуру,
    поэтому проверять результат после него нельзя. Подмена сохраняет
    текущую фигуру, чтобы тест мог её исследовать.

    Returns:
        Список фигур, по одной на каждый вызов plt.show.
    """
    calls = []

    def fake_show(*_args, **_kwargs):
        # Параметры нужны, чтобы подмена принимала те же аргументы, что и plt.show.
        fig = plt.gcf()
        calls.append(fig)

    monkeypatch.setattr(plt, "show", fake_show)
    return calls


def test_display_image_calls_show_once(show_calls):
    """Изображение выводится ровно один раз."""
    display_image(np.zeros((28, 28)), 5)
    assert len(show_calls) == 1


def test_display_image_title_contains_label(show_calls):
    """Заголовок имеет вид «label: <метка>»."""
    display_image(np.zeros((28, 28)), 7)
    ax = show_calls[0].axes[0]
    assert ax.get_title() == "label: 7"


def test_display_image_uses_gray_cmap_and_passes_data(show_calls):
    """Изображение рисуется в градациях серого, данные не искажаются."""
    # Все значения разные, чтобы поймать любую перестановку или потерю пикселей.
    image = np.arange(28 * 28).reshape(28, 28)
    display_image(image, 0)
    ax = show_calls[0].axes[0]
    shown = ax.images[0]
    assert shown.get_cmap().name == "gray"
    np.testing.assert_array_equal(shown.get_array(), image)


def test_display_image_axis_off_and_figure_size(show_calls):
    """На фигуре одна ось без рамки и делений, размер фигуры 2x2 дюйма."""
    display_image(np.zeros((28, 28)), 1)
    fig = show_calls[0]
    assert len(fig.axes) == 1
    assert not fig.axes[0].axison
    assert tuple(fig.get_size_inches()) == (2, 2)
