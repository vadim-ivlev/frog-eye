# -*- coding: utf-8 -*-
"""
Единая настройка Keras: бэкенд PyTorch.

Keras читает переменную окружения `KERAS_BACKEND` при импорте, поэтому её
нужно задать до `import keras`. Чтобы не помнить про порядок импортов,
получайте Keras через `import_keras()`.
"""

import os

BACKEND = "torch"


def import_keras():
    """Задаёт бэкенд Keras и возвращает модуль `keras`.

    Если `KERAS_BACKEND` уже задана в окружении (например, в оболочке),
    её значение не перезаписывается. Если `keras` уже импортирован,
    бэкенд изменить нельзя, и функция выбросит `RuntimeError`, когда он
    отличается от `BACKEND`.

    Returns:
        Модуль `keras` с бэкендом PyTorch.
    """
    os.environ.setdefault("KERAS_BACKEND", BACKEND)
    import keras

    if keras.config.backend() != BACKEND:
        raise RuntimeError(
            f"Ожидался бэкенд Keras '{BACKEND}', а используется "
            f"'{keras.config.backend()}'. Задайте KERAS_BACKEND={BACKEND} "
            "до первого импорта keras."
        )
    return keras
