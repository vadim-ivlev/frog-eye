# 002. Перестановка клеток изображения

Статус: done

## Цель

Реализовать функции `permute`, `unpermute` и `make_permutation` из `docs/spec/02-permutation.md`. Они переставляют квадратные клетки изображений MNIST и восстанавливают исходный порядок.

## Зависимости

- Spec: `docs/spec/02-permutation.md`, `docs/spec/01-data.md` (изображения 28×28)
- Иллюстрация: `docs/permutation.png`
- Предыдущие задачи: 001

## Семантика (по `docs/permutation.png`)

- Изображение 28×28 делится на клетки `cell_size × cell_size`. Получается сетка `g × g`, где `g = 28 // cell_size` и `n_cells = g²`.
- Клетки нумеруются построчно (row-major), слева направо и сверху вниз, начиная с 0.
- `perm` содержит `n_cells` чисел и является перестановкой `0..n_cells-1`.
- `perm[i]` — номер исходной клетки, которая попадает на позицию `i` результата (gather): `out_cell[i] = in_cell[perm[i]]`.
- Пример с картинки: `cell_size = 14`, `perm = [1, 3, 0, 2]`. Исходная сетка `[[0, 1], [2, 3]]` превращается в `[[1, 3], [0, 2]]`.
- `unpermute` выполняет обратную операцию: `out_cell[perm[i]] = in_cell[i]`. Это эквивалентно `permute` с `argsort(perm)`.

## Что сделать

- Закрыть открытый вопрос spec «Формат и тип `perm`»:
  - оформить ADR `docs/decisions/0003-permutation-format.md`: тип (`np.ndarray` целых чисел, 1-D, длины `n_cells`), семантика gather, нумерация row-major;
  - внести решение в `docs/spec/02-permutation.md`, указать формы входа и выхода и убрать вопрос из «Открытых вопросов».
- Зафиксировать в spec форму входа:
  - `images` — массив `(N, 28, 28)`; допускается одно изображение `(28, 28)`;
  - результат имеет ту же форму и тот же `dtype`, вход не изменяется.
- Создать `src/permutation.py`:
  - `make_permutation(n_cells, seed)` — через `np.random.default_rng(seed).permutation(n_cells)`. Одинаковый seed даёт одинаковую перестановку;
  - `permute(images, cell_size, perm)` — векторизованно на NumPy (reshape/transpose), без циклов Python по изображениям;
  - `unpermute(images, cell_size, perm)` — обратная операция;
  - проверка входов с понятным `ValueError`: `cell_size` не из `{1, 2, 4, 7, 14, 28}`; длина `perm` не равна `n_cells`; `perm` не является перестановкой; сторона изображения не 28 или изображение не квадратное.
- Создать `tests/test_permutation.py`.

## Критерии приёмки

- [x] Пример с картинки: изображение 28×28, где клетка `k` залита значением `k`. После `permute(img, 14, [1, 3, 0, 2])` сетка значений равна `[[1, 3], [0, 2]]`.
- [x] `unpermute(permute(x, c, p), c, p) == x` для всех `c` из `{1, 2, 4, 7, 14, 28}` и нескольких случайных `p` на батче изображений.
- [x] `permute(unpermute(x, c, p), c, p) == x`.
- [x] Тождественная перестановка `arange(n_cells)` не меняет изображение.
- [x] Одна `perm` применяется ко всем изображениям батча: результат на батче совпадает с поэлементным применением.
- [x] Одиночное изображение `(28, 28)` и батч `(N, 28, 28)` обрабатываются, форма и `dtype` сохраняются, вход не мутирует.
- [x] `make_permutation` детерминирована: один seed даёт одинаковый результат, разные seed — в общем случае разный; результат является перестановкой `0..n_cells-1`.
- [x] Недопустимые `cell_size` и `perm` вызывают `ValueError`.
- [x] ADR 0003 создан, spec обновлён, открытый вопрос закрыт.
- [x] Тесты в `tests/test_permutation.py` проходят: `.venv/bin/python -m pytest tests/test_permutation.py`.
- [x] Запись в `docs/log.md`, статус задачи `done`.

## Заметки по выполнению

- Формат `perm` оформлен в `docs/decisions/0003-permutation-format.md` (gather, row-major, `np.ndarray` целых). Spec `02-permutation.md` дополнен разделами «Формы и типы», «Семантика», «Ошибки»; открытый вопрос закрыт.
- `src/permutation.py`: векторизованная реализация через reshape/transpose и индексацию `cells[:, order]`; `unpermute` использует `argsort(perm)`.
- Дополнительно к плану: `cell_size` должен быть целым (`int` или `np.integer`, не `bool`). Иначе `2.0` проходил бы проверку `in ALLOWED_CELL_SIZES` и падал позже на `reshape`. `perm` из чисел с плавающей точкой отклоняется.
- `tests/test_permutation.py`: 53 теста, весь набор — 57 passed.
