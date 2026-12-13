# Журнал

Новые записи добавляйте сверху.

## 2026-12-13

- Документы приведены к коду, чтобы проект пересобирался с нуля. Добавлены задачи-вставки `002a` (общие модули `src/` и `experiments/digits.py`), `005a` (Keras MLP), `006a` (PyTorch CNN2) и spec `docs/spec/05-plotting.md`. Раньше эти модули и скрипты не создавала ни одна задача, хотя задачи 003–008 на них опираются. У задач 007 и 008 появился раздел «Зависимости». Обновлены раздел «Состояние проекта» в `CLAUDE.md` и последствия ADR 0002. `experiments/digits.py` теперь показывает сетку 10 × 3: исходное, переставленное и восстановленное изображение (запись от 2026-12-08 описывает прежнюю версию 5 × 2).
- README обновлён по результатам `ocr_all.py --n-train 18000 --n-test 3000` (seed 0): KNN 0.936 и SVM 0.963 не меняются, MLP 0.925–0.936, CNN при cell_size 28 → 1: Keras 0.967 → 0.884, PyTorch 0.971 → 0.897. При клетке 4 и меньше обе CNN уступают MLP. Добавлена таблица потерь PyTorch CNN в зависимости от объёма данных: 6000 → −0.093, 18000 → −0.074, 60000 → −0.033.
- README переписан для неподготовленного читателя: идея эксперимента, описание алгоритмов, таблица результатов `ocr_all.py` (6000/1000, seed 0; перезапуск дал те же числа) и выводы. KNN и SVM инвариантны к перестановке пикселей точно, MLP — с точностью до шума обучения, а CNN теряет преимущество локальности. Добавлена иллюстрация `docs/permuted_digits.png` (первые 4 цифры обучающего набора, перестановка с seed 0 при каждом размере клетки).
- `main` всех `ocr_*.py` принимает `n_train`, `n_test`, `cell_sizes` как значения по умолчанию; командная строка их переопределяет.
- Задача 008 выполнена: `experiments/ocr_all.py` запускает шесть методов и сохраняет таблицу accuracy в `experiments/ocr_all_results.md`. На 6000/1000, seed 0, при cell_size 28 → 1: KNN (0.913) и SVM (0.950) не меняются, MLP колеблются в пределах 0.898–0.913, точность CNN падает (Keras 0.954 → 0.842, PyTorch 0.946 → 0.853) и при мелких клетках становится ниже, чем у SVM и MLP.
- `experiments/ocr_keras_cnn.py`: те же правки, что в `ocr_keras_mlp.py` (без метрики `accuracy`, `predict` с `batch_size=1000`). Accuracy не изменилась. На 6000/1000: train_time 3.0–5.0 → 2.3–4.8 с, predict_time 0.06–0.11 → 0.03–0.06 с.
- `experiments/ocr_keras_mlp.py`: убрана метрика `accuracy` из `compile`, `predict` вызывается с `batch_size=1000` (как в PyTorch-скриптах), чтобы времена Keras и PyTorch можно было сравнивать. Accuracy не изменилась. На 60000/10000 при cell_size 28: train_time 5.25 → 4.80 с, predict_time 0.280 → 0.022 с (PyTorch MLP: 1.35 / 0.010 с). Основная часть разницы в обучении — накладные расходы `fit`.
- Задача 007 выполнена: `experiments/ocr_pytorch_mlp.py` — MLP на PyTorch (аналог Keras MLP, ADR 0005), 6000/1000 изображений, seed 0: accuracy 0.898–0.908 при всех cell_size (Keras MLP: 0.903–0.913). Как и у KNN/SVM, перестановка клеток на MLP почти не влияет.
- `experiments/ocr_pytorch_cnn2.py`: вариант CNN на PyTorch (padding=1, скрытый слой 128 без Dropout, batch 64). Seed 0, accuracy при cell_size 28 / 1: на 6000/1000 — 0.974 / 0.899 (CNN: 0.946 / 0.853), на 60000/10000 — 0.991 / 0.965 (CNN: 0.989 / 0.956).
- Задача 006 выполнена: `experiments/ocr_pytorch_cnn.py` — CNN на PyTorch (ADR 0005), 6000/1000 изображений, seed 0: accuracy 0.946 при cell_size 28, 0.906 при 14 и 0.853 при 1. Как и у Keras CNN, перестановка клеток снижает точность.

## 2026-12-12

- `src/report.py`: `print_result` печатает строку результатов (`method: ..., cell_size: ..., accuracy: ..., train_time: ..., predict_time: ...`), используется во всех `ocr_*.py`. Spec `docs/spec/04-report.md`, тест `tests/test_report.py`. В `read_command_line_params` добавлен `show_incorrect` (`--show-incorrect`): страницы с ошибками теперь строятся только по флагу.
- `src/params.py`: `read_command_line_params` (argparse, результат — `NamedTuple` `Params`) читает `--n-train`, `--n-test`, `--cell-sizes`, `--seed`; подключена в `main` скриптов `ocr_*.py`, константы `main` и параметры функций вместо глобальных переменных. Spec `docs/spec/03-params.md`, тесты `tests/test_params.py`.

## 2026-12-11

- Задача 005 выполнена: `experiments/ocr_keras_cnn.py` — CNN на Keras (бэкенд torch), 6000/1000 изображений: accuracy 0.9540 при cell_size 28 и 0.9190 при 14 (в отличие от KNN/SVM перестановка клеток ухудшает результат свёрточной сети).
- Задача 004 выполнена: `experiments/ocr_svm.py` — SVM (RBF, C=5) на MNIST, accuracy 0.9841 при cell_size 28 и 14 (совпадение закономерно: RBF-ядро инвариантно к перестановке пикселей).
- Задача 003 выполнена: `experiments/ocr_knn.py` — KNN (k=3) на MNIST, accuracy 0.9705 на тестовой выборке (базовая точка для сравнения с переставленными изображениями).

## 2026-12-08

- `experiments/digits.py` исправлен: использует `permute`/`make_permutation` (seed 0) и `import_keras()` (ADR 0002), показывает сетку 5 × 2 «исходное | переставленное».
- ADR 0004: публичные функции в `src/` аннотируются типами, сигнатуры записываются в spec. Аннотирован `src/permutation.py`, сигнатуры добавлены в `docs/spec/02-permutation.md`, правило — в `CLAUDE.md`. `keras_setup.py` и `plotting.py` аннотировать при следующем изменении.
- Задача 002 выполнена: `src/permutation.py` (`permute`, `unpermute`, `make_permutation`), тесты `tests/test_permutation.py`. ADR 0003: `perm` — перестановка в смысле gather (`out_cell[i] = in_cell[perm[i]]`), клетки нумеруются построчно. Spec `02-permutation.md` дополнен, открытый вопрос закрыт.
- ADR 0002: настройка бэкенда Keras вынесена в `src/keras_setup.py` (`import_keras()`). Графические функции `display_image` и `display_image_grid` вынесены в `src/plotting.py`.

## 2026-12-06

- Задача 001 выполнена: окружение (venv + pip, Python 3.14, PyTorch), ADR 0001, `.gitignore`, `pytest.ini`.
- Создан каркас: `docs/spec`, `docs/decisions`, `tasks`, `prompts`, `.claude/commands`.
