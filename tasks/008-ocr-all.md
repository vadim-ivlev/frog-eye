# 008 - OCR using several methods

Статус: done

## Цель
Сравнить результаты OCR на MNIST с использованием нескольких алгоритмов машинного обучения.

## Зависимости

- Spec: `docs/spec/03-params.md`, `docs/spec/04-report.md`
- Предыдущие задачи: 003, 004, 005, 005a, 006, 007

## Что нужно сделать
- Создать файл experiments/ocr_all.py, который будет обучать и оценивать несколько моделей OCR на MNIST и сравнивать их результаты.
- функция main в experiments/ocr_all.py должна запустить функции main из модулей 
experiments/ocr_knn.py,
experiments/ocr_svm.py,
experiments/ocr_keras_mlp.py, 
experiments/ocr_pytorch_mlp.py
experiments/ocr_keras_cnn.py, 
experiments/ocr_pytorch_cnn.py,


Функция main в experiments/ocr_all.py должна:
- Вызывать функции main из модулей experiments/ocr_knn.py, experiments/ocr_svm.py, experiments/ocr_keras_mlp.py, experiments/ocr_pytorch_mlp.py, experiments/ocr_keras_cnn.py и experiments/ocr_pytorch_cnn.py.
- Собирать результаты в единый список OCRResult.
- Возвращать список OCRResult.
- Выводить результаты в виде заголовка с указанием, что представлена сравнительная таблица результатов OCR.
    с указанием n_train и n_test.
    Таблица имеет строки соответстующие размеру ячеек cell_size, и столбцами соответствующими названиям моделей.
    В ячейках таблицы должны быть указаны accuracy моделей для соответствующих размеров ячеек.

Таблицу показать на экране и сохранить в файл markdown experiments/ocr_all_results.md


## Заметки по выполнению

- Форматирование таблицы вынесено в `format_results_table` (`src/report.py`, spec `04-report.md`), тесты `tests/test_report.py` и `tests/test_ocr_all.py`.
- `experiments/ocr_pytorch_cnn2.py` в сравнение не входит: его нет в списке задачи.
- Запуск на 6000/1000, seed 0: `experiments/ocr_all_results.md`.
