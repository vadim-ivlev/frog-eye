from report import OCRResult, format_results_table, print_result


def test_print_result(capsys):
    print_result(OCRResult("Keras CNN", 7, 0.95, 1.425, 0.6045))
    assert capsys.readouterr().out == (
        "method: Keras CNN      , cell_size:  7, num_cells:  16, accuracy: 0.950, "
        "train_time: 1.425, predict_time: 0.605\n"
    )


def test_ocr_results_fields():
    r = OCRResult("KNN", 14, 0.97, 0.1, 0.2)
    assert r._fields == ("method", "cell_size", "accuracy", "train_time", "predict_time")


def test_format_results_table():
    results = [
        OCRResult("KNN", 28, 0.97, 0.1, 0.2),
        OCRResult("KNN", 14, 0.5, 0.1, 0.2),
        OCRResult("SVM", 28, 0.9841, 0.1, 0.2),
    ]
    assert format_results_table(results, 6000, None) == (
        "## Сравнительная таблица результатов OCR\n"
        "после случайных перестановок сегментов изображений разных размеров и различных методов.\n"
        "\n"
        "количество обучающих изображений: 6000, количество тестовых изображений: all\n"
        "\n"
        "| cell_size | KNN | SVM |\n"
        "| ---: | ---: | ---: |\n"
        "| 28 | 0.970 | 0.984 |\n"
        "| 14 | 0.500 | — |\n"
    )
