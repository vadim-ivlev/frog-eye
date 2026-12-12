from report import OCRResult, print_result


def test_print_result(capsys):
    print_result(OCRResult("Keras CNN", 7, 0.95, 1.425, 0.6045))
    assert capsys.readouterr().out == (
        "method: Keras CNN      , cell_size:  7, num_cells:  16, accuracy: 0.950, "
        "train_time: 1.425, predict_time: 0.605\n"
    )


def test_ocr_results_fields():
    r = OCRResult("KNN", 14, 0.97, 0.1, 0.2)
    assert r._fields == ("method", "cell_size", "accuracy", "train_time", "predict_time")
