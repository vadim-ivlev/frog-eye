from report import OCRResult, print_result


def test_print_result(capsys):
    print_result(OCRResult("Keras CNN", 7, 0.95, 1.425, 0.6045))
    assert capsys.readouterr().out == (
        "method: Keras CNN           , cell_size:  7, accuracy: 0.9500, "
        "train_time: 1.4250, predict_time: 0.6045\n"
    )


def test_ocr_results_fields():
    r = OCRResult("KNN", 14, 0.97, 0.1, 0.2)
    assert r._fields == ("method", "cell_size", "accuracy", "train_time", "predict_time")
