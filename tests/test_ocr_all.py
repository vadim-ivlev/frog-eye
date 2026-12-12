import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

import ocr_all  # noqa: E402
from report import OCRResult  # noqa: E402


def test_main_collects_results_and_saves_table(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_main(name):
        def main(n_train, n_test, cell_sizes):
            calls.append((name, n_train, n_test, list(cell_sizes)))
            return [OCRResult(name, c, 0.5, 0.0, 0.0) for c in cell_sizes]

        return main

    names = ["knn", "svm", "keras_mlp", "pytorch_mlp", "keras_cnn", "pytorch_cnn"]
    for name in names:
        monkeypatch.setattr(getattr(ocr_all, f"ocr_{name}"), "main", fake_main(name))
    path = tmp_path / "table.md"
    monkeypatch.setattr(ocr_all, "RESULTS_PATH", str(path))
    # Командная строка переопределяет аргумент функции
    monkeypatch.setattr(sys, "argv", ["ocr_all.py", "--n-test", "20"])

    results = ocr_all.main(n_train=100, cell_sizes=[28, 14])

    assert calls == [(name, 100, 20, [28, 14]) for name in names]
    assert [(r.method, r.cell_size) for r in results] == [(n, c) for n in names for c in (28, 14)]
    table = path.read_text(encoding="utf-8")
    assert "обучающих изображений: 100, количество тестовых изображений: 20" in table
    # На экране таблица отрендерена: разметки markdown в выводе нет
    out = capsys.readouterr().out
    assert "Сравнительная таблица результатов OCR" in out
    assert all(value in out for value in ["cell_size", "0.500"])
    assert "| ---" not in out and "# " not in out
