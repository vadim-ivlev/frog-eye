import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

from ocr_pytorch_cnn import (  # noqa: E402
    build_model,
    evaluate_pytorch_cnn,
    preprocess,
    train_pytorch_cnn,
)


def _data(n=64):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
    y = rng.integers(0, 10, size=n, dtype=np.uint8)
    return x, y


def test_preprocess_shape_and_range():
    x, _ = _data(3)
    out = preprocess(x)
    assert tuple(out.shape) == (3, 1, 28, 28)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_model_output_shape():
    assert tuple(build_model()(preprocess(_data(3)[0])).shape) == (3, 10)


def test_train_and_evaluate_are_deterministic():
    x, y = _data()
    runs = []
    for _ in range(2):
        model, train_time = train_pytorch_cnn(x, y, epochs=2, batch_size=16, seed=0)
        accuracy, predict_time, predictions = evaluate_pytorch_cnn(model, x, y)
        assert train_time > 0 and predict_time > 0
        assert predictions.shape == (len(x),)
        assert accuracy == (predictions == y).mean()
        runs.append([p.detach().cpu().numpy() for p in model.parameters()])
    for a, b in zip(*runs):
        np.testing.assert_array_equal(a, b)
