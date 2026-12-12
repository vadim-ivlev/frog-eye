import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

from ocr_pytorch_cnn2 import build_model  # noqa: E402


def test_model_shape_and_size():
    model = build_model()
    assert tuple(model(torch.zeros(3, 1, 28, 28)).shape) == (3, 10)
    assert sum(p.numel() for p in model.parameters()) == 421_642
