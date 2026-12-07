"""
Проверка доступности MPS (Metal Performance Shaders) в PyTorch
"""

import os
os.environ["KERAS_BACKEND"] = "torch"
import torch

print("MPS available:", torch.backends.mps.is_available())    

