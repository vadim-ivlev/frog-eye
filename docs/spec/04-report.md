# Печать результатов

Статус: черновик

## Контракт `src/report.py`

```python
def print_result(
    method: str, cell_size: int, accuracy: float, train_time: float, predict_time: float
) -> None: ...
```

- Печатает одну строку: `method: Keras CNN           , cell_size:  7, accuracy: 0.9500, train_time: 1.4250, predict_time: 0.6045`.
- `method` выравнивается по левому краю в поле шириной 20 символов.
- `cell_size` выравнивается до двух символов, `accuracy` и времена — четыре знака после запятой.
- Названия методов: `KNN`, `SVM`, `Keras MLP`, `Keras CNN`. Вызывается в `main` скриптов `experiments/ocr_*.py`.
