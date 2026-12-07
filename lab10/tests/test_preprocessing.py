import torch
import pytest
from app import preprocess

def test_input_shape():
    image = [[0.0] * 28 for _ in range(28)]
    tensor = preprocess(image)
    assert tensor.shape == (1, 1, 28, 28)

def test_input_dtype():
    image = [[0.0] * 28 for _ in range(28)]
    tensor = preprocess(image)
    assert tensor.dtype == torch.float32

def test_pixel_values_preserved():
    image = [[-0.5] * 28 for _ in range(28)]
    tensor = preprocess(image)
    assert torch.all(tensor == -0.5)

def test_normalized_range():
    image = [[-1.0, 1.0] * 14 for _ in range(28)]
    tensor = preprocess(image)
    assert tensor.min().item() == -1.0
    assert tensor.max().item() == 1.0

def test_finite_values():
    image = [[0.5] * 28 for _ in range(28)]
    tensor = preprocess(image)
    assert torch.isfinite(tensor).all()
