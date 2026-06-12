import pytest
import torch
from graph_overparam.datasets import DummyDataset
from graph_overparam import Batch, ModelOutput


@pytest.fixture
def dummy_dataset():
    return DummyDataset(size=16)


@pytest.fixture
def dummy_batch():
    return Batch(input=torch.randn(16, 10), target=torch.randn(16, 1))


@pytest.fixture
def dummy_model_output():
    return ModelOutput(output=torch.randn(16, 1))
