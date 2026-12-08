"""Shared pytest setup: fixed seeds, and skips for tests that need special hardware."""
import importlib.util
import random
import sys

import pytest


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def _has_neuron() -> bool:
    return importlib.util.find_spec("neuronxcc") is not None


def pytest_collection_modifyitems(config, items):
    needs_gpu = [i for i in items if "gpu" in i.keywords]
    needs_neuron = [i for i in items if "neuron" in i.keywords]
    if needs_gpu and not _has_cuda():
        for item in needs_gpu:
            item.add_marker(pytest.mark.skip(reason="needs a CUDA GPU: run on Colab or a rented GPU"))
    if needs_neuron and not _has_neuron():
        for item in needs_neuron:
            item.add_marker(pytest.mark.skip(reason="needs the AWS Neuron compiler (neuronxcc)"))


@pytest.fixture(autouse=True)
def _fixed_seeds():
    random.seed(0)
    if "numpy" in sys.modules:
        sys.modules["numpy"].random.seed(0)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(0)
    yield
