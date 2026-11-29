import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest

from graspfruit.env_check import run_checks


def mock_torch(monkeypatch, *, total=4.0, execution_error=None):
    torch = ModuleType("torch")
    torch.__spec__ = ModuleSpec("torch", loader=None)
    torch.version = SimpleNamespace(cuda="12.8")
    torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: (8, 9),
        get_device_name=lambda _index: "NVIDIA GeForce RTX 4060 Laptop GPU",
    )

    def ones(_size, *, device):
        assert device == "cuda"
        if execution_error is not None:
            raise execution_error
        return SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: total))

    torch.ones = ones
    monkeypatch.setitem(sys.modules, "torch", torch)


def cuda_execution_check(formal=True):
    return next(check for check in run_checks(formal=formal) if check.name == "CUDA kernel execution")


def test_working_sm89_gpu_passes_formal_cuda_check(monkeypatch):
    mock_torch(monkeypatch)

    check = cuda_execution_check()

    assert check.ok
    assert check.required
    assert "RTX 4060 Laptop GPU sm_89" in check.detail


@pytest.mark.parametrize("formal", [True, False])
def test_cuda_execution_failure_retains_formal_requirement(monkeypatch, formal):
    mock_torch(monkeypatch, execution_error=RuntimeError("no kernel image is available"))

    check = cuda_execution_check(formal)

    assert not check.ok
    assert check.required is formal
    assert "no kernel image is available" in check.detail
    assert "sm_89" in check.detail


@pytest.mark.parametrize("total", [0.0, float("nan")])
def test_incorrect_cuda_result_blocks_formal_check(monkeypatch, total):
    mock_torch(monkeypatch, total=total)

    check = cuda_execution_check()

    assert not check.ok
    assert check.required
