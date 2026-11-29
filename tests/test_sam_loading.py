import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from graspfruit.config import SamConfig, load_config
from graspfruit.segmentation import SAM2Segmenter


MODEL_ID = "facebook/sam2.1-hiera-base-plus"
CONFIG_FILE = "configs/sam2.1/sam2.1_hiera_b+.yaml"


def mock_sam2(monkeypatch):
    package = ModuleType("sam2")
    package.__spec__ = ModuleSpec("sam2", loader=None, is_package=True)
    package.__path__ = []
    predictor_module = ModuleType("sam2.sam2_image_predictor")
    predictor_module.__spec__ = ModuleSpec(predictor_module.__name__, loader=None)
    build_module = ModuleType("sam2.build_sam")
    build_module.__spec__ = ModuleSpec(build_module.__name__, loader=None)
    predictor = Mock(name="SAM2ImagePredictor")
    predictor.from_pretrained = Mock(name="from_pretrained")
    build_sam2 = Mock(name="build_sam2")
    predictor_module.SAM2ImagePredictor = predictor
    build_module.HF_MODEL_ID_TO_FILENAMES = {
        MODEL_ID: (CONFIG_FILE, "sam2.1_hiera_base_plus.pt")
    }
    build_module.build_sam2 = build_sam2
    for module in (package, predictor_module, build_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return SimpleNamespace(predictor=predictor, build_sam2=build_sam2)


def test_local_checkpoint_uses_matching_config_without_hf(monkeypatch, tmp_path):
    sam = mock_sam2(monkeypatch)
    checkpoint = tmp_path / "sam2.1_hiera_base_plus.pt"
    checkpoint.touch()
    sam.predictor.from_pretrained.side_effect = AssertionError("HF loading must not run")

    segmenter = SAM2Segmenter(SamConfig(checkpoint=checkpoint), device="cuda:0")

    sam.build_sam2.assert_called_once_with(
        config_file=CONFIG_FILE, ckpt_path=str(checkpoint), device="cuda:0"
    )
    sam.predictor.assert_called_once_with(sam.build_sam2.return_value)
    sam.predictor.from_pretrained.assert_not_called()
    assert segmenter.predictor is sam.predictor.return_value


@pytest.mark.parametrize("path_kind", ["missing", "directory"])
def test_invalid_local_checkpoint_fails_before_model_loading(monkeypatch, tmp_path, path_kind):
    sam = mock_sam2(monkeypatch)
    checkpoint = tmp_path / "missing.pt" if path_kind == "missing" else tmp_path

    with pytest.raises(FileNotFoundError, match="SAM2 checkpoint is not a file"):
        SAM2Segmenter(SamConfig(checkpoint=checkpoint))

    sam.build_sam2.assert_not_called()
    sam.predictor.assert_not_called()
    sam.predictor.from_pretrained.assert_not_called()


def test_unknown_local_model_id_fails_without_hf(monkeypatch, tmp_path):
    sam = mock_sam2(monkeypatch)
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()

    with pytest.raises(ValueError, match="Unsupported SAM2 model_id.*unknown/model"):
        SAM2Segmenter(SamConfig(model_id="unknown/model", checkpoint=checkpoint))

    sam.build_sam2.assert_not_called()
    sam.predictor.from_pretrained.assert_not_called()


def test_local_loading_error_does_not_fall_back_to_hf(monkeypatch, tmp_path):
    sam = mock_sam2(monkeypatch)
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    sam.build_sam2.side_effect = RuntimeError("checkpoint does not match model")

    with pytest.raises(RuntimeError, match="checkpoint does not match model"):
        SAM2Segmenter(SamConfig(checkpoint=checkpoint))

    sam.predictor.from_pretrained.assert_not_called()


def test_default_loading_preserves_hf_model_id_and_device(monkeypatch):
    sam = mock_sam2(monkeypatch)

    segmenter = SAM2Segmenter(SamConfig(), device="cuda:0")

    sam.predictor.from_pretrained.assert_called_once_with(MODEL_ID, device="cuda:0")
    sam.build_sam2.assert_not_called()
    sam.predictor.assert_not_called()
    assert segmenter.predictor is sam.predictor.from_pretrained.return_value


def test_checkpoint_environment_overrides_config(monkeypatch, tmp_path):
    checkpoint = tmp_path / "from-env.pt"
    monkeypatch.setenv("GRASPFRUIT_SAM_CHECKPOINT", str(checkpoint))

    config = load_config(overrides={"sam": {"checkpoint": "from-config.pt"}})

    assert config.sam.checkpoint == checkpoint
    assert config.sam.model_id == MODEL_ID


@pytest.mark.parametrize("env_value", [None, ""])
def test_absent_or_empty_checkpoint_environment_preserves_config(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("GRASPFRUIT_SAM_CHECKPOINT", raising=False)
    else:
        monkeypatch.setenv("GRASPFRUIT_SAM_CHECKPOINT", env_value)

    config = load_config(overrides={"sam": {"checkpoint": "from-config.pt"}})

    assert config.sam.checkpoint == Path("from-config.pt")


def test_default_config_keeps_hf_loading(monkeypatch):
    monkeypatch.delenv("GRASPFRUIT_SAM_CHECKPOINT", raising=False)

    assert load_config().sam.checkpoint is None
