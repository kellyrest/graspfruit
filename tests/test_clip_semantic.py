import numpy as np
import pytest

from graspfruit.models import Observation, SegmentationResult
from graspfruit.semantic import (
    ClipSemanticConfig,
    ClipSemanticGuard,
    FruitSemanticGuard,
    build_semantic_guard,
)


def _make_obs_and_seg(mask_size: int = 30) -> tuple[Observation, SegmentationResult]:
    rgb = np.full((120, 120, 3), 120, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=bool)
    mask[40 : 40 + mask_size, 40 : 40 + mask_size] = True
    obs = Observation(
        rgb=rgb,
        depth_m=np.ones((120, 120), dtype=np.float32),
        intrinsics=np.eye(3),
        camera_to_world=np.eye(4),
        timestamp=0.0,
    )
    seg = SegmentationResult(
        mask=mask,
        quality=0.9,
        center_xy=(55, 55),
        valid_depth_points=int(mask.sum()),
        valid_depth_ratio=1.0,
    )
    return obs, seg


def test_clip_semantic_guard_pass_conflict_and_unknown_branches():
    obs, seg = _make_obs_and_seg(mask_size=30)

    # PASS when expected class wins with high probability and margin
    guard_pass = ClipSemanticGuard(
        scorer=lambda crop, prompts: {"apple": 0.84, "banana": 0.06, "pear": 0.06, "background": 0.04}
    )
    res_pass = guard_pass.check(obs, seg, "apple")
    assert res_pass.status == "PASS"
    assert res_pass.observed_class == "apple"
    assert res_pass.measurements["backend"] == "clip"

    # CONFLICT when another fruit wins clearly
    res_conflict = guard_pass.check(obs, seg, "banana")
    assert res_conflict.status == "CONFLICT"
    assert res_conflict.observed_class == "apple"

    # UNKNOWN when background dominates
    guard_bg = ClipSemanticGuard(
        scorer=lambda crop, prompts: {"apple": 0.30, "banana": 0.10, "pear": 0.10, "background": 0.50}
    )
    res_bg = guard_bg.check(obs, seg, "apple")
    assert res_bg.status == "UNKNOWN"
    assert res_bg.observed_class is None

    # UNKNOWN when margin between top two classes is too small
    guard_margin = ClipSemanticGuard(
        scorer=lambda crop, prompts: {"apple": 0.52, "banana": 0.44, "pear": 0.02, "background": 0.02}
    )
    res_margin = guard_margin.check(obs, seg, "apple")
    assert res_margin.status == "UNKNOWN"

    # UNKNOWN when mask is too tiny
    obs_tiny, seg_tiny = _make_obs_and_seg(mask_size=5)
    res_tiny = guard_pass.check(obs_tiny, seg_tiny, "apple")
    assert res_tiny.status == "UNKNOWN"


def test_build_semantic_guard_factory():
    assert isinstance(build_semantic_guard("hsv"), FruitSemanticGuard)
    assert isinstance(build_semantic_guard("clip"), ClipSemanticGuard)
    with pytest.raises(ValueError, match="unsupported semantic guard backend"):
        build_semantic_guard("unknown_backend")


def test_clip_semantic_guard_crop_padding_stays_in_bounds():
    captured_shapes = []

    def scorer(crop, prompts):
        captured_shapes.append(crop.shape)
        return {"apple": 0.9, "banana": 0.04, "pear": 0.04, "background": 0.02}

    obs, seg = _make_obs_and_seg(mask_size=30)
    guard = ClipSemanticGuard(
        config=ClipSemanticConfig(crop_padding_ratio=0.25),
        scorer=scorer,
    )
    res = guard.check(obs, seg, "apple")
    assert res.status == "PASS"
    assert len(captured_shapes) == 1
    h, w, c = captured_shapes[0]
    assert c == 3 and 30 < h <= 120 and 30 < w <= 120
