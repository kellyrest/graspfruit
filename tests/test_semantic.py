"""Class-consistency checks using known colors and saved RGB/mask evidence."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from graspfruit.models import Observation, SegmentationResult
from graspfruit.semantic import FruitSemanticGuard

RED_APPLE = (190, 25, 25)
YELLOW_BANANA = (230, 190, 20)
GREEN_PEAR = (70, 150, 40)
SAVED_BATCH = (
    Path(__file__).resolve().parents[1]
    / "output/batch-fix-20261110/batches/20261110-140345-c9b3847bcc4c4db6aa59bd204a75b731"
)


def sample(rgb, mask=None, depth=None):
    rgb = np.asarray(rgb, dtype=np.uint8)
    mask = np.ones(rgb.shape[:2], dtype=bool) if mask is None else mask
    depth = np.ones(rgb.shape[:2], np.float32) if depth is None else depth
    observation = Observation(
        rgb=rgb, depth_m=depth, intrinsics=np.eye(3),
        camera_to_world=np.eye(4), timestamp=0,
    )
    ys, xs = np.nonzero(mask)
    center = (round(float(xs.mean())), round(float(ys.mean()))) if len(xs) else (0, 0)
    segmentation = SegmentationResult(
        mask=mask, quality=1, center_xy=center,
        valid_depth_points=int(mask.sum()), valid_depth_ratio=1,
    )
    return observation, segmentation


def solid(color):
    return np.full((60, 60, 3), color, dtype=np.uint8)


def clear_fruit_sample(color, category):
    if category != "banana":
        return sample(solid(color))
    # A clearly visible elongated yellow target, rather than an arbitrary
    # yellow square. Its mask excludes the white background.
    rgb = solid((235, 235, 235))
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[20:40, 5:55] = True
    rgb[mask] = color
    return sample(rgb, mask)


@pytest.mark.parametrize("expected,color", [
    ("apple", RED_APPLE), ("banana", YELLOW_BANANA), ("pear", GREEN_PEAR),
])
def test_clear_expected_class_passes(expected, color):
    result = FruitSemanticGuard().check(*clear_fruit_sample(color, expected), expected)

    assert result.status == "PASS"
    assert result.expected_class == expected
    assert result.observed_class == expected


@pytest.mark.parametrize("expected,observed,color", [
    ("apple", "banana", YELLOW_BANANA),
    ("banana", "apple", RED_APPLE),
    ("apple", "pear", GREEN_PEAR),
])
def test_clear_different_class_conflicts(expected, observed, color):
    result = FruitSemanticGuard().check(*clear_fruit_sample(color, observed), expected)

    assert result.status == "CONFLICT"
    assert result.expected_class == expected
    assert result.observed_class == observed


@pytest.mark.parametrize("color", [
    (235, 235, 235), (80, 80, 80), (10, 1, 1), (0, 0, 0),
])
def test_gray_white_or_dark_pixels_do_not_prove_identity(color):
    result = FruitSemanticGuard().check(*sample(solid(color)), "apple")

    assert result.status == "UNKNOWN"


def test_tiny_mask_is_insufficient_even_when_its_color_matches():
    rgb = solid(RED_APPLE)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[20:24, 20:24] = True

    result = FruitSemanticGuard().check(*sample(rgb, mask), "apple")

    assert result.status == "UNKNOWN"


def test_small_colored_patch_inside_background_is_insufficient():
    rgb = solid((235, 235, 235))
    rgb[20:24, 20:24] = RED_APPLE

    result = FruitSemanticGuard().check(*sample(rgb), "apple")

    assert result.status == "UNKNOWN"


def test_square_yellow_region_does_not_prove_a_banana():
    result = FruitSemanticGuard().check(*sample(solid(YELLOW_BANANA)), "banana")

    assert result.status == "UNKNOWN"


def test_arbitrary_pure_green_region_does_not_prove_a_pear():
    result = FruitSemanticGuard().check(*sample(solid((0, 255, 0))), "pear")

    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("left,right,expected", [
    (RED_APPLE, YELLOW_BANANA, "apple"),
    (YELLOW_BANANA, GREEN_PEAR, "banana"),
])
def test_mixed_fruit_mask_is_unknown(left, right, expected):
    rgb = solid(left)
    rgb[:, 30:] = right

    result = FruitSemanticGuard().check(*sample(rgb), expected)

    assert result.status == "UNKNOWN"


def test_unsupported_expected_class_is_rejected():
    with pytest.raises(ValueError):
        FruitSemanticGuard().check(*sample(solid(RED_APPLE)), "orange")


def test_mask_and_observation_must_share_the_same_pixel_coordinates():
    observation, segmentation = sample(solid(RED_APPLE))
    segmentation.mask = np.ones((30, 30), dtype=bool)

    with pytest.raises(ValueError):
        FruitSemanticGuard().check(observation, segmentation, "apple")


@pytest.mark.parametrize("seed,expected_status", [(2, "PASS"), (5, "CONFLICT")])
def test_saved_correct_apple_and_wrong_banana_are_distinguished(seed, expected_status):
    roots = sorted((SAVED_BATCH / f"episode_{seed:03d}/runs").glob("*"))
    if not roots:
        pytest.skip("Saved local batch evidence is not bundled with the source checkout")
    assert len(roots) == 1
    run = roots[0]
    bgr = cv2.imread(str(run / "attempt_1_before_rgb.png"))
    raw_mask = cv2.imread(str(run / "attempt_1_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert bgr is not None and raw_mask is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    depth = np.load(run / "attempt_1_before_depth.npy", allow_pickle=False)

    result = FruitSemanticGuard().check(*sample(rgb, raw_mask > 0, depth), "apple")

    assert result.status == expected_status
    assert result.observed_class == ("apple" if seed == 2 else "banana")
