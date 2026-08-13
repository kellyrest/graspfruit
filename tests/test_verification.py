import numpy as np

from graspfruit.models import Observation, SegmentationResult
from graspfruit.verification import VisualVerifier


def observation(rgb):
    return Observation(
        rgb=rgb,
        depth_m=np.ones(rgb.shape[:2], np.float32),
        intrinsics=np.eye(3),
        camera_to_world=np.eye(4),
        timestamp=0,
    )


def segmentation(mask, center=(5, 5)):
    return SegmentationResult(
        mask=mask,
        quality=1,
        center_xy=center,
        valid_depth_points=int(mask.sum()),
        valid_depth_ratio=1,
    )


def test_pick_accepts_cleared_region_when_flow_locks_to_background():
    mask = np.zeros((12, 12), bool)
    mask[3:9, 3:9] = True
    before = np.zeros((12, 12, 3), np.uint8)
    before[mask] = [190, 25, 25]
    after = before.copy()
    after[mask] = [235, 235, 235]
    initial = segmentation(mask)
    stale_track = segmentation(mask, center=(6, 6))

    evidence = VisualVerifier().verify_pick(
        observation(before), observation(after), initial, stale_track
    )

    assert evidence.success
    assert evidence.measurements["original_region_cleared"] is True


def test_pick_rejects_unchanged_target():
    mask = np.zeros((12, 12), bool)
    mask[3:9, 3:9] = True
    rgb = np.zeros((12, 12, 3), np.uint8)
    rgb[mask] = [190, 25, 25]
    initial = segmentation(mask)

    evidence = VisualVerifier().verify_pick(
        observation(rgb), observation(rgb.copy()), initial, initial
    )

    assert not evidence.success
