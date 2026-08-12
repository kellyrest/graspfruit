import numpy as np
import pytest
from pydantic import ValidationError

from graspfruit.geometry import depth_to_points, transform_points
from graspfruit.models import BinName, GroundingDecision, Observation


def test_normalized_bbox_to_pixels():
    decision = GroundingDecision(
        target_name="apple",
        reasoning="small apple",
        bbox_norm=(0.1, 0.2, 0.5, 0.8),
        destination=BinName.BLUE,
        confidence=0.8,
    )
    assert decision.bbox_pixels(640, 480) == (64, 96, 320, 384)


@pytest.mark.parametrize("bbox", [(-0.1, 0, 1, 1), (0.5, 0.5, 0.2, 0.9)])
def test_invalid_bbox_rejected(bbox):
    with pytest.raises(ValidationError):
        GroundingDecision(
            target_name="apple", reasoning="x", bbox_norm=bbox,
            destination=BinName.BLUE, confidence=1,
        )


def test_depth_back_projection_and_transform():
    depth = np.asarray([[2.0]], dtype=np.float32)
    k = np.asarray([[100, 0, 0], [0, 100, 0], [0, 0, 1]], dtype=float)
    points = depth_to_points(depth, k)
    np.testing.assert_allclose(points[0, 0], [0, 0, 2])
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    np.testing.assert_allclose(transform_points(points, transform)[0, 0], [1, 2, 5])


def test_observation_shape_validation():
    Observation(
        rgb=np.zeros((4, 5, 3), np.uint8),
        depth_m=np.ones((4, 5), np.float32),
        intrinsics=np.eye(3), camera_to_world=np.eye(4), timestamp=0,
    )
    with pytest.raises(ValidationError):
        Observation(
            rgb=np.zeros((4, 5, 3), np.uint8),
            depth_m=np.ones((3, 5), np.float32),
            intrinsics=np.eye(3), camera_to_world=np.eye(4), timestamp=0,
        )
