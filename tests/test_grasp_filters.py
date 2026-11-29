import numpy as np

from graspfruit.grasping import GraspNetPlanner, candidate_is_excluded, sample_points
from graspfruit.models import Observation


def test_sampling_repeats_small_cloud():
    points = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=float)
    sampled = sample_points(points, 10, np.random.default_rng(1))
    assert sampled.shape == (10, 3)


def test_failed_grasp_cluster_is_excluded():
    pose = np.eye(4)
    close = np.eye(4)
    close[0, 3] = 0.01
    far = np.eye(4)
    far[0, 3] = 0.1
    assert candidate_is_excluded(close, [pose])
    assert not candidate_is_excluded(far, [pose])


def test_top_down_fallback_uses_rgbd_center_and_reachability():
    class Robot:
        last_reachability_failure = ""

        def grasp_path_is_reachable(self, pose):
            return True

        def path_is_clear(self, pose):
            return True

    planner = object.__new__(GraspNetPlanner)
    planner.robot = Robot()
    observation = Observation(
        rgb=np.zeros((2, 2, 3), np.uint8),
        depth_m=np.ones((2, 2), np.float32),
        intrinsics=np.eye(3),
        camera_to_world=np.eye(4),
        timestamp=0,
    )
    organized = np.asarray(
        [[[0.1, 0.2, 0.3], [9.0, 9.0, 9.0]], [[9.0, 9.0, 9.0], [0.2, 0.3, 0.4]]]
    )
    mask = np.asarray([[True, False], [False, True]])
    candidates = planner._top_down_fallback(observation, organized, mask, [], 9)

    assert len(candidates) == 1
    np.testing.assert_allclose(candidates[0].pose_world[:3, 3], [0.1, 0.2, 0.275])
    rotation = candidates[0].pose_world[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3))
    assert np.isclose(np.linalg.det(rotation), 1.0)
    assert "rgbd_top_down_primary" in candidates[0].filters_passed
