import numpy as np

from graspfruit.grasping import candidate_is_excluded, sample_points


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

