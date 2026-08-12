import numpy as np

from graspfruit.simulation import GRASPNET_TO_TCP, MujocoFruitEnv


def test_graspnet_to_robotiq_tcp_is_a_rotation():
    np.testing.assert_allclose(GRASPNET_TO_TCP.T @ GRASPNET_TO_TCP, np.eye(3))
    assert np.linalg.det(GRASPNET_TO_TCP) == 1.0


def test_graspnet_approach_x_maps_to_tcp_approach_z():
    grasp = np.eye(4)
    grasp[:3, 0] = [0, 0, -1]
    grasp[:3, 1] = [0, 1, 0]
    grasp[:3, 2] = [1, 0, 0]
    tcp = MujocoFruitEnv._graspnet_pose_to_tcp(grasp)
    np.testing.assert_allclose(tcp[:3, 2], grasp[:3, 0])
