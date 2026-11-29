from types import SimpleNamespace

import numpy as np
import pytest

from graspfruit.config import SimulationConfig
from graspfruit.models import GraspCandidate
from graspfruit.simulation import HOME_Q, MujocoFruitEnv
from scripts.validate_pick_place import CASES, GRASPNET_TOP_DOWN, inside_bin


def test_long_waypoint_move_limits_command_speed():
    env = object.__new__(MujocoFruitEnv)
    env.config = SimulationConfig(control_steps=20, timestep=0.01)
    env.arm_qpos = np.arange(6)
    env.site_id = 0
    start = np.asarray([-2.0, -1.2, 1.0, -1.5, -1.0, 0.0])
    target = start + np.asarray([2.4, -0.3, 0.1, 0.2, 0.4, 1.8])
    env.data = SimpleNamespace(
        qpos=start.copy(), ctrl=np.zeros(7), site_xpos=np.zeros((1, 3)),
        site_xmat=np.eye(3).reshape(1, 9),
    )
    env._solve_from_current = lambda pose: target.copy()
    commands = []

    def step(count, held=True):
        for _ in range(count):
            commands.append(env.data.ctrl[:6].copy())
            env.data.qpos[:] = env.data.ctrl[:6]

    env._step = step
    env._move_pose(np.eye(4))
    speeds = np.diff(np.asarray(commands), axis=0) / env.config.timestep
    assert np.max(np.abs(speeds)) <= 1.0 + 1e-9
    np.testing.assert_allclose(env.data.qpos, target)


@pytest.mark.parametrize("fruit_index,kind,destination", CASES, ids=[item[1] for item in CASES])
def test_pick_place_and_settled_home_after_mount_clearance_fix(fruit_index, kind, destination):
    pytest.importorskip("mujoco")
    env = MujocoFruitEnv(SimulationConfig(settle_steps=300, control_steps=260), headless=True)
    try:
        env.reset(7)
        body_id = env.fruit_ids[fruit_index]
        pose = np.eye(4)
        pose[:3, :3] = GRASPNET_TOP_DOWN
        pose[:3, 3] = env.data.xpos[body_id]
        pose[2, 3] += 0.003
        grasp = GraspCandidate(pose_camera=pose.copy(), pose_world=pose, width=.07,
                               score=1, source_index=0)
        env.execute_pick(grasp)
        env.execute_place(destination)
        assert inside_bin(env.data.xpos[body_id], destination), kind
        assert env.last_safe_return["success"]
        assert env.last_safe_return["position_span_rad"] <= 0.002
        assert np.max(np.abs(env.data.qpos[env.arm_qpos] - HOME_Q)) <= 0.025
        assert np.max(np.abs(env.data.qvel[env.arm_dofs])) <= 0.15
    finally:
        env.close()
