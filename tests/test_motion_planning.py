from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from graspfruit.config import SimulationConfig
from graspfruit.motion_planning import (
    ObstacleBox,
    RRTConnectConfig,
    RRTConnectPlanner,
    minimum_jerk_scale,
    path_length_l2,
    sample_joint_trajectory,
)
from graspfruit.simulation import HOME_Q, MujocoFruitEnv


def test_minimum_jerk_profile_and_speed_bound():
    assert minimum_jerk_scale(0.0) == pytest.approx(0.0)
    assert minimum_jerk_scale(0.5) == pytest.approx(0.5)
    assert minimum_jerk_scale(1.0) == pytest.approx(1.0)

    q0 = np.zeros(6)
    q1 = np.array([0.8, -0.4, 0.2, 0.0, 0.5, -0.3])
    timestep = 0.002
    max_speed = 0.75
    traj = sample_joint_trajectory([q0, q1], timestep=timestep, max_joint_speed_rad_s=max_speed)
    assert np.allclose(traj[0], q0)
    assert np.allclose(traj[-1], q1)
    diffs = np.abs(np.diff(np.asarray(traj), axis=0)) / timestep
    assert float(np.max(diffs)) <= max_speed + 0.03


def test_collision_checker_static_table_and_no_gt_fruit_leak():
    env = MujocoFruitEnv(
        SimulationConfig(settle_steps=10, motion_planner="rrt_connect"), headless=True
    )
    try:
        checker = env.collision_checker
        checker.sync_base_state(env.data)
        assert checker.diagnose_collision(HOME_Q) is None

        # Drive the arm downwards into the table surface -> must flag table collision.
        into_table = np.array([0.0, 0.35, 0.35, -1.57, -1.57, 0.0])
        diag = checker.diagnose_collision(into_table)
        assert diag is not None and "mujoco_collision" in diag

        # Verify zero privileged fruit leakage: even if a ground-truth fruit body
        # overlaps the gripper pinch site in simulation data, the planner's
        # MuJoCo collision checker explicitly ignores fruit collision geoms.
        env.data.qpos[env.arm_qpos] = HOME_Q
        env.mj.mj_forward(env.model, env.data)
        tcp = env.data.site_xpos[env.site_id].copy()
        qadr = env.model.jnt_qposadr[env.fruit_joint_ids[0]]
        env.data.qpos[qadr : qadr + 3] = tcp
        checker.sync_base_state(env.data)
        assert checker.diagnose_collision(HOME_Q) is None

        # Supplying a perceived 3D obstacle box at TCP must trigger obstacle collision.
        obs = ObstacleBox(center=tcp, half_extents=np.array([0.04, 0.04, 0.04]), label="perceived_apple")
        diag_obs = checker.diagnose_collision(HOME_Q, obstacles=[obs])
        assert diag_obs is not None and "obstacle_collision" in diag_obs
    finally:
        env.close()


def test_rrt_connect_routes_around_perceived_3d_barrier():
    env = MujocoFruitEnv(
        SimulationConfig(settle_steps=10, motion_planner="rrt_connect"), headless=True
    )
    try:
        checker = env.collision_checker
        checker.sync_base_state(env.data)

        # Solve two valid top-down poses on opposite sides of the tabletop (y=-0.26 vs y=+0.26).
        top_down_rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        pose_left = np.eye(4)
        pose_left[:3, :3] = top_down_rot
        pose_left[:3, 3] = np.array([0.42, -0.26, 0.24])
        pose_right = np.eye(4)
        pose_right[:3, :3] = top_down_rot
        pose_right[:3, 3] = np.array([0.42, 0.26, 0.24])

        q_start = env._solve_from_current(pose_left, max_iterations=260)
        q_goal = env._solve_from_current(pose_right, max_iterations=260)
        assert q_start is not None and q_goal is not None

        # Find the midpoint TCP position along the direct joint interpolation and place
        # a perceived 3D obstacle pillar right across that straight transit corridor.
        q_mid = 0.5 * (q_start + q_goal)
        checker.data.qpos[env.arm_qpos] = q_mid
        env.mj.mj_forward(env.model, checker.data)
        mid_tcp = checker.data.site_xpos[env.site_id].copy()

        barrier = ObstacleBox(
            center=np.array([mid_tcp[0], mid_tcp[1], mid_tcp[2] - 0.05]),
            half_extents=np.array([0.07, 0.05, 0.14]),
            label="mid_table_barrier",
        )
        assert checker.is_state_valid(q_start, obstacles=[barrier])
        assert checker.is_state_valid(q_goal, obstacles=[barrier])
        assert not checker.is_segment_valid(q_start, q_goal, obstacles=[barrier])

        planner = RRTConnectPlanner(
            checker,
            RRTConnectConfig(max_iterations=1000, timeout_seconds=4.0, seed=7),
        )
        path, stats = planner.plan(q_start, q_goal, obstacles=[barrier], seed=7)
        assert path is not None, f"RRT-Connect failed: {stats.failure_reason}"
        assert stats.success and stats.used_rrt
        assert stats.smoothed_path_length_rad <= stats.raw_path_length_rad + 1e-6
        assert len(path) >= 3
        assert np.allclose(path[0], q_start)
        assert np.allclose(path[-1], q_goal)
        assert path_length_l2(path) == pytest.approx(stats.smoothed_path_length_rad, abs=1e-5)

        # Verify every planned segment is collision-free against the perceived barrier.
        for a, b in pairwise(path):
            assert checker.is_segment_valid(a, b, obstacles=[barrier])
    finally:
        env.close()
