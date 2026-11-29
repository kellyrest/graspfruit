from __future__ import annotations

import numpy as np
import pytest

from graspfruit.config import SimulationConfig
from graspfruit.grasping import CentroidGraspPlanner
from graspfruit.models import BinName, GraspCandidate, PipelineError, PipelineState
from graspfruit.scene_graph import SceneGraphConfig, build_scene_graph
from graspfruit.simulation import BIN_EVAL_BOUNDS, GRASPNET_TO_TCP, MujocoFruitEnv


def _fruit_in_bin(env: MujocoFruitEnv, body_name: str, bin_name: BinName) -> bool:
    idx = env.fruit_ids[env.fruit_ids.index(env.mj.mj_name2id(env.model, env.mj.mjtObj.mjOBJ_BODY, body_name))]
    pos = env.data.xpos[idx]
    bounds = BIN_EVAL_BOUNDS[bin_name]
    cx, cy, _ = bounds["center"]
    hx, hy = bounds["half_xy"]
    zmin, zmax = bounds["z_range"]
    return bool(
        abs(pos[0] - cx) <= hx and abs(pos[1] - cy) <= hy and zmin <= pos[2] <= zmax
    )


def _top_down_candidate_for_fruit(env: MujocoFruitEnv, body_name: str) -> GraspCandidate:
    """Build a test-only top-down grasp candidate aligned with the fruit's perceived RGB-D mask."""
    obs = env.observe()
    gt_masks = env.render_fruit_instance_masks()
    mask = gt_masks[body_name]
    assert int(mask.sum()) > 100
    from graspfruit.models import SegmentationResult

    ys, xs = np.where(mask)
    seg = SegmentationResult(
        mask=mask,
        quality=1.0,
        valid_depth_ratio=1.0,
        valid_depth_points=int(mask.sum()),
        center_xy=(round(float(xs.mean())), round(float(ys.mean()))),
        area_px=int(mask.sum()),
    )
    planner = CentroidGraspPlanner(env)
    candidates = planner.plan(obs, seg, [])
    return candidates[0]


@pytest.mark.parametrize(
    ("body_name", "destination"),
    [
        ("apple_1", BinName.BLUE),
        ("banana_0", BinName.GREEN),
        ("pear_0", BinName.GREEN),
    ],
)
def test_pure_physics_pick_and_place_without_kinematic_attach(body_name: str, destination: BinName):
    env = MujocoFruitEnv(
        SimulationConfig(
            settle_steps=200,
            grasp_mode="physics",
            motion_planner="rrt_connect",
            slip_check_enabled=True,
        ),
        headless=True,
    )
    try:
        env.reset(7)
        candidate = _top_down_candidate_for_fruit(env, body_name)
        env.execute_pick(candidate)
        # Strictly verify kinematic attach was never used.
        assert env._held_joint is None
        assert env._physics_holding is True
        telemetry = env._gripper_telemetry()
        assert telemetry["has_contact"] is True
        assert float(telemetry["driver_q"]) < 0.77

        env.execute_place(destination)
        assert env._held_joint is None
        assert env._physics_holding is False
        assert _fruit_in_bin(env, body_name, destination), (
            f"{body_name} did not land in {destination.value} under pure-physics grasp"
        )
        metrics = env.get_control_metrics()
        assert metrics["grasp_mode"] == "physics"
        assert metrics["motion_planner"] == "rrt_connect"
        assert int(metrics["planned_segments"]) >= 5
        assert int(metrics["slip_count"]) == 0
    finally:
        env.close()


def test_physics_empty_grasp_and_slip_detection():
    env = MujocoFruitEnv(
        SimulationConfig(
            settle_steps=150,
            grasp_mode="physics",
            motion_planner="direct",
            slip_check_enabled=True,
        ),
        headless=True,
    )
    try:
        env.reset(7)
        # 1. Empty air grasp -> proprioceptive driver_q check rejects it.
        top_down_tcp = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        empty_pose = np.eye(4)
        empty_pose[:3, :3] = top_down_tcp @ GRASPNET_TO_TCP.T
        empty_pose[:3, 3] = np.array([0.40, 0.0, 0.30])
        empty_candidate = GraspCandidate(
            pose_camera=empty_pose,
            pose_world=empty_pose,
            width=0.05,
            score=0.5,
            source_index=0,
            filters_passed=["test"],
        )
        with pytest.raises(PipelineError, match="physics grasp failed") as exc_info:
            env.execute_pick(empty_candidate)
        assert exc_info.value.stage == PipelineState.PICK
        assert exc_info.value.retryable is True

        # 2. Acquire an apple under pure physics, then forcibly knock it out of the
        #    gripper to verify real-time proprioceptive slip detection.
        env.reset(7)
        candidate = _top_down_candidate_for_fruit(env, "apple_1")
        env.execute_pick(candidate)
        assert env._physics_holding is True

        # Eject the held apple from between the pads (simulating an external disturbance).
        apple_idx = env.fruit_ids.index(
            env.mj.mj_name2id(env.model, env.mj.mjtObj.mjOBJ_BODY, "apple_1")
        )
        qadr = env.model.jnt_qposadr[env.fruit_joint_ids[apple_idx]]
        env.data.qpos[qadr : qadr + 3] = np.array([0.65, 0.35, 0.15])
        env.mj.mj_forward(env.model, env.data)

        with pytest.raises(PipelineError, match="slip detected") as slip_exc:
            env.execute_place(BinName.BLUE)
        assert slip_exc.value.retryable is True
        metrics = env.get_control_metrics()
        assert int(metrics["slip_count"]) >= 1
        assert metrics["slip_events"][0]["phase"] in ("place_transit", "place_descend")
    finally:
        env.close()


def test_scene_graph_obstacles_integrate_with_rrt_planner():
    env = MujocoFruitEnv(
        SimulationConfig(settle_steps=100, grasp_mode="physics", motion_planner="rrt_connect"),
        headless=True,
    )
    try:
        env.reset(7)
        obs = env.observe()
        graph = build_scene_graph(obs, segmenter=None, config=SceneGraphConfig(refine_with_segmenter=False))
        assert len(graph.nodes) == 9
        from graspfruit.motion_planning import ObstacleBox

        obstacles = [ObstacleBox.from_scene_node(node, margin_m=0.012) for node in graph.nodes[1:]]
        env.set_perceived_obstacles(obstacles)
        assert len(env._perceived_obstacles) == 8
    finally:
        env.close()
