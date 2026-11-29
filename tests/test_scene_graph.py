import numpy as np

from graspfruit.artifacts import RunArtifacts
from graspfruit.config import SamConfig, SimulationConfig
from graspfruit.evaluation import evaluate_episode, resolve_expected_targets
from graspfruit.grasping import CentroidGraspPlanner
from graspfruit.models import PipelineState, SegmentationResult
from graspfruit.pipeline import ClosedLoopPipeline
from graspfruit.relations import resolve_task_on_scene_graph
from graspfruit.scene_graph import (
    SceneGraph,
    SceneGraphConfig,
    SceneNode,
    build_scene_graph,
    render_som_image,
)
from graspfruit.segmentation import BoxSegmenter
from graspfruit.simulation import MujocoFruitEnv
from graspfruit.task import parse_task
from graspfruit.verification import VisualVerifier
from graspfruit.vlm import HeuristicVLM


def _dummy_node(
    node_id: int,
    center_xy: tuple[float, float],
    centroid_world: tuple[float, float, float],
    obb_volume_cm3: float,
    pixel_area: int = 500,
) -> SceneNode:
    mask = np.zeros((100, 100), dtype=bool)
    cx, cy = int(center_xy[0]), int(center_xy[1])
    x1, y1 = max(0, cx - 5), max(0, cy - 5)
    x2, y2 = min(100, cx + 5), min(100, cy + 5)
    mask[y1:y2, x1:x2] = True
    seg = SegmentationResult(
        mask=mask,
        quality=0.9,
        center_xy=(cx, cy),
        valid_depth_points=100,
        valid_depth_ratio=1.0,
    )
    return SceneNode(
        node_id=node_id,
        bbox_xyxy=(x1, y1, x2, y2),
        bbox_norm=(x1 / 100.0, y1 / 100.0, x2 / 100.0, y2 / 100.0),
        center_xy=center_xy,
        centroid_world=centroid_world,
        obb_extents_m=(0.08, 0.07, 0.05),
        obb_volume_cm3=obb_volume_cm3,
        point_count=300,
        pixel_area=pixel_area,
        distance_to_base_m=float(np.hypot(centroid_world[0] + 0.30, centroid_world[1])),
        segmentation=seg,
    )


def test_resolve_task_on_scene_graph_corrects_vlm_using_3d_geometry():
    nodes = [
        _dummy_node(1, (20.0, 40.0), (0.22, -0.20, 0.10), obb_volume_cm3=320.0),  # large apple
        _dummy_node(2, (45.0, 45.0), (0.40, 0.00, 0.09), obb_volume_cm3=160.0),   # small apple
        _dummy_node(3, (80.0, 50.0), (0.60, 0.15, 0.10), obb_volume_cm3=250.0),   # medium apple
        _dummy_node(4, (50.0, 46.0), (0.44, 0.01, 0.09), obb_volume_cm3=210.0),   # banana near #2
        _dummy_node(5, (15.0, 20.0), (0.20, 0.28, 0.09), obb_volume_cm3=190.0),   # leftmost banana
    ]
    sg = SceneGraph(nodes=nodes, image_width=100, image_height=100, pairwise_distances_m={})
    classes = {1: "apple", 2: "apple", 3: "apple", 4: "banana", 5: "banana"}

    # VLM mistakenly picked ID 1 (large apple) for "较小的苹果", 3D volume corrects to ID 2
    decision, chosen, evidence = resolve_task_on_scene_graph(
        parse_task("把较小的苹果放进蓝色篮子"),
        sg,
        classes,
        vlm_selected_id=1,
        vlm_confidence=0.92,
        reasoning="vlm picked id 1",
    )
    assert chosen.node_id == 2
    assert evidence["selection_corrected"] is True
    assert decision.target_name == "apple"

    # 3D nearest distance picks ID 2 (closest to banana ID 4) even if VLM guessed ID 3
    _, chosen_nearest, ev_nearest = resolve_task_on_scene_graph(
        parse_task("把离香蕉最近的苹果放进蓝色篮子"),
        sg,
        classes,
        vlm_selected_id=3,
        vlm_confidence=0.9,
        reasoning="vlm guessed id 3",
    )
    assert chosen_nearest.node_id == 2
    assert ev_nearest["selection_corrected"] is True
    assert ev_nearest["metric"] == "3d_world_euclidean_distance_m"

    # Leftmost banana picks ID 5
    _, chosen_left, _ = resolve_task_on_scene_graph(
        parse_task("把最左边的香蕉放进绿色篮子"),
        sg,
        classes,
        vlm_selected_id=4,
        vlm_confidence=0.9,
        reasoning="leftmost",
    )
    assert chosen_left.node_id == 5

    # Smaller apple left of banana picks ID 2 (ID 1 and 2 are left of ID 4; ID 2 is smaller)
    _, chosen_rel, _ = resolve_task_on_scene_graph(
        parse_task("把香蕉左边较小的苹果放进蓝色篮子"),
        sg,
        classes,
        vlm_selected_id=1,
        vlm_confidence=0.9,
        reasoning="smaller left of",
    )
    assert chosen_rel.node_id == 2


def test_build_scene_graph_on_real_mujoco_rgbd():
    env = MujocoFruitEnv(SimulationConfig(settle_steps=60), headless=True)
    try:
        env.reset(7)
        obs = env.observe()
        sg = build_scene_graph(obs, segmenter=None, config=SceneGraphConfig(refine_with_segmenter=False))
        # All 9 tabletop fruits should be recovered while bins and robot base are excluded.
        assert len(sg.nodes) == 9
        for node in sg.nodes:
            assert 0.10 <= node.centroid_world[0] <= 0.78
            assert -0.39 <= node.centroid_world[1] <= 0.39
            assert node.obb_volume_cm3 > 10.0
        som_img = render_som_image(obs.rgb, sg)
        assert som_img.shape == obs.rgb.shape and som_img.dtype == np.uint8
        assert not np.array_equal(som_img, obs.rgb)
        summary_text = sg.prompt_summary()
        assert "ID 1:" in summary_text and "ID 9:" in summary_text
    finally:
        env.close()


def test_table_supported_3d_obb_ranks_apple_sizes_monotonically():
    env = MujocoFruitEnv(SimulationConfig(settle_steps=60), headless=True)
    try:
        for seed in (1, 4, 7):
            env.reset(seed)
            obs = env.observe()
            gt = env.get_ground_truth_state(include_masks=False)
            sg = build_scene_graph(
                obs, segmenter=None, config=SceneGraphConfig(refine_with_segmenter=False)
            )
            gt_apples = {
                f["body_name"]: np.asarray(f["position_world"])
                for f in gt["fruits"]
                if f["fruit_class"] == "apple"
            }
            vols = {}
            for name, pos in gt_apples.items():
                matched = min(
                    sg.nodes,
                    key=lambda n: float(np.linalg.norm(np.asarray(n.centroid_world)[:2] - pos[:2])),
                )
                vols[name] = matched.obb_volume_cm3
            assert vols["apple_1"] < vols["apple_2"] < vols["apple_0"]
    finally:
        env.close()


def test_som_3d_closed_loop_pipeline_with_offline_gt_evaluation(tmp_path):
    env = MujocoFruitEnv(SimulationConfig(settle_steps=60, control_steps=90), headless=True)
    try:
        env.reset(7)
        command = "把最左边的香蕉放进绿色篮子"
        before_gt = env.get_ground_truth_state(include_masks=True)
        artifacts = RunArtifacts(tmp_path, command, seed=7, record_video=False)
        pipeline = ClosedLoopPipeline(
            vlm=HeuristicVLM(),
            segmenter=BoxSegmenter(SamConfig()),
            planner=CentroidGraspPlanner(env),
            robot=env,
            verifier=VisualVerifier(),
            artifacts=artifacts,
            max_attempts=2,
            grounding_mode="som_3d",
            scene_graph_config=SceneGraphConfig(refine_with_segmenter=False),
        )
        result = pipeline.run(command)
        after_gt = env.get_ground_truth_state(include_masks=False)
        report = evaluate_episode(command, before_gt, after_gt, result, run_dir=artifacts.path)

        assert result.status == PipelineState.DONE
        assert result.metrics["grounding_mode"] == "som_3d"
        assert (artifacts.path / "attempt_1_scene_graph.json").is_file()
        assert (artifacts.path / "attempt_1_som.png").is_file()
        assert (artifacts.path / "grounding_relation.json").is_file()
        expected = resolve_expected_targets(parse_task(command), before_gt)["expected_bodies"]
        assert report["grounding"]["matched_body"] in expected
        assert report["semantic_task_success"] is True
        assert report["false_positive"] is False
    finally:
        env.close()
