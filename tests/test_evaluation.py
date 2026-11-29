import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from graspfruit import batch
from graspfruit.config import SimulationConfig
from graspfruit.evaluation import evaluate_episode, fruit_in_bin, resolve_expected_targets
from graspfruit.models import ExecutionResult, PipelineState, VerificationEvidence
from graspfruit.simulation import BIN_EVAL_BOUNDS, MujocoFruitEnv
from graspfruit.task import parse_task


def _make_snapshot(fruits: list[dict], *, width: int = 100, height: int = 100) -> dict:
    return {
        "sim_time": 0.0,
        "image_width": width,
        "image_height": height,
        "intrinsics": np.eye(3).tolist(),
        "camera_to_world": np.eye(4).tolist(),
        "bin_bounds": {key.value: value for key, value in BIN_EVAL_BOUNDS.items()},
        "fruits": fruits,
    }


def _fruit(
    body_name: str,
    fruit_class: str,
    scale: float,
    pos: list[float],
    pixel_xy: list[float],
    bbox_xyxy: list[int] | None = None,
    mask: np.ndarray | None = None,
) -> dict:
    entry = {
        "body_name": body_name,
        "fruit_class": fruit_class,
        "scale": scale,
        "position_world": pos,
        "pixel_xy": pixel_xy,
        "bbox_xyxy": bbox_xyxy,
        "mask_pixels": int(mask.sum()) if mask is not None else 0,
    }
    if mask is not None:
        entry["mask"] = mask
    return entry


def test_resolve_expected_targets_covers_all_selectors():
    before = _make_snapshot(
        [
            _fruit("apple_0", "apple", 1.10, [0.22, -0.20, 0.08], [20.0, 50.0]),
            _fruit("apple_1", "apple", 0.86, [0.40, 0.00, 0.08], [45.0, 50.0]),
            _fruit("apple_2", "apple", 1.00, [0.60, 0.15, 0.08], [80.0, 50.0]),
            _fruit("banana_0", "banana", 1.00, [0.45, 0.02, 0.08], [55.0, 48.0]),
            _fruit("banana_1", "banana", 0.86, [0.20, 0.25, 0.08], [15.0, 30.0]),
        ]
    )

    assert resolve_expected_targets(parse_task("把最左边的香蕉放进绿色篮子"), before)[
        "expected_bodies"
    ] == ["banana_1"]
    assert resolve_expected_targets(parse_task("把最右边的苹果放进蓝色篮子"), before)[
        "expected_bodies"
    ] == ["apple_2"]
    assert resolve_expected_targets(parse_task("把较小的苹果放进蓝色篮子"), before)[
        "expected_bodies"
    ] == ["apple_1"]
    assert resolve_expected_targets(parse_task("把最小的苹果放进蓝色篮子"), before)[
        "expected_bodies"
    ] == ["apple_1"]
    assert resolve_expected_targets(parse_task("把离香蕉最近的苹果放进蓝色篮子"), before)[
        "expected_bodies"
    ] == ["apple_1"]
    assert resolve_expected_targets(parse_task("把香蕉左边较小的苹果放进蓝色篮子"), before)[
        "expected_bodies"
    ] == ["apple_1"]
    assert set(
        resolve_expected_targets(parse_task("把苹果放进蓝色篮子"), before)["expected_bodies"]
    ) == {"apple_0", "apple_1", "apple_2"}


def test_evaluate_episode_true_positive_and_iou_and_collateral(tmp_path: Path):
    mask_a0 = np.zeros((100, 100), dtype=bool)
    mask_a0[10:30, 10:30] = True
    mask_a1 = np.zeros((100, 100), dtype=bool)
    mask_a1[40:60, 40:60] = True

    before = _make_snapshot(
        [
            _fruit("apple_0", "apple", 1.10, [0.22, 0.0, 0.08], [20.0, 20.0], [10, 10, 30, 30], mask_a0),
            _fruit("apple_1", "apple", 0.86, [0.40, 0.0, 0.08], [50.0, 50.0], [40, 40, 60, 60], mask_a1),
        ]
    )
    # apple_1 placed into blue_bin; apple_0 disturbed by 1 cm (< 3 cm knock threshold)
    after = _make_snapshot(
        [
            _fruit("apple_0", "apple", 1.10, [0.23, 0.0, 0.08], [21.0, 20.0]),
            _fruit("apple_1", "apple", 0.86, [0.27, -0.50, 0.11], [10.0, 90.0]),
        ]
    )
    (tmp_path / "grounding.json").write_text(
        json.dumps({"bbox_norm": [0.40, 0.40, 0.60, 0.60]}), encoding="utf-8"
    )
    cv2.imwrite(str(tmp_path / "attempt_1_mask.png"), mask_a1.astype(np.uint8) * 255)

    result = ExecutionResult(
        status=PipelineState.DONE,
        command="把较小的苹果放进蓝色篮子",
        attempts=1,
        evidence=[
            VerificationEvidence(success=True, confidence=0.9, reason="pick"),
            VerificationEvidence(success=True, confidence=0.9, reason="place"),
        ],
        run_directory=str(tmp_path),
        metrics={"elapsed_seconds": 5.0, "mock_mode": False},
    )
    report = evaluate_episode(result.command, before, after, result, run_dir=tmp_path)
    assert report["semantic_task_success"] is True
    assert report["false_positive"] is False
    assert report["grounding"]["target_hit"] is True
    assert report["grounding"]["expected_iou"] == pytest.approx(1.0)
    assert report["segmentation"]["target_hit"] is True
    assert report["segmentation"]["expected_iou"] == pytest.approx(1.0)
    assert report["collateral"]["max_displacement_m"] == pytest.approx(0.01)
    assert report["collateral"]["knocked_count"] == 0
    assert report["failure_taxonomy"] == "success"


def test_evaluate_episode_detects_false_positive_when_wrong_fruit_placed(tmp_path: Path):
    before = _make_snapshot(
        [
            _fruit("apple_0", "apple", 1.10, [0.22, 0.0, 0.08], [20.0, 20.0], [10, 10, 30, 30]),
            _fruit("apple_1", "apple", 0.86, [0.40, 0.0, 0.08], [50.0, 50.0], [40, 40, 60, 60]),
        ]
    )
    # Wrong apple (apple_0, scale 1.10) was placed instead of apple_1 (scale 0.86)
    after = _make_snapshot(
        [
            _fruit("apple_0", "apple", 1.10, [0.27, -0.50, 0.11], [10.0, 90.0]),
            _fruit("apple_1", "apple", 0.86, [0.45, 0.0, 0.08], [55.0, 50.0]),
        ]
    )
    (tmp_path / "grounding.json").write_text(
        json.dumps({"bbox_norm": [0.10, 0.10, 0.30, 0.30]}), encoding="utf-8"
    )
    result = ExecutionResult(
        status=PipelineState.DONE,
        command="把较小的苹果放进蓝色篮子",
        attempts=1,
        evidence=[
            VerificationEvidence(success=True, confidence=0.9, reason="pick"),
            VerificationEvidence(success=True, confidence=0.9, reason="place"),
        ],
        run_directory=str(tmp_path),
        metrics={"elapsed_seconds": 5.0, "mock_mode": False},
    )
    report = evaluate_episode(result.command, before, after, result, run_dir=tmp_path)
    assert report["semantic_task_success"] is False
    assert report["false_positive"] is True
    assert report["grounding"]["target_hit"] is False
    assert report["placement"]["wrong_placed"] == ["apple_0"]
    assert report["collateral"]["knocked_count"] == 1
    assert report["failure_taxonomy"] == "fp_wrong_target_placed"


def test_batch_aggregates_offline_evaluation_json(tmp_path: Path):
    run_dir = tmp_path / "20261129-120000-seed0"
    run_dir.mkdir(parents=True)
    command = batch.CASES[0]
    (run_dir / "run.json").write_text(
        json.dumps({"seed": 0, "command": command, "created_at": 1.0}), encoding="utf-8"
    )
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "DONE",
                "command": command,
                "attempts": 1,
                "failure_stage": None,
                "reason": "",
                "evidence": [
                    {"success": True, "confidence": 0.9, "reason": "pick", "measurements": {}},
                    {"success": True, "confidence": 0.9, "reason": "place", "measurements": {}},
                ],
                "run_directory": str(run_dir),
                "metrics": {"elapsed_seconds": 10.0, "mock_mode": False},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "events.jsonl").write_text(
        json.dumps({"timestamp": 1.0, "state": "DONE", "attempt": 1, "message": "done", "details": {}})
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "scope": "offline_mujoco_ground_truth",
                "evaluatable": True,
                "semantic_task_success": True,
                "false_positive": False,
                "false_negative": False,
                "grounding": {"target_hit": True, "expected_iou": 0.85},
                "segmentation": {"target_hit": True, "expected_iou": 0.91},
                "collateral": {"max_displacement_m": 0.004, "knocked_count": 0},
                "failure_taxonomy": "success",
            }
        ),
        encoding="utf-8",
    )
    row = batch.collect_episode(tmp_path, 0, command, 0, mock_requested=False)
    assert row["semantic_review"] == "AUTO_GT_PASS"
    assert row["semantic_task_success"] is True
    summary = batch.summarize([row], mock_requested=False)
    sem = summary["semantic_review"]
    assert sem["status"] == "AUTO_GROUND_TRUTH"
    assert sem["reviewed"] == 1
    assert sem["successes"] == 1
    assert sem["grounding_accuracy"] == pytest.approx(1.0)
    assert sem["mean_sam_iou"] == pytest.approx(0.91)
    report_md = batch.format_markdown_report(summary)
    assert "GT Semantic Success" in report_md
    assert "`success`" in report_md


def test_mujoco_ground_truth_masks_and_renderer_restore():
    env = MujocoFruitEnv(SimulationConfig(settle_steps=60), headless=True)
    try:
        env.reset(7)
        gt = env.get_ground_truth_state(include_masks=True)
        assert len(gt["fruits"]) == 9
        for fruit in gt["fruits"]:
            assert fruit["mask_pixels"] > 80
            assert fruit["bbox_xyxy"] is not None
            assert fruit_in_bin(fruit["position_world"], gt["bin_bounds"]) is None
        # Verify segmentation rendering state was cleanly restored for normal RGB-D capture
        obs = env.observe()
        assert obs.rgb.dtype == np.uint8 and obs.rgb.shape == (480, 640, 3)
        assert np.isfinite(obs.depth_m).all()
        assert float(obs.depth_m.mean()) > 0.5
    finally:
        env.close()
