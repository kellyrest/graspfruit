"""Offline ground-truth evaluator using MuJoCo internal state after an episode.

Strict separation guarantee: this module is only invoked outside
``ClosedLoopPipeline.run()`` (before reset completes or after the episode
finishes) and never feeds privileged poses or masks into runtime perception,
planning or verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import ExecutionResult, PipelineState
from .relations import box_iou
from .task import TaskSpec, parse_task

COLLATERAL_KNOCK_THRESHOLD_M = 0.03
PIXEL_TIE_TOLERANCE = 4.0
SCALE_TIE_TOLERANCE = 0.01
DISTANCE_TIE_TOLERANCE_M = 0.005


def fruit_in_bin(
    position_world: list[float] | np.ndarray,
    bin_bounds: dict[str, dict[str, Any]],
) -> str | None:
    """Return the bin name containing ``position_world``, or ``None`` if outside all bins."""
    x, y, z = (float(position_world[0]), float(position_world[1]), float(position_world[2]))
    for bin_name, bounds in bin_bounds.items():
        cx, cy, _ = bounds["center"]
        hx, hy = bounds["half_xy"]
        z_min, z_max = bounds["z_range"]
        if abs(x - cx) <= hx and abs(y - cy) <= hy and z_min <= z <= z_max:
            return bin_name
    return None


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool, copy=False)
    b = mask_b.astype(bool, copy=False)
    if a.shape != b.shape:
        return 0.0
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b) / union)


def _pixel_u(fruit: dict[str, Any]) -> float:
    pixel = fruit.get("pixel_xy")
    if pixel is not None:
        return float(pixel[0])
    # Fallback for synthetic tests without projection: overhead +X aligns with +u.
    return float(fruit["position_world"][0])


def resolve_expected_targets(task: TaskSpec, before_gt: dict[str, Any]) -> dict[str, Any]:
    """Compute the ground-truth expected fruit instance(s) for ``task`` from ``before_gt``."""
    bin_bounds = before_gt["bin_bounds"]
    tabletop = [
        fruit
        for fruit in before_gt["fruits"]
        if fruit_in_bin(fruit["position_world"], bin_bounds) is None
    ]
    targets = [f for f in tabletop if f["fruit_class"] == task.target_class]
    refs = (
        [f for f in tabletop if f["fruit_class"] == task.reference_class]
        if task.reference_class
        else []
    )
    if not targets:
        return {
            "expected_bodies": [],
            "selector": task.selector,
            "criterion": "no tabletop candidate of target class",
            "candidates": [],
        }

    selector = task.selector
    if selector in ("any", "unsorted_tabletop"):
        expected = [f["body_name"] for f in targets]
        criterion = "any tabletop instance of target class"
    elif selector == "leftmost":
        min_u = min(_pixel_u(f) for f in targets)
        expected = [
            f["body_name"] for f in targets if _pixel_u(f) <= min_u + PIXEL_TIE_TOLERANCE
        ]
        criterion = f"minimum overhead pixel u (min_u={min_u:.2f})"
    elif selector == "rightmost":
        max_u = max(_pixel_u(f) for f in targets)
        expected = [
            f["body_name"] for f in targets if _pixel_u(f) >= max_u - PIXEL_TIE_TOLERANCE
        ]
        criterion = f"maximum overhead pixel u (max_u={max_u:.2f})"
    elif selector in ("smallest", "smaller"):
        min_scale = min(float(f["scale"]) for f in targets)
        expected = [
            f["body_name"]
            for f in targets
            if float(f["scale"]) <= min_scale + SCALE_TIE_TOLERANCE
        ]
        criterion = f"minimum physical scale (min_scale={min_scale:.3f})"
    elif selector == "nearest":
        if not refs:
            return {
                "expected_bodies": [],
                "selector": selector,
                "criterion": "no tabletop reference instances available",
                "candidates": [f["body_name"] for f in targets],
            }
        scored: list[tuple[float, str]] = []
        for target in targets:
            t_pos = np.asarray(target["position_world"], dtype=float)
            min_dist = min(
                float(np.linalg.norm(t_pos - np.asarray(ref["position_world"], dtype=float)))
                for ref in refs
            )
            scored.append((min_dist, target["body_name"]))
        best_dist = min(dist for dist, _ in scored)
        expected = [
            name for dist, name in scored if dist <= best_dist + DISTANCE_TIE_TOLERANCE_M
        ]
        criterion = f"minimum 3D world distance to {task.reference_class} ({best_dist:.4f}m)"
    elif selector == "smaller_left_of":
        if not refs:
            return {
                "expected_bodies": [],
                "selector": selector,
                "criterion": "no tabletop reference instances available",
                "candidates": [f["body_name"] for f in targets],
            }
        max_ref_u = max(_pixel_u(r) for r in refs)
        left_targets = [f for f in targets if _pixel_u(f) < max_ref_u - PIXEL_TIE_TOLERANCE]
        pool = left_targets if left_targets else targets
        min_scale = min(float(f["scale"]) for f in pool)
        expected = [
            f["body_name"]
            for f in pool
            if float(f["scale"]) <= min_scale + SCALE_TIE_TOLERANCE
        ]
        criterion = (
            f"smallest scale among {task.target_class} left of {task.reference_class} "
            f"(pool={len(pool)}, min_scale={min_scale:.3f})"
        )
    else:
        expected = [f["body_name"] for f in targets]
        criterion = f"fallback for unknown selector {selector}"

    return {
        "expected_bodies": expected,
        "selector": selector,
        "criterion": criterion,
        "candidates": [f["body_name"] for f in targets],
    }


def _load_grounding_bbox_norm(run_dir: Path | None) -> tuple[float, float, float, float] | None:
    if run_dir is None:
        return None
    path = run_dir / "grounding.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        box = payload.get("bbox_norm")
        if isinstance(box, list) and len(box) == 4:
            return tuple(float(v) for v in box)  # type: ignore[return-value]
    except (OSError, ValueError, TypeError):
        return None
    return None


def _load_latest_attempt_mask(run_dir: Path | None, attempts: int) -> np.ndarray | None:
    if run_dir is None or attempts <= 0:
        return None
    for attempt in range(attempts, 0, -1):
        mask_path = run_dir / f"attempt_{attempt}_mask.png"
        if mask_path.is_file():
            img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img > 127
    return None


def _classify_failure(
    result: ExecutionResult,
    *,
    semantic_success: bool,
    false_positive: bool,
    wrong_placed: list[str],
    grounding_hit: bool | None,
) -> str:
    if semantic_success and result.status == PipelineState.DONE:
        return "success"
    if false_positive:
        if wrong_placed:
            return "fp_wrong_target_placed"
        return "fp_target_not_in_bin"
    if semantic_success and result.status != PipelineState.DONE:
        return "fn_verified_failed_but_placed"
    stage = result.failure_stage
    reason = result.reason.lower()
    if stage == PipelineState.GROUND:
        return "grounding_error"
    if stage == PipelineState.SEGMENT:
        if "semantic" in reason:
            return "semantic_guard_reject"
        return "segmentation_error"
    if stage == PipelineState.PLAN_GRASP:
        return "grasp_plan_empty"
    if stage in (PipelineState.PICK, PipelineState.VERIFY_PICK):
        if grounding_hit is False:
            return "grounding_wrong_instance"
        return "pick_failed"
    if stage in (PipelineState.PLACE, PipelineState.VERIFY_PLACE):
        return "place_failed"
    if stage == PipelineState.FAILED and "safe return" in reason:
        return "safe_return_failed"
    return "other_failure"


def _strip_masks(snapshot: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(snapshot)
    cleaned["fruits"] = [
        {k: v for k, v in fruit.items() if k != "mask"}
        for fruit in snapshot.get("fruits", [])
    ]
    return cleaned


def evaluate_episode(
    command: str,
    before_gt: dict[str, Any],
    after_gt: dict[str, Any],
    result: ExecutionResult,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Produce a structured, JSON-serializable offline ground-truth evaluation."""
    try:
        task = parse_task(command)
    except ValueError as exc:
        return {
            "scope": "offline_mujoco_ground_truth",
            "evaluatable": False,
            "reason": f"unsupported task command: {exc}",
            "command": command,
            "runner_status": result.status.value,
            "semantic_task_success": False,
            "false_positive": False,
            "false_negative": False,
        }

    expected_info = resolve_expected_targets(task, before_gt)
    expected_bodies = set(expected_info["expected_bodies"])
    width = int(before_gt["image_width"])
    height = int(before_gt["image_height"])
    bin_bounds = before_gt["bin_bounds"]

    # 1. Grounding bbox IoU & instance hit
    pred_bbox_norm = _load_grounding_bbox_norm(run_dir)
    grounding_ious: dict[str, float] = {}
    matched_grounding_body: str | None = None
    grounding_best_iou: float | None = None
    grounding_expected_iou: float | None = None
    grounding_target_hit: bool | None = None
    if pred_bbox_norm is not None:
        for fruit in before_gt["fruits"]:
            gt_box = fruit.get("bbox_xyxy")
            if gt_box is None:
                continue
            gt_norm = (
                gt_box[0] / width,
                gt_box[1] / height,
                gt_box[2] / width,
                gt_box[3] / height,
            )
            grounding_ious[fruit["body_name"]] = float(box_iou(pred_bbox_norm, gt_norm))
        if grounding_ious:
            matched_grounding_body, grounding_best_iou = max(
                grounding_ious.items(), key=lambda kv: kv[1]
            )
            if grounding_best_iou < 0.1:
                matched_grounding_body = None
            expected_scores = [
                grounding_ious[name] for name in expected_bodies if name in grounding_ious
            ]
            grounding_expected_iou = max(expected_scores) if expected_scores else 0.0
            grounding_target_hit = matched_grounding_body in expected_bodies

    # 2. SAM mask IoU & instance hit
    pred_mask = _load_latest_attempt_mask(run_dir, result.attempts)
    sam_ious: dict[str, float] = {}
    matched_sam_body: str | None = None
    sam_best_iou: float | None = None
    sam_expected_iou: float | None = None
    sam_target_hit: bool | None = None
    if pred_mask is not None:
        for fruit in before_gt["fruits"]:
            gt_mask = fruit.get("mask")
            if gt_mask is None:
                continue
            sam_ious[fruit["body_name"]] = _mask_iou(pred_mask, gt_mask)
        if sam_ious:
            matched_sam_body, sam_best_iou = max(sam_ious.items(), key=lambda kv: kv[1])
            if sam_best_iou < 0.1:
                matched_sam_body = None
            expected_scores = [sam_ious[name] for name in expected_bodies if name in sam_ious]
            sam_expected_iou = max(expected_scores) if expected_scores else 0.0
            sam_target_hit = matched_sam_body in expected_bodies

    # 3. Physical placement & collateral disturbance
    before_by_name = {f["body_name"]: f for f in before_gt["fruits"]}
    after_by_name = {f["body_name"]: f for f in after_gt["fruits"]}
    newly_placed: dict[str, str] = {}
    displacements: dict[str, float] = {}
    for name, before_f in before_by_name.items():
        after_f = after_by_name[name]
        b_bin = fruit_in_bin(before_f["position_world"], bin_bounds)
        a_bin = fruit_in_bin(after_f["position_world"], bin_bounds)
        if b_bin is None and a_bin is not None:
            newly_placed[name] = a_bin
        dist = float(
            np.linalg.norm(
                np.asarray(after_f["position_world"], dtype=float)
                - np.asarray(before_f["position_world"], dtype=float)
            )
        )
        displacements[name] = dist if math.isfinite(dist) else 0.0

    expected_placed_in_dest = [
        name
        for name, placed_bin in newly_placed.items()
        if name in expected_bodies and placed_bin == task.destination.value
    ]
    wrong_placed = [
        name
        for name, placed_bin in newly_placed.items()
        if name not in expected_bodies or placed_bin != task.destination.value
    ]
    semantic_task_success = bool(expected_placed_in_dest) and not wrong_placed
    runner_done = result.status == PipelineState.DONE
    false_positive = runner_done and not semantic_task_success
    false_negative = (not runner_done) and semantic_task_success

    moved_primary = set(newly_placed.keys())
    if not moved_primary and matched_grounding_body is not None:
        moved_primary.add(matched_grounding_body)
    elif not moved_primary and expected_bodies:
        # When nothing was placed and grounding wasn't matched, exclude the single
        # most displaced expected target so collateral metrics measure neighbors.
        most_moved_expected = max(expected_bodies, key=lambda n: displacements.get(n, 0.0))
        moved_primary.add(most_moved_expected)

    collateral_displacements = {
        name: dist for name, dist in displacements.items() if name not in moved_primary
    }
    collateral_values = list(collateral_displacements.values())
    collateral_max = float(max(collateral_values)) if collateral_values else 0.0
    collateral_mean = float(np.mean(collateral_values)) if collateral_values else 0.0
    collateral_knocked = sum(v > COLLATERAL_KNOCK_THRESHOLD_M for v in collateral_values)

    taxonomy = _classify_failure(
        result,
        semantic_success=semantic_task_success,
        false_positive=false_positive,
        wrong_placed=wrong_placed,
        grounding_hit=grounding_target_hit,
    )

    return {
        "scope": "offline_mujoco_ground_truth",
        "evaluatable": True,
        "command": command,
        "task": {
            "target_class": task.target_class,
            "reference_class": task.reference_class,
            "selector": task.selector,
            "destination": task.destination.value,
        },
        "runner_status": result.status.value,
        "expected": expected_info,
        "grounding": {
            "matched_body": matched_grounding_body,
            "target_hit": grounding_target_hit,
            "best_iou": grounding_best_iou,
            "expected_iou": grounding_expected_iou,
        },
        "segmentation": {
            "matched_body": matched_sam_body,
            "target_hit": sam_target_hit,
            "best_iou": sam_best_iou,
            "expected_iou": sam_expected_iou,
        },
        "placement": {
            "newly_placed": newly_placed,
            "expected_placed_in_destination": expected_placed_in_dest,
            "wrong_placed": wrong_placed,
        },
        "semantic_task_success": semantic_task_success,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "collateral": {
            "max_displacement_m": collateral_max,
            "mean_displacement_m": collateral_mean,
            "knocked_count": collateral_knocked,
            "knock_threshold_m": COLLATERAL_KNOCK_THRESHOLD_M,
            "per_body_displacement_m": displacements,
        },
        "failure_taxonomy": taxonomy,
        "before_snapshot": _strip_masks(before_gt),
        "after_snapshot": _strip_masks(after_gt),
    }
