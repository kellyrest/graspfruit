"""Check simple nearest-fruit relations using detected image instances."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator

from .models import BinName, GroundingDecision

if TYPE_CHECKING:
    from .scene_graph import SceneGraph, SceneNode
    from .task import TaskSpec

FRUIT_NAMES = {"苹果": "apple", "香蕉": "banana", "鸭梨": "pear", "梨": "pear"}
FRUIT_ROUTES = {"apple": BinName.BLUE, "banana": BinName.GREEN, "pear": BinName.GREEN}
# The repository's fixed scene contains three instances of each fruit class.
# This is a scene-capacity prior, not a measurement of hidden object poses.
MAX_SCENE_INSTANCES_PER_CLASS = 3
INITIAL_SCENE_FRUIT_COUNTS = dict.fromkeys(FRUIT_ROUTES, MAX_SCENE_INSTANCES_PER_CLASS)
NEAREST_PATTERN = re.compile(r"(?:距离|离)(苹果|香蕉|鸭梨|梨)最近的(苹果|香蕉|鸭梨|梨)")
SIMPLE_COMMAND_PREFIXES = {"", "把", "请", "请把", "帮我", "帮我把", "请帮我", "请帮我把"}
SIMPLE_PLACE_SUFFIX = re.compile(
    r"(?:放(?:进|入|到)(?:蓝色|绿色|蓝|绿)(?:的)?(?:篮子|果篮|框)(?:里|中)?)?[。！!]?"
)


@dataclass(frozen=True)
class NearestRelation:
    target_name: str
    reference_name: str


def nearest_relation(command: str) -> NearestRelation | None:
    normalized = re.sub(r"\s+", "", command)
    if "最近" not in normalized:
        return None
    matches = list(NEAREST_PATTERN.finditer(normalized))
    if len(matches) != 1 or normalized.count("最近") != 1:
        raise ValueError("nearest relation requires the form 离<水果类别>最近的<水果类别>")
    match = matches[0]
    if (normalized[:match.start()] not in SIMPLE_COMMAND_PREFIXES or
            SIMPLE_PLACE_SUFFIX.fullmatch(normalized[match.end():]) is None):
        raise ValueError("nearest relation does not support extra qualifiers, negation or multiple commands")
    reference, target = match.groups()
    if FRUIT_NAMES[reference] == FRUIT_NAMES[target]:
        raise ValueError("nearest relation needs a distinct reference fruit class")
    return NearestRelation(FRUIT_NAMES[target], FRUIT_NAMES[reference])


class FruitInstance(BaseModel):
    target_name: Literal["apple", "banana", "pear"]
    bbox_norm: tuple[float, float, float, float]
    confidence: float = Field(ge=0, le=1)

    @field_validator("bbox_norm")
    @classmethod
    def valid_bbox(cls, box):
        x1, y1, x2, y2 = box
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in box) or x2 <= x1 or y2 <= y1:
            raise ValueError("instance bbox must be a positive-area normalized xyxy box")
        return box

    def pixel_center(self, width: int, height: int) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_norm
        return (x1 + x2) * width / 2, (y1 + y2) * height / 2


def box_iou(a, b) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def resolve_nearest(
    relation: NearestRelation,
    decision: GroundingDecision,
    raw_instances: Any,
    width: int,
    height: int,
    minimum_confidence: float = 0.35,
    expected_counts: dict[str, int] | None = None,
) -> tuple[GroundingDecision, dict]:
    if not isinstance(raw_instances, list) or not raw_instances:
        raise ValueError("nearest relation requires instances for every visible target/reference fruit")
    instances = [FruitInstance.model_validate(item) for item in raw_instances]
    relevant_names = {relation.target_name, relation.reference_name}
    relevant = [(i, item) for i, item in enumerate(instances) if item.target_name in relevant_names]
    for fruit_name in relevant_names:
        count = sum(item.target_name == fruit_name for _, item in relevant)
        if count > MAX_SCENE_INSTANCES_PER_CLASS:
            raise ValueError(f"too many {fruit_name} instances: this scene has at most 3 of each class")
        if expected_counts is not None and count != expected_counts.get(fruit_name):
            raise ValueError(
                f"incomplete {fruit_name} inventory: expected {expected_counts.get(fruit_name)} "
                f"instances in the fresh scene, got {count}; inspect the full image"
            )
    for index, item in relevant:
        if item.confidence < minimum_confidence:
            raise ValueError(f"instance {index} is uncertain; re-inspect the complete image")
    for position, (index, item) in enumerate(relevant):
        for other_index, other in relevant[:position]:
            if box_iou(item.bbox_norm, other.bbox_norm) > 0.75:
                raise ValueError(f"instances {other_index} and {index} appear duplicated or conflicting")
    targets = [(i, item) for i, item in relevant if item.target_name == relation.target_name]
    references = [(i, item) for i, item in relevant if item.target_name == relation.reference_name]
    if not targets or not references:
        raise ValueError("nearest relation is missing target or reference instances")

    distances = []
    for index, target in targets:
        target_center = target.pixel_center(width, height)
        distance, reference_index = min(
            (math.dist(target_center, reference.pixel_center(width, height)), ref_index)
            for ref_index, reference in references
        )
        distances.append({"instance_index": index, "reference_index": reference_index,
                          "distance_pixels": distance})
    distances.sort(key=lambda item: item["distance_pixels"])
    winner = distances[0]
    margin = distances[1]["distance_pixels"] - winner["distance_pixels"] if len(distances) > 1 else None
    ambiguity_threshold = max(3.0, winner["distance_pixels"] * 0.05)
    if margin is not None and margin <= ambiguity_threshold:
        raise ValueError(f"nearest target is ambiguous: margin {margin:.2f}px <= {ambiguity_threshold:.2f}px")

    selected = instances[winner["instance_index"]]
    corrected = (decision.target_name != relation.target_name or
                 box_iou(decision.bbox_norm, selected.bbox_norm) < 0.5)
    updated = decision.model_dump()
    updated.update(
        target_name=relation.target_name,
        destination=FRUIT_ROUTES[relation.target_name],
        bbox_norm=selected.bbox_norm,
        confidence=min(decision.confidence, selected.confidence),
        relation=f"nearest {relation.reference_name} by image-center distance",
        reasoning=(f"Compared all {len(targets)} detected {relation.target_name} instances against "
                   f"all {len(references)} detected {relation.reference_name} instances; "
                   f"selected instance {winner['instance_index']} at {winner['distance_pixels']:.2f}px."),
        attributes=[] if corrected else decision.attributes,
    )
    evidence = {
        "metric": "euclidean_pixel_center_distance",
        "inventory_scope": "model_reported_instances; partial omissions need image review",
        "expected_counts": {name: expected_counts[name] for name in relevant_names} if expected_counts else None,
        "target_name": relation.target_name,
        "reference_name": relation.reference_name,
        "image_width": width,
        "image_height": height,
        "instances": [item.model_dump(mode="json") for item in instances],
        "target_distances": distances,
        "selected_instance_index": winner["instance_index"],
        "selected_reference_index": winner["reference_index"],
        "margin_pixels": margin,
        "ambiguity_threshold_pixels": ambiguity_threshold,
        "vlm_bbox_norm": list(decision.bbox_norm),
        "selection_corrected": corrected,
    }
    return GroundingDecision.model_validate(updated), evidence


def resolve_task_on_scene_graph(
    task: TaskSpec,
    scene_graph: SceneGraph,
    node_classes: dict[int, str],
    vlm_selected_id: int | None,
    vlm_confidence: float,
    reasoning: str,
    expected_counts: dict[str, int] | None = None,
) -> tuple[GroundingDecision, SceneNode, dict[str, Any]]:
    """Neuro-symbolic 3D solver over a Set-of-Mark scene graph.

    The VLM provides semantic class labels for numbered 3D instances while
    deterministic 3D geometry resolves spatial and size selectors
    (leftmost, rightmost, smaller, smallest, nearest, smaller_left_of).
    """
    relevant_classes = {task.target_class}
    if task.reference_class:
        relevant_classes.add(task.reference_class)

    nodes_by_id = {node.node_id: node for node in scene_graph.nodes}
    normalized_classes: dict[int, str] = {}
    for raw_id, raw_cls in node_classes.items():
        node_id = int(raw_id)
        if node_id not in nodes_by_id:
            continue
        cls_name = str(raw_cls).strip().lower()
        if cls_name in ("apple", "banana", "pear", "other"):
            normalized_classes[node_id] = cls_name

    for fruit_name in relevant_classes:
        count = sum(cls == fruit_name for cls in normalized_classes.values())
        if count > MAX_SCENE_INSTANCES_PER_CLASS:
            raise ValueError(
                f"too many {fruit_name} nodes labeled ({count}); scene has at most {MAX_SCENE_INSTANCES_PER_CLASS}"
            )
        if (
            expected_counts is not None
            and task.selector not in ("any", "unsorted_tabletop")
            and count != expected_counts.get(fruit_name)
        ):
            raise ValueError(
                f"incomplete {fruit_name} inventory on scene graph: expected "
                f"{expected_counts.get(fruit_name)}, got {count}"
            )

    targets = [
        nodes_by_id[nid]
        for nid, cls in normalized_classes.items()
        if cls == task.target_class
    ]
    refs = (
        [
            nodes_by_id[nid]
            for nid, cls in normalized_classes.items()
            if cls == task.reference_class
        ]
        if task.reference_class
        else []
    )
    if not targets:
        raise ValueError(f"no scene graph node labeled as {task.target_class}")
    if task.reference_class and not refs:
        raise ValueError(f"no scene graph node labeled as reference {task.reference_class}")

    selector = task.selector
    ranking: list[dict[str, Any]] = []
    metric_name = "vlm_selection"
    relation_text = selector
    margin: float | None = None

    if selector in ("any", "unsorted_tabletop"):
        metric_name = "vlm_or_nearest_base_3d"
        if vlm_selected_id is not None and any(n.node_id == vlm_selected_id for n in targets):
            chosen = nodes_by_id[vlm_selected_id]
        else:
            chosen = min(targets, key=lambda n: n.distance_to_base_m)
        ranking = [
            {"node_id": n.node_id, "distance_to_base_m": round(n.distance_to_base_m, 4)}
            for n in sorted(targets, key=lambda n: n.distance_to_base_m)
        ]
    elif selector == "leftmost":
        metric_name = "image_u_min"
        ordered = sorted(targets, key=lambda n: n.center_xy[0])
        chosen = ordered[0]
        if len(ordered) > 1:
            margin = float(ordered[1].center_xy[0] - ordered[0].center_xy[0])
        ranking = [{"node_id": n.node_id, "center_u_px": round(n.center_xy[0], 2)} for n in ordered]
        relation_text = "leftmost by overhead image x"
    elif selector == "rightmost":
        metric_name = "image_u_max"
        ordered = sorted(targets, key=lambda n: n.center_xy[0], reverse=True)
        chosen = ordered[0]
        if len(ordered) > 1:
            margin = float(ordered[0].center_xy[0] - ordered[1].center_xy[0])
        ranking = [{"node_id": n.node_id, "center_u_px": round(n.center_xy[0], 2)} for n in ordered]
        relation_text = "rightmost by overhead image x"
    elif selector in ("smaller", "smallest"):
        metric_name = "3d_obb_volume_cm3"
        ordered = sorted(targets, key=lambda n: (n.obb_volume_cm3, n.pixel_area))
        chosen = ordered[0]
        if len(ordered) > 1:
            margin = float(ordered[1].obb_volume_cm3 - ordered[0].obb_volume_cm3)
        ranking = [
            {
                "node_id": n.node_id,
                "obb_volume_cm3": round(n.obb_volume_cm3, 2),
                "pixel_area": n.pixel_area,
            }
            for n in ordered
        ]
        relation_text = "smallest by RGB-D 3D OBB volume"
    elif selector == "nearest":
        metric_name = "3d_world_euclidean_distance_m"
        scored: list[tuple[float, int, SceneNode]] = []
        for target in targets:
            t_pos = target.centroid_world
            dist, ref_id = min(
                (
                    math.dist(t_pos, ref.centroid_world),
                    ref.node_id,
                )
                for ref in refs
            )
            scored.append((dist, ref_id, target))
        scored.sort(key=lambda item: item[0])
        best_dist, best_ref_id, chosen = scored[0]
        if len(scored) > 1:
            margin = float(scored[1][0] - best_dist)
            ambiguity = max(0.004, best_dist * 0.04)
            if margin <= ambiguity:
                raise ValueError(
                    f"nearest 3D target is ambiguous: margin {margin:.4f}m <= {ambiguity:.4f}m"
                )
        ranking = [
            {
                "node_id": node.node_id,
                "nearest_ref_id": ref_id,
                "distance_3d_m": round(dist, 4),
            }
            for dist, ref_id, node in scored
        ]
        relation_text = f"nearest {task.reference_class} (ID {best_ref_id}) by 3D distance ({best_dist:.3f}m)"
    elif selector == "smaller_left_of":
        metric_name = "3d_obb_volume_left_of_reference"
        max_ref_u = max(ref.center_xy[0] for ref in refs)
        left_pool = [n for n in targets if n.center_xy[0] < max_ref_u - 3.0]
        pool = left_pool if left_pool else targets
        ordered = sorted(pool, key=lambda n: (n.obb_volume_cm3, n.pixel_area))
        chosen = ordered[0]
        if len(ordered) > 1:
            margin = float(ordered[1].obb_volume_cm3 - ordered[0].obb_volume_cm3)
        ranking = [
            {
                "node_id": n.node_id,
                "center_u_px": round(n.center_xy[0], 2),
                "obb_volume_cm3": round(n.obb_volume_cm3, 2),
                "left_of_reference": n in left_pool,
            }
            for n in ordered
        ]
        relation_text = f"smallest 3D volume among {task.target_class} left of {task.reference_class}"
    else:
        chosen = targets[0]

    corrected = vlm_selected_id is not None and chosen.node_id != vlm_selected_id
    decision = GroundingDecision(
        target_name=task.target_class,
        attributes=[selector, f"som_id_{chosen.node_id}"],
        relation=relation_text,
        reasoning=(
            f"[SoM+3D] {reasoning.strip() or 'selected via 3D scene graph'}; "
            f"resolved node ID {chosen.node_id} via {metric_name}."
        ),
        bbox_norm=chosen.bbox_norm,
        destination=task.destination,
        confidence=max(0.0, min(1.0, float(vlm_confidence))),
    )
    evidence = {
        "mode": "som_3d_neuro_symbolic",
        "selector": selector,
        "metric": metric_name,
        "target_name": task.target_class,
        "reference_name": task.reference_class,
        "node_classes": {str(k): v for k, v in sorted(normalized_classes.items())},
        "vlm_selected_id": vlm_selected_id,
        "resolved_node_id": chosen.node_id,
        "selection_corrected": corrected,
        "margin": margin,
        "ranking": ranking,
    }
    return decision, chosen, evidence
