"""RGB-D 3D scene graph construction and Set-of-Mark (SoM) visual prompting.

This module extracts tabletop object instances purely from runtime RGB-D
observations (no privileged MuJoCo poses):
  1. Back-project metric depth into world coordinates and strip the tabletop
     plane as well as the blue/green bin volumes.
  2. Segment tabletop foreground proposals via 2D connectivity + 3D Euclidean
     clustering (cKDTree on voxelized points), then optionally refine each
     proposal with the already-loaded SAM2 segmenter.
  3. Compute 3D centroids, PCA oriented bounding box (OBB) extents/volume,
     and pairwise 3D distances to form a compact 3D scene graph.
  4. Render numbered Set-of-Mark (SoM) overlays so the VLM selects object IDs
     instead of regressing raw 2D coordinates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import depth_to_points, transform_points
from .models import Observation, PipelineError, SegmentationResult
from .protocols import Segmenter
from .scene_builder import TABLE_TOP_Z

ROBOT_BASE_WORLD = np.asarray([-0.30, 0.0, TABLE_TOP_Z], dtype=float)
# Known stationary bin footprints (center_x, center_y, outer_half_x, outer_half_y)
# including 1.2 cm wall thickness + 1 cm safety margin so bin rims never appear
# as tabletop grasp proposals.
EXCLUDED_BIN_FOOTPRINTS = (
    (0.27, -0.50, 0.15, 0.135),  # blue_bin
    (0.27, 0.50, 0.19, 0.165),   # green_bin
)
SOM_PALETTE_RGB = (
    (230, 57, 70),
    (29, 132, 181),
    (42, 157, 143),
    (233, 196, 106),
    (244, 162, 97),
    (155, 93, 229),
    (0, 187, 249),
    (241, 91, 181),
    (138, 201, 38),
    (255, 130, 67),
)


@dataclass(frozen=True)
class SceneGraphConfig:
    table_z_m: float = TABLE_TOP_Z
    height_above_table_m: float = 0.008
    max_object_z_m: float = 0.35
    workspace_x_min: float = 0.10
    workspace_x_max: float = 0.78
    workspace_y_min: float = -0.39
    workspace_y_max: float = 0.39
    min_cluster_pixels: int = 120
    min_cluster_points: int = 80
    voxel_size_m: float = 0.006
    cluster_radius_m: float = 0.018
    mask_nms_iou: float = 0.65
    refine_with_segmenter: bool = True


@dataclass
class SceneNode:
    node_id: int
    bbox_xyxy: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    centroid_world: tuple[float, float, float]
    obb_extents_m: tuple[float, float, float]
    obb_volume_cm3: float
    point_count: int
    pixel_area: int
    distance_to_base_m: float
    segmentation: SegmentationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "bbox_norm": [round(v, 5) for v in self.bbox_norm],
            "center_xy": [round(self.center_xy[0], 2), round(self.center_xy[1], 2)],
            "centroid_world": [round(v, 4) for v in self.centroid_world],
            "obb_extents_m": [round(v, 4) for v in self.obb_extents_m],
            "obb_volume_cm3": round(self.obb_volume_cm3, 2),
            "point_count": self.point_count,
            "pixel_area": self.pixel_area,
            "distance_to_base_m": round(self.distance_to_base_m, 4),
            "mask_quality": round(self.segmentation.quality, 4),
        }


@dataclass
class SceneGraph:
    nodes: list[SceneNode]
    image_width: int
    image_height: int
    pairwise_distances_m: dict[str, float]

    def node_by_id(self, node_id: int) -> SceneNode | None:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "node_count": len(self.nodes),
            "nodes": [node.to_dict() for node in self.nodes],
            "pairwise_distances_m": {
                key: round(val, 4) for key, val in self.pairwise_distances_m.items()
            },
        }

    def prompt_summary(self) -> str:
        """Compact tabular 3D summary passed to the VLM alongside the SoM image."""
        lines = [
            "检测到的桌面候选物体列表（编号对应图中数字标签，坐标为世界系米制，体积由 RGB-D 3D 点云估算）："
        ]
        for node in self.nodes:
            cx, cy, cz = node.centroid_world
            ext = node.obb_extents_m
            lines.append(
                f"- ID {node.node_id}: 图像中心=({node.center_xy[0]:.0f},{node.center_xy[1]:.0f}), "
                f"3D质心=({cx:.3f},{cy:.3f},{cz:.3f})m, "
                f"3D尺寸={ext[0]*100:.1f}x{ext[1]*100:.1f}x{ext[2]*100:.1f}cm, "
                f"估算体积={node.obb_volume_cm3:.1f}cm3"
            )
        return "\n".join(lines)


def _compute_pca_obb(
    points_world: np.ndarray,
    table_z_m: float = TABLE_TOP_Z,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Estimate robust table-supported 3D centroid, OBB extents (m), and volume (cm^3).

    Overhead RGB-D only observes the top surface of an object, so raw ``z_max - z_min``
    is sensitive to a few stray depth pixels near the mask silhouette.  Using 2D PCA
    on the horizontal XY footprint combined with the physical height above the
    supporting tabletop (``z_95 - table_z_m``) yields a volume that scales reliably
    with true 3D object size (``scale^3``).
    """
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) < 4:
        centroid = tuple(float(v) for v in pts.mean(axis=0))
        return centroid, (0.01, 0.01, 0.01), 1.0  # type: ignore[return-value]

    # Trim extreme silhouette depth outliers before computing centroid and extents.
    low = np.percentile(pts, 5, axis=0)
    high = np.percentile(pts, 95, axis=0)
    inliers = np.all((pts >= low) & (pts <= high), axis=1)
    core = pts[inliers] if int(inliers.sum()) >= 8 else pts

    centroid_arr = core.mean(axis=0)
    xy = core[:, :2] - centroid_arr[:2]
    cov_xy = np.cov(xy, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    order = np.argsort(eigvals)[::-1]
    axes_xy = eigvecs[:, order]
    proj_xy = xy @ axes_xy
    span_xy = np.percentile(proj_xy, 98, axis=0) - np.percentile(proj_xy, 2, axis=0)
    length_m = max(float(span_xy[0]), 0.01)
    width_m = max(float(span_xy[1]), 0.01)
    height_m = max(float(np.percentile(core[:, 2], 95)) - float(table_z_m), 0.01)

    extents_sorted = tuple(sorted((length_m, width_m, height_m), reverse=True))
    volume_cm3 = float(length_m * width_m * height_m * 1e6)
    centroid = (float(centroid_arr[0]), float(centroid_arr[1]), float(centroid_arr[2]))
    return centroid, extents_sorted, volume_cm3  # type: ignore[return-value]


def _euclidean_3d_subclusters(
    mask: np.ndarray,
    world_pts: np.ndarray,
    config: SceneGraphConfig,
) -> list[np.ndarray]:
    """Split a 2D foreground component into separated 3D clusters using cKDTree."""
    ys, xs = np.nonzero(mask)
    if len(xs) < config.min_cluster_pixels:
        return []
    pts = world_pts[ys, xs]
    voxel = max(config.voxel_size_m, 1e-3)
    voxel_coords = np.floor(pts / voxel).astype(np.int32)
    unique_voxels, inverse = np.unique(voxel_coords, axis=0, return_inverse=True)
    if len(unique_voxels) <= 1:
        return [mask]

    voxel_centers = (unique_voxels.astype(np.float64) + 0.5) * voxel
    tree = cKDTree(voxel_centers)
    neighbors = tree.query_ball_point(voxel_centers, r=config.cluster_radius_m)

    visited = np.zeros(len(unique_voxels), dtype=bool)
    voxel_labels = np.full(len(unique_voxels), -1, dtype=np.int32)
    cluster_id = 0
    for start in range(len(unique_voxels)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        while stack:
            curr = stack.pop()
            voxel_labels[curr] = cluster_id
            for nb in neighbors[curr]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        cluster_id += 1

    if cluster_id <= 1:
        return [mask]

    pixel_labels = voxel_labels[inverse]
    submasks: list[np.ndarray] = []
    for cid in range(cluster_id):
        sel = pixel_labels == cid
        if int(sel.sum()) < config.min_cluster_pixels:
            continue
        sub = np.zeros_like(mask, dtype=bool)
        sub[ys[sel], xs[sel]] = True
        submasks.append(sub)
    return submasks


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _segmentation_from_mask(mask: np.ndarray, depth_m: np.ndarray, quality: float = 0.85) -> SegmentationResult:
    area = int(np.count_nonzero(mask))
    valid = mask & np.isfinite(depth_m) & (depth_m > 0)
    valid_points = int(np.count_nonzero(valid))
    moments = cv2.moments(mask.astype(np.uint8))
    if moments["m00"] > 0:
        center = (round(moments["m10"] / moments["m00"]), round(moments["m01"] / moments["m00"]))
    else:
        ys, xs = np.nonzero(mask)
        center = (int(xs.mean()), int(ys.mean()))
    return SegmentationResult(
        mask=mask.astype(bool, copy=False),
        quality=float(np.clip(quality, 0.0, 1.0)),
        center_xy=center,
        valid_depth_points=valid_points,
        valid_depth_ratio=float(valid_points / max(area, 1)),
    )


def build_scene_graph(
    observation: Observation,
    segmenter: Segmenter | None = None,
    config: SceneGraphConfig | None = None,
) -> SceneGraph:
    """Build a 3D tabletop scene graph from an RGB-D observation."""
    cfg = config if config is not None else SceneGraphConfig()
    height, width = observation.depth_m.shape
    points_cam = depth_to_points(observation.depth_m, observation.intrinsics)
    valid_depth = (
        np.isfinite(observation.depth_m)
        & (observation.depth_m > 0.05)
        & (observation.depth_m < 2.5)
    )
    points_world = transform_points(points_cam, observation.camera_to_world)

    foreground = (
        valid_depth
        & (points_world[..., 0] >= cfg.workspace_x_min)
        & (points_world[..., 0] <= cfg.workspace_x_max)
        & (points_world[..., 1] >= cfg.workspace_y_min)
        & (points_world[..., 1] <= cfg.workspace_y_max)
        & (points_world[..., 2] > cfg.table_z_m + cfg.height_above_table_m)
        & (points_world[..., 2] < cfg.max_object_z_m)
    )
    for bx, by, bhx, bhy in EXCLUDED_BIN_FOOTPRINTS:
        in_bin = (
            (np.abs(points_world[..., 0] - bx) <= bhx)
            & (np.abs(points_world[..., 1] - by) <= bhy)
        )
        foreground &= ~in_bin
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), 8)
    proposal_masks: list[np.ndarray] = []
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) < cfg.min_cluster_pixels:
            continue
        comp = labels == label_id
        proposal_masks.extend(_euclidean_3d_subclusters(comp, points_world, cfg))

    refined: list[SegmentationResult] = []
    for proposal in proposal_masks:
        bbox = _bbox_from_mask(proposal)
        if bbox is None:
            continue
        seg: SegmentationResult | None = None
        if segmenter is not None and cfg.refine_with_segmenter:
            try:
                seg = segmenter.segment(observation, bbox)
            except PipelineError:
                seg = None
        if seg is None:
            seg = _segmentation_from_mask(proposal, observation.depth_m)
        if int(np.count_nonzero(seg.mask & valid_depth)) < cfg.min_cluster_points:
            continue
        refined.append(seg)

    # Deduplicate overlapping refined masks (keep higher quality first).
    refined.sort(key=lambda item: (item.quality, int(item.mask.sum())), reverse=True)
    kept: list[SegmentationResult] = []
    for seg in refined:
        if any(_mask_iou(seg.mask, existing.mask) > cfg.mask_nms_iou for existing in kept):
            continue
        kept.append(seg)

    raw_nodes: list[SceneNode] = []
    erode_kernel = np.ones((3, 3), np.uint8)
    for seg in kept:
        bbox = _bbox_from_mask(seg.mask)
        if bbox is None:
            continue
        # Erode 1 px and keep points above the tabletop plane to suppress
        # silhouette depth-flying pixels when estimating 3D centroid and OBB.
        inner_mask = cv2.erode(seg.mask.astype(np.uint8), erode_kernel, iterations=1) > 0
        above_table = points_world[..., 2] > cfg.table_z_m + cfg.height_above_table_m
        obj_mask = inner_mask & valid_depth & above_table
        if int(np.count_nonzero(obj_mask)) < 30:
            obj_mask = seg.mask & valid_depth & above_table
        if int(np.count_nonzero(obj_mask)) < 30:
            obj_mask = seg.mask & valid_depth
        obj_points = points_world[obj_mask]
        if len(obj_points) < min(30, cfg.min_cluster_points):
            continue
        centroid, extents, volume_cm3 = _compute_pca_obb(obj_points, table_z_m=cfg.table_z_m)
        x1, y1, x2, y2 = bbox
        bbox_norm = (x1 / width, y1 / height, x2 / width, y2 / height)
        center_xy = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        dist_base = float(
            math.hypot(centroid[0] - ROBOT_BASE_WORLD[0], centroid[1] - ROBOT_BASE_WORLD[1])
        )
        raw_nodes.append(
            SceneNode(
                node_id=0,
                bbox_xyxy=bbox,
                bbox_norm=bbox_norm,
                center_xy=center_xy,
                centroid_world=centroid,
                obb_extents_m=extents,
                obb_volume_cm3=volume_cm3,
                point_count=len(obj_points),
                pixel_area=int(np.count_nonzero(seg.mask)),
                distance_to_base_m=dist_base,
                segmentation=seg,
            )
        )

    # Deterministic left-to-right, top-to-bottom numbering for readable SoM tags.
    raw_nodes.sort(key=lambda n: (round(n.center_xy[0] / 30.0), n.center_xy[1], n.center_xy[0]))
    for idx, node in enumerate(raw_nodes, start=1):
        node.node_id = idx

    pairwise: dict[str, float] = {}
    for i, node_a in enumerate(raw_nodes):
        pos_a = np.asarray(node_a.centroid_world, dtype=float)
        for node_b in raw_nodes[i + 1 :]:
            pos_b = np.asarray(node_b.centroid_world, dtype=float)
            pairwise[f"{node_a.node_id}-{node_b.node_id}"] = float(np.linalg.norm(pos_a - pos_b))

    return SceneGraph(
        nodes=raw_nodes,
        image_width=width,
        image_height=height,
        pairwise_distances_m=pairwise,
    )


def render_som_image(rgb: np.ndarray, scene_graph: SceneGraph) -> np.ndarray:
    """Render non-occluding Set-of-Mark (SoM) callout badges onto a copy of ``rgb``.

    Uses thin neutral contours (never red/yellow/green, which would bias fruit
    classification) and places compact numbered badges outside each object's
    bounding box with a leader line so small fruits remain 100% unobstructed.
    """
    canvas = rgb.copy()
    height, width = canvas.shape[:2]
    occupied: list[tuple[int, int, int, int]] = [node.bbox_xyxy for node in scene_graph.nodes]
    # Reserve bin regions roughly so badges don't sit on bin rims.
    occupied.extend([(210, 20, 360, 145), (225, 345, 345, 460)])

    def _overlaps(box: tuple[int, int, int, int]) -> bool:
        ax1, ay1, ax2, ay2 = box
        for bx1, by1, bx2, by2 in occupied:
            if ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1:
                return True
        return False

    for node in scene_graph.nodes:
        contours, _ = cv2.findContours(
            node.segmentation.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (45, 45, 45), 1, cv2.LINE_AA)

        label = str(node.node_id)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness = 0.48, 1
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        pad = 3
        bw, bh = tw + 2 * pad, th + 2 * pad

        x1, y1, x2, y2 = node.bbox_xyxy
        cx, cy = round(node.center_xy[0]), round(node.center_xy[1])
        gap = 12
        # Candidate badge top-left positions around the object (outside its bbox).
        candidates = [
            (x1 - bw - gap, cy - bh // 2),      # left
            (x2 + gap, cy - bh // 2),           # right
            (cx - bw // 2, y1 - bh - gap),      # top
            (cx - bw // 2, y2 + gap),           # bottom
            (x1 - bw - gap, y1 - bh - gap),     # top-left
            (x2 + gap, y1 - bh - gap),          # top-right
            (x1 - bw - gap, y2 + gap),          # bottom-left
            (x2 + gap, y2 + gap),               # bottom-right
        ]
        chosen_box = None
        for bx1, by1 in candidates:
            bx1 = max(4, min(width - bw - 4, bx1))
            by1 = max(4, min(height - bh - 4, by1))
            box = (bx1, by1, bx1 + bw, by1 + bh)
            if not _overlaps(box):
                chosen_box = box
                break
        if chosen_box is None:
            bx1 = max(4, min(width - bw - 4, x1 - bw - 6))
            by1 = max(4, min(height - bh - 4, y1 - bh - 6))
            chosen_box = (bx1, by1, bx1 + bw, by1 + bh)

        occupied.append(chosen_box)
        bx1, by1, bx2, by2 = chosen_box
        badge_cx, badge_cy = (bx1 + bx2) // 2, (by1 + by2) // 2
        # Leader line from badge center to nearest point on object bbox edge
        anchor_x = max(x1, min(x2, badge_cx))
        anchor_y = max(y1, min(y2, badge_cy))
        cv2.line(canvas, (badge_cx, badge_cy), (anchor_x, anchor_y), (25, 25, 25), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (245, 245, 245), 1)
        cv2.putText(
            canvas, label, (bx1 + pad, by2 - pad - 1), font, scale, (255, 255, 255), thickness, cv2.LINE_AA
        )
    return canvas
