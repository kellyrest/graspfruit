"""3D collision checking, 6-DOF RRT-Connect motion planning and trajectory smoothing.

This module implements collision-free joint-space planning for the UR5e +
Robotiq 2F-85 robot without leaking privileged MuJoCo fruit poses:
  - Static environment obstacles (table, floor, blue/green bins) and robot
    self-collisions are checked via MuJoCo's exact geometry engine on an
    isolated scratch ``MjData`` buffer (fruit collision geoms are explicitly
    ignored during planning).
  - Dynamic tabletop obstacles (non-target fruit or clutter) are supplied as
    3D bounding boxes reconstructed from runtime RGB-D perception (e.g.
    ``SceneGraph``), checked against robot wrist/gripper/forearm collision
    spheres plus an optional held-object safety envelope.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned 3D obstacle box in world coordinates (metres)."""

    center: np.ndarray
    half_extents: np.ndarray
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", np.asarray(self.center, dtype=float).reshape(3))
        object.__setattr__(
            self, "half_extents", np.maximum(np.asarray(self.half_extents, dtype=float).reshape(3), 1e-4)
        )

    @classmethod
    def from_scene_node(cls, node: Any, margin_m: float = 0.012) -> ObstacleBox:
        """Create an inflated world-frame AABB from a perceived ``SceneNode``."""
        center = np.asarray(node.centroid_world, dtype=float)
        # obb_extents_m holds full (length, width, height) extents. Because the
        # OBB may be rotated in XY, bound its horizontal footprint conservatively
        # using the major XY extent while keeping vertical half-height accurate.
        extents = np.asarray(node.obb_extents_m, dtype=float)
        xy_half = 0.5 * float(max(extents[0], extents[1])) + margin_m
        z_half = 0.5 * float(extents[2]) + margin_m
        half = np.asarray([xy_half, xy_half, z_half], dtype=float)
        return cls(center=center, half_extents=half, label=f"scene_node_{node.node_id}")

    def intersects_sphere(self, point: np.ndarray, radius: float) -> bool:
        """Return True if the sphere ``(point, radius)`` intersects this box."""
        lower = self.center - self.half_extents
        upper = self.center + self.half_extents
        closest = np.clip(point, lower, upper)
        diff = point - closest
        return float(np.dot(diff, diff)) < float(radius * radius)


@dataclass
class PlanningStats:
    """Diagnostics recorded for a single joint-space motion plan."""

    method: str
    success: bool
    used_rrt: bool = False
    collision_checks: int = 0
    raw_waypoints: int = 0
    smoothed_waypoints: int = 0
    raw_path_length_rad: float = 0.0
    smoothed_path_length_rad: float = 0.0
    planning_time_s: float = 0.0
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        reduction = 0.0
        if self.raw_path_length_rad > 1e-6:
            reduction = max(
                0.0,
                (self.raw_path_length_rad - self.smoothed_path_length_rad) / self.raw_path_length_rad,
            )
        return {
            "method": self.method,
            "success": self.success,
            "used_rrt": self.used_rrt,
            "collision_checks": self.collision_checks,
            "raw_waypoints": self.raw_waypoints,
            "smoothed_waypoints": self.smoothed_waypoints,
            "raw_path_length_rad": round(self.raw_path_length_rad, 4),
            "smoothed_path_length_rad": round(self.smoothed_path_length_rad, 4),
            "path_length_reduction_ratio": round(reduction, 4),
            "planning_time_s": round(self.planning_time_s, 4),
            "failure_reason": self.failure_reason,
        }


def minimum_jerk_scale(alpha: float) -> float:
    """Quintic minimum-jerk polynomial on [0, 1] with zero endpoint vel/acc."""
    a = float(np.clip(alpha, 0.0, 1.0))
    return a * a * a * (10.0 + a * (-15.0 + 6.0 * a))


def path_length_l2(waypoints: list[np.ndarray]) -> float:
    """Total Euclidean length of a joint-space polyline (radians)."""
    if len(waypoints) < 2:
        return 0.0
    return float(
        sum(np.linalg.norm(waypoints[i + 1] - waypoints[i]) for i in range(len(waypoints) - 1))
    )


def sample_joint_trajectory(
    waypoints: list[np.ndarray],
    timestep: float,
    max_joint_speed_rad_s: float = 1.0,
    min_segment_steps: int = 1,
) -> list[np.ndarray]:
    """Time-parameterise a joint-space path with minimum-jerk segments.

    Peak derivative of the quintic minimum-jerk profile is 1.875, so each
    segment's duration is scaled to bound the peak commanded joint speed by
    ``max_joint_speed_rad_s``.
    """
    if not waypoints:
        return []
    if len(waypoints) == 1:
        return [np.asarray(waypoints[0], dtype=float).copy()]

    speed = max(float(max_joint_speed_rad_s), 0.1)
    samples: list[np.ndarray] = []
    for seg_idx in range(len(waypoints) - 1):
        q0 = np.asarray(waypoints[seg_idx], dtype=float)
        q1 = np.asarray(waypoints[seg_idx + 1], dtype=float)
        delta = float(np.max(np.abs(q1 - q0)))
        # Quintic peak derivative = 15 / 8 = 1.875.
        steps = max(min_segment_steps, int(np.ceil(1.875 * delta / (speed * timestep))))
        start_idx = 0 if seg_idx == 0 else 1
        for step in range(start_idx, steps + 1):
            s = minimum_jerk_scale(step / steps)
            samples.append(q0 + s * (q1 - q0))
    return samples


class RobotCollisionChecker:
    """Full-link MuJoCo collision checker + perceived 3D obstacle checker.

    Strictly ignores MuJoCo fruit collision geoms so runtime planning never
    accesses privileged simulation ground truth.
    """

    def __init__(
        self,
        mj_module: Any,
        model: Any,
        planning_data: Any,
        arm_qpos: np.ndarray,
        arm_ranges: np.ndarray,
        site_id: int,
        ignored_geom_ids: set[int] | None = None,
        penetration_tolerance_m: float = 0.0025,
    ) -> None:
        self.mj = mj_module
        self.model = model
        self.data = planning_data
        self.arm_qpos = np.asarray(arm_qpos, dtype=int)
        self.arm_ranges = np.asarray(arm_ranges, dtype=float)
        self.site_id = int(site_id)
        self.ignored_geom_ids = set(ignored_geom_ids or ())
        self.penetration_tolerance_m = float(penetration_tolerance_m)
        self.check_count = 0

        self.robot_body_ids = self._collect_robot_bodies()
        self.robot_geom_ids = {
            gid
            for gid in range(model.ngeom)
            if int(model.geom_bodyid[gid]) in self.robot_body_ids
            and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0)
        }
        self.base_body_id = int(mj_module.mj_name2id(model, mj_module.mjtObj.mjOBJ_BODY, "base"))
        self.table_geom_id = int(mj_module.mj_name2id(model, mj_module.mjtObj.mjOBJ_GEOM, "table"))
        self.floor_geom_id = int(mj_module.mj_name2id(model, mj_module.mjtObj.mjOBJ_GEOM, "floor"))

        # Bodies belonging to the 2F-85 4-bar linkage can touch internally at
        # extreme open/close states; exclude pure internal gripper-to-gripper
        # pairs from flagging false self-collisions while keeping all arm-arm
        # and gripper-arm self-collisions active.
        self.gripper_body_ids = {
            bid
            for bid in self.robot_body_ids
            if (mj_module.mj_id2name(model, mj_module.mjtObj.mjOBJ_BODY, bid) or "").startswith(
                "gripper_"
            )
        }

        # Collision spheres attached to key distal links for fast, exact checks
        # against perceived RGB-D 3D obstacle boxes.
        self._sphere_bodies: list[tuple[int, float]] = []
        for body_name, radius in (
            ("gripper_left_pad", 0.016),
            ("gripper_right_pad", 0.016),
            ("gripper_base", 0.042),
            ("wrist_3_link", 0.042),
            ("wrist_2_link", 0.046),
            ("wrist_1_link", 0.046),
        ):
            bid = int(mj_module.mj_name2id(model, mj_module.mjtObj.mjOBJ_BODY, body_name))
            if bid >= 0:
                self._sphere_bodies.append((bid, radius))

    def _collect_robot_bodies(self) -> set[int]:
        base_id = int(self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, "base"))
        if base_id < 0:
            return set()
        bodies = {base_id}
        changed = True
        while changed:
            changed = False
            for bid in range(self.model.nbody):
                if bid not in bodies and int(self.model.body_parentid[bid]) in bodies:
                    bodies.add(bid)
                    changed = True
        return bodies

    def sync_base_state(self, live_data: Any) -> None:
        """Copy non-arm DOFs (e.g. current gripper state) into scratch data."""
        self.data.qpos[:] = live_data.qpos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = live_data.ctrl

    def _within_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.arm_ranges[:, 0] - 1e-6) and np.all(q <= self.arm_ranges[:, 1] + 1e-6))

    def diagnose_collision(
        self,
        q: np.ndarray,
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox] = (),
        held_radius_m: float = 0.0,
    ) -> str | None:
        """Return None if ``q`` is collision-free, else a short diagnostic string."""
        self.check_count += 1
        q_arr = np.asarray(q, dtype=float)
        if not np.isfinite(q_arr).all() or not self._within_limits(q_arr):
            return "joint_limit_violation"

        self.data.qpos[self.arm_qpos] = q_arr
        self.mj.mj_forward(self.model, self.data)

        for idx in range(int(self.data.ncon)):
            contact = self.data.contact[idx]
            if float(contact.dist) >= -self.penetration_tolerance_m:
                continue
            g1 = int(contact.geom1)
            g2 = int(contact.geom2)
            # Explicitly ignore privileged fruit geoms during planning.
            if g1 in self.ignored_geom_ids or g2 in self.ignored_geom_ids:
                continue
            in_r1 = g1 in self.robot_geom_ids
            in_r2 = g2 in self.robot_geom_ids
            if not (in_r1 or in_r2):
                continue
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            # Ignore benign internal contacts inside the 4-bar gripper linkage.
            if b1 in self.gripper_body_ids and b2 in self.gripper_body_ids:
                continue
            # Ignore robot base flange resting on the mounting table.
            if (b1 == self.base_body_id and g2 in (self.table_geom_id, self.floor_geom_id)) or (
                b2 == self.base_body_id and g1 in (self.table_geom_id, self.floor_geom_id)
            ):
                continue
            name1 = self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_BODY, b1) or f"body_{b1}"
            name2 = self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_BODY, b2) or f"body_{b2}"
            return f"mujoco_collision({name1}<->{name2}, depth={-float(contact.dist):.4f}m)"

        if obstacles:
            tcp_pos = self.data.site_xpos[self.site_id]
            tcp_radius = max(0.020, float(held_radius_m))
            for obs in obstacles:
                if obs.intersects_sphere(tcp_pos, tcp_radius):
                    return f"obstacle_collision(tcp<->{obs.label or 'box'})"
                for bid, radius in self._sphere_bodies:
                    if obs.intersects_sphere(self.data.xpos[bid], radius):
                        bname = (
                            self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_BODY, bid)
                            or f"body_{bid}"
                        )
                        return f"obstacle_collision({bname}<->{obs.label or 'box'})"
        return None

    def is_state_valid(
        self,
        q: np.ndarray,
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox] = (),
        held_radius_m: float = 0.0,
    ) -> bool:
        return self.diagnose_collision(q, obstacles=obstacles, held_radius_m=held_radius_m) is None

    def is_segment_valid(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        step_rad: float = 0.045,
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox] = (),
        held_radius_m: float = 0.0,
        skip_start: bool = False,
    ) -> bool:
        q0 = np.asarray(q0, dtype=float)
        q1 = np.asarray(q1, dtype=float)
        dist = float(np.linalg.norm(q1 - q0))
        steps = max(1, int(np.ceil(dist / max(step_rad, 1e-3))))
        start_i = 1 if skip_start else 0
        for i in range(start_i, steps + 1):
            alpha = i / steps
            q = q0 + alpha * (q1 - q0)
            if not self.is_state_valid(q, obstacles=obstacles, held_radius_m=held_radius_m):
                return False
        return True


@dataclass
class RRTConnectConfig:
    step_size_rad: float = 0.24
    collision_check_step_rad: float = 0.045
    max_iterations: int = 800
    timeout_seconds: float = 1.5
    goal_bias: float = 0.12
    local_box_bias: float = 0.65
    local_box_padding_rad: float = 0.90
    shortcut_attempts: int = 60
    seed: int = 42


@dataclass
class RRTConnectPlanner:
    """Bidirectional RRT-Connect planner in 6-DOF UR5e joint space."""

    checker: RobotCollisionChecker
    config: RRTConnectConfig = field(default_factory=RRTConnectConfig)

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox] = (),
        held_radius_m: float = 0.0,
        seed: int | None = None,
    ) -> tuple[list[np.ndarray] | None, PlanningStats]:
        started = time.perf_counter()
        checks_before = self.checker.check_count
        start = np.asarray(q_start, dtype=float).copy()
        goal = np.asarray(q_goal, dtype=float).copy()

        goal_diag = self.checker.diagnose_collision(
            goal, obstacles=obstacles, held_radius_m=held_radius_m
        )
        if goal_diag is not None:
            return None, PlanningStats(
                method="rrt_connect",
                success=False,
                collision_checks=self.checker.check_count - checks_before,
                planning_time_s=time.perf_counter() - started,
                failure_reason=f"goal_in_collision: {goal_diag}",
            )

        # Fast path: check straight joint-space segment first.
        if self.checker.is_segment_valid(
            start,
            goal,
            step_rad=self.config.collision_check_step_rad,
            obstacles=obstacles,
            held_radius_m=held_radius_m,
            skip_start=True,
        ):
            direct = [start, goal]
            length = path_length_l2(direct)
            return direct, PlanningStats(
                method="rrt_connect",
                success=True,
                used_rrt=False,
                collision_checks=self.checker.check_count - checks_before,
                raw_waypoints=2,
                smoothed_waypoints=2,
                raw_path_length_rad=length,
                smoothed_path_length_rad=length,
                planning_time_s=time.perf_counter() - started,
            )

        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        low_global = self.checker.arm_ranges[:, 0]
        high_global = self.checker.arm_ranges[:, 1]
        pad = self.config.local_box_padding_rad
        low_local = np.maximum(low_global, np.minimum(start, goal) - pad)
        high_local = np.minimum(high_global, np.maximum(start, goal) + pad)

        tree_a_nodes: list[np.ndarray] = [start]
        tree_a_parents: list[int] = [-1]
        tree_b_nodes: list[np.ndarray] = [goal]
        tree_b_parents: list[int] = [-1]
        swapped = False

        raw_path: list[np.ndarray] | None = None
        for _ in range(self.config.max_iterations):
            if time.perf_counter() - started > self.config.timeout_seconds:
                break
            draw = float(rng.random())
            if draw < self.config.goal_bias:
                q_rand = tree_b_nodes[0]
            elif draw < self.config.goal_bias + self.config.local_box_bias:
                q_rand = rng.uniform(low_local, high_local)
            else:
                # Sample within practical tabletop working envelope around joint ranges.
                q_rand = rng.uniform(
                    np.maximum(low_global, -np.pi),
                    np.minimum(high_global, np.pi),
                )

            status_a, new_a_idx = self._extend(
                tree_a_nodes, tree_a_parents, q_rand, obstacles, held_radius_m
            )
            if status_a != "trapped":
                q_target = tree_a_nodes[new_a_idx]
                status_b, new_b_idx = self._connect(
                    tree_b_nodes, tree_b_parents, q_target, obstacles, held_radius_m
                )
                if status_b == "reached":
                    path_a = self._trace(tree_a_nodes, tree_a_parents, new_a_idx)
                    path_b = self._trace(tree_b_nodes, tree_b_parents, new_b_idx)
                    if not swapped:
                        raw_path = path_a + list(reversed(path_b[:-1]))
                    else:
                        raw_path = path_b + list(reversed(path_a[:-1]))
                    break

            tree_a_nodes, tree_b_nodes = tree_b_nodes, tree_a_nodes
            tree_a_parents, tree_b_parents = tree_b_parents, tree_a_parents
            swapped = not swapped

        if raw_path is None:
            return None, PlanningStats(
                method="rrt_connect",
                success=False,
                used_rrt=True,
                collision_checks=self.checker.check_count - checks_before,
                planning_time_s=time.perf_counter() - started,
                failure_reason="rrt_connect_no_collision_free_path",
            )

        raw_length = path_length_l2(raw_path)
        smoothed = self._shortcut_smooth(raw_path, obstacles, held_radius_m, rng)
        smoothed_length = path_length_l2(smoothed)
        return smoothed, PlanningStats(
            method="rrt_connect",
            success=True,
            used_rrt=True,
            collision_checks=self.checker.check_count - checks_before,
            raw_waypoints=len(raw_path),
            smoothed_waypoints=len(smoothed),
            raw_path_length_rad=raw_length,
            smoothed_path_length_rad=smoothed_length,
            planning_time_s=time.perf_counter() - started,
        )

    def _nearest_index(self, nodes: list[np.ndarray], q: np.ndarray) -> int:
        arr = np.asarray(nodes, dtype=float)
        dists = np.linalg.norm(arr - q, axis=1)
        return int(np.argmin(dists))

    def _extend(
        self,
        nodes: list[np.ndarray],
        parents: list[int],
        q_target: np.ndarray,
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox],
        held_radius_m: float,
    ) -> tuple[str, int]:
        nearest_idx = self._nearest_index(nodes, q_target)
        q_near = nodes[nearest_idx]
        diff = q_target - q_near
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6:
            return "reached", nearest_idx
        if dist <= self.config.step_size_rad:
            q_new = q_target.copy()
            outcome = "reached"
        else:
            q_new = q_near + (self.config.step_size_rad / dist) * diff
            outcome = "advanced"

        if not self.checker.is_segment_valid(
            q_near,
            q_new,
            step_rad=self.config.collision_check_step_rad,
            obstacles=obstacles,
            held_radius_m=held_radius_m,
            skip_start=True,
        ):
            return "trapped", -1
        nodes.append(q_new)
        parents.append(nearest_idx)
        return outcome, len(nodes) - 1

    def _connect(
        self,
        nodes: list[np.ndarray],
        parents: list[int],
        q_target: np.ndarray,
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox],
        held_radius_m: float,
    ) -> tuple[str, int]:
        last_idx = -1
        for _ in range(40):
            status, idx = self._extend(nodes, parents, q_target, obstacles, held_radius_m)
            if status == "trapped":
                return "trapped", last_idx
            last_idx = idx
            if status == "reached":
                return "reached", idx
        return "advanced", last_idx

    @staticmethod
    def _trace(nodes: list[np.ndarray], parents: list[int], leaf_idx: int) -> list[np.ndarray]:
        path: list[np.ndarray] = []
        idx = leaf_idx
        while idx != -1:
            path.append(nodes[idx])
            idx = parents[idx]
        path.reverse()
        return path

    def _shortcut_smooth(
        self,
        path: list[np.ndarray],
        obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox],
        held_radius_m: float,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        if len(path) <= 2:
            return list(path)
        # Pass 1: greedy forward pruning removes unnecessary intermediate nodes.
        pruned: list[np.ndarray] = [path[0]]
        cursor = 0
        while cursor < len(path) - 1:
            jumped = cursor + 1
            for candidate in range(len(path) - 1, cursor + 1, -1):
                if self.checker.is_segment_valid(
                    path[cursor],
                    path[candidate],
                    step_rad=self.config.collision_check_step_rad,
                    obstacles=obstacles,
                    held_radius_m=held_radius_m,
                    skip_start=True,
                ):
                    jumped = candidate
                    break
            pruned.append(path[jumped])
            cursor = jumped

        # Pass 2: random partial-segment shortcutting reduces corners further.
        smoothed = list(pruned)
        for _ in range(self.config.shortcut_attempts):
            if len(smoothed) <= 2:
                break
            i = int(rng.integers(0, len(smoothed) - 2))
            j = int(rng.integers(i + 2, len(smoothed)))
            if self.checker.is_segment_valid(
                smoothed[i],
                smoothed[j],
                step_rad=self.config.collision_check_step_rad,
                obstacles=obstacles,
                held_radius_m=held_radius_m,
                skip_start=True,
            ):
                smoothed = smoothed[: i + 1] + smoothed[j:]
        return smoothed
