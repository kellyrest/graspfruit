from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .geometry import project_point, rotation_vector_error
from .models import BinName, GraspCandidate, Observation, PipelineError, PipelineState
from .motion_planning import (
    ObstacleBox,
    RobotCollisionChecker,
    RRTConnectConfig,
    RRTConnectPlanner,
    sample_joint_trajectory,
)
from .scene_builder import FRUIT_SPECS, build_official_scene

FRUIT_CLASS_BY_BODY = {item[0]: item[1] for item in FRUIT_SPECS}
FRUIT_SCALE_BY_BODY = {item[0]: float(item[2]) for item in FRUIT_SPECS}
BIN_EVAL_BOUNDS = {
    BinName.BLUE: {
        "center": [0.27, -0.50, 0.082],
        "half_xy": [0.13, 0.11],
        "z_range": [0.06, 0.24],
    },
    BinName.GREEN: {
        "center": [0.27, 0.50, 0.082],
        "half_xy": [0.17, 0.14],
        "z_range": [0.06, 0.24],
    },
}

ARM_JOINTS = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
FRUIT_BODIES = [item[0] for item in FRUIT_SPECS]
FRUIT_SPAWN_Z = {item[0]: item[3] for item in FRUIT_SPECS}
BIN_CENTERS = {
    BinName.BLUE: np.asarray([0.27, -0.50, 0.25]),
    BinName.GREEN: np.asarray([0.27, 0.50, 0.25]),
}
BIN_DROP_OFFSETS = {
    BinName.BLUE: ((0.0, 0.0), (0.055, 0.0), (-0.055, 0.0)),
    BinName.GREEN: (
        (0.0, 0.0),
        (0.065, 0.0),
        (-0.065, 0.0),
        (0.0, 0.055),
        (0.0, -0.055),
        (0.065, 0.055),
    ),
}
HOME_Q = np.asarray([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
IK_POSITION_TOLERANCE_M = 0.008
TCP_ORIENTATION_TOLERANCE_RAD = 0.15

# GraspNet uses local +X as the approach direction.  The official Robotiq
# model uses local +Z at its ``pinch`` TCP.  This proper rotation maps a
# GraspNet grasp frame to the physical TCP without changing the grasp centre.
GRASPNET_TO_TCP = np.asarray(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float
)


@dataclass
class MujocoFruitEnv:
    config: SimulationConfig
    headless: bool = False
    defer_viewer: bool = False

    def __post_init__(self) -> None:
        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError("MuJoCo is not installed; install the sim extra") from exc
        self.mj = mujoco
        self.model = build_official_scene(
            self.config.timestep,
            physics_grasp=(self.config.grasp_mode == "physics"),
        )
        self.data = mujoco.MjData(self.model)
        # IK feasibility checks must never mutate the data displayed by the
        # viewer or used by execution. The passive viewer reads self.data from
        # another thread and can otherwise expose every numerical IK iterate as
        # seemingly random robot motion during PLAN_GRASP.
        self._planning_data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(
            self.model, height=self.config.image_height, width=self.config.image_width
        )
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
        self.presentation_camera_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "presentation"
        )
        self.site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper_pinch"
        )
        self.arm_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS
        ]
        self.arm_qpos = np.asarray([self.model.jnt_qposadr[i] for i in self.arm_joint_ids])
        self.arm_dofs = np.asarray([self.model.jnt_dofadr[i] for i in self.arm_joint_ids])
        self.arm_ranges = self.model.jnt_range[self.arm_joint_ids].copy()
        self.gripper_driver_qpos = np.asarray(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ]
                for name in ("gripper_right_driver_joint", "gripper_left_driver_joint")
            ],
            dtype=int,
        )
        self.last_reachability_failure = ""
        self.fruit_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in FRUIT_BODIES
        ]
        self.fruit_joint_ids = [self.model.body_jntadr[i] for i in self.fruit_ids]
        self.fruit_collision_geoms = [
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_collision"
            )
            for name in FRUIT_BODIES
        ]
        self.right_pad_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("gripper_right_pad1", "gripper_right_pad2")
        }
        self.left_pad_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("gripper_left_pad1", "gripper_left_pad2")
        }
        self.finger_pad_geoms = self.right_pad_geoms | self.left_pad_geoms
        self.collision_checker = RobotCollisionChecker(
            self.mj,
            self.model,
            self._planning_data,
            self.arm_qpos,
            self.arm_ranges,
            self.site_id,
            ignored_geom_ids=set(self.fruit_collision_geoms),
        )
        self.motion_planner = RRTConnectPlanner(
            self.collision_checker,
            RRTConnectConfig(
                max_iterations=self.config.rrt_max_iterations,
                timeout_seconds=self.config.rrt_timeout_seconds,
            ),
        )
        self.viewer = None
        if not self.headless and not self.defer_viewer:
            self.launch_viewer()
        self._held_joint: int | None = None
        self._held_offset = np.eye(4)
        self._physics_holding = False
        self._physics_grasp_driver_q = 0.0
        self._slip_consecutive_steps = 0
        self._perceived_obstacles: list[ObstacleBox] = []
        self._control_metrics: dict[str, object] = {}
        self.reset_control_metrics()
        self._frame_callback: Callable[[np.ndarray], None] | None = None
        self._presentation_frame_callback: Callable[[np.ndarray], None] | None = None
        self._record_fps = 30
        self._next_record_time = 0.0
        self.reset(7)

    def launch_viewer(self) -> None:
        """Open the interactive passive MuJoCo viewer if not headless."""
        if self.headless or self.viewer is not None:
            return
        try:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if self.viewer is not None and self.viewer.is_running():
                self.viewer.sync()
        except Exception:  # noqa: BLE001 - viewer is optional; headless simulation remains valid
            self.viewer = None

    def enable_recording(
        self,
        callback: Callable[[np.ndarray], None],
        fps: int = 30,
        presentation_callback: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """Record synchronised decision and presentation camera streams."""
        self._frame_callback = callback
        self._presentation_frame_callback = presentation_callback
        self._record_fps = fps
        self._next_record_time = float(self.data.time)
        self._capture_motion_frame()
        self._next_record_time += 1.0 / self._record_fps

    def _capture_motion_frame(self) -> None:
        if self._frame_callback is None:
            return
        self.renderer.update_scene(self.data, camera=self.camera_id)
        self._frame_callback(self.renderer.render())
        if self._presentation_frame_callback is not None:
            self.renderer.update_scene(self.data, camera=self.presentation_camera_id)
            self._presentation_frame_callback(self.renderer.render())

    def reset(self, seed: int) -> None:
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos] = HOME_Q
        self.data.ctrl[:6] = HOME_Q
        self.data.ctrl[6] = 0.0
        self._held_joint = None
        self._physics_holding = False
        self._physics_grasp_driver_q = 0.0
        self._slip_consecutive_steps = 0
        self._perceived_obstacles = []
        self.reset_control_metrics()
        self.last_safe_return = None
        self._bin_drop_counts = {BinName.BLUE: 0, BinName.GREEN: 0}
        rng = np.random.default_rng(seed)
        # Randomly distribute classes over a centred, generously spaced 3x3
        # array. Per-fruit yaw stays fully random and positions retain
        # millimetre-scale jitter, so the scene remains natural rather than
        # looking deliberately grouped by class.
        slots = np.asarray(
            [[x, y] for x in (0.22, 0.41, 0.60) for y in (-0.29, 0.0, 0.29)],
            dtype=float,
        )
        slots = slots[rng.permutation(len(slots))]
        for slot, (body_name, joint_id) in zip(
            slots, zip(FRUIT_BODIES, self.fruit_joint_ids, strict=True), strict=True
        ):
            qadr = self.model.jnt_qposadr[joint_id]
            candidate = np.r_[slot + rng.uniform(-0.012, 0.012, size=2), FRUIT_SPAWN_Z[body_name] + 0.045]
            yaw = rng.uniform(-np.pi, np.pi)
            self.data.qpos[qadr : qadr + 7] = [*candidate, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.mj.mj_forward(self.model, self.data)
        self._step(self.config.settle_steps)
        # Reject catastrophic spawn/settling drift. This is a simulation validity guard only;
        # poses are never exposed to the perception or planning pipeline.
        for body_id in self.fruit_ids:
            position = self.data.xpos[body_id]
            if not (0.15 < position[0] < 0.75 and -0.40 < position[1] < 0.40 and position[2] > 0.025):
                raise RuntimeError(f"invalid randomized scene: fruit body {body_id} left workspace")

    def _step(self, count: int, held: bool = True) -> None:
        for _ in range(count):
            wall_started = time.perf_counter()
            self.mj.mj_step(self.model, self.data)
            if held and self._held_joint is not None:
                self._follow_tcp()
            if (
                self._frame_callback is not None
                and self.data.time + self.model.opt.timestep * 0.5 >= self._next_record_time
            ):
                self._capture_motion_frame()
                while self._next_record_time <= self.data.time:
                    self._next_record_time += 1.0 / self._record_fps
            if self.viewer is not None and self.viewer.is_running():
                self.viewer.sync()
                remaining = self.model.opt.timestep - (time.perf_counter() - wall_started)
                if remaining > 0:
                    time.sleep(remaining)

    def _follow_tcp(self) -> None:
        tcp = np.eye(4)
        tcp[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
        tcp[:3, 3] = self.data.site_xpos[self.site_id]
        pose = tcp @ self._held_offset
        qadr = self.model.jnt_qposadr[self._held_joint]
        self.data.qpos[qadr : qadr + 3] = pose[:3, 3]
        quat = np.empty(4)
        self.mj.mju_mat2Quat(quat, pose[:3, :3].reshape(-1))
        self.data.qpos[qadr + 3 : qadr + 7] = quat
        dof = self.model.jnt_dofadr[self._held_joint]
        self.data.qvel[dof : dof + 6] = 0
        self.mj.mj_forward(self.model, self.data)

    def _camera_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        fovy = np.deg2rad(self.model.cam_fovy[self.camera_id])
        fy = self.config.image_height / (2 * np.tan(fovy / 2))
        fx = fy
        intrinsics = np.asarray(
            [[fx, 0, self.config.image_width / 2], [0, fy, self.config.image_height / 2], [0, 0, 1]],
            dtype=float,
        )
        camera_body_rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        # MuJoCo camera looks along -Z with +Y up; convert to OpenCV +Z forward, +Y down.
        cv_to_mujoco = np.diag([1.0, -1.0, -1.0])
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = camera_body_rotation @ cv_to_mujoco
        camera_to_world[:3, 3] = self.data.cam_xpos[self.camera_id]
        return intrinsics, camera_to_world

    def observe(self) -> Observation:
        self.renderer.update_scene(self.data, camera=self.camera_id)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.camera_id)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        intrinsics, camera_to_world = self._camera_matrices()
        return Observation(
            rgb=rgb,
            depth_m=depth.astype(np.float32),
            intrinsics=intrinsics,
            camera_to_world=camera_to_world,
            timestamp=time.time(),
        )

    def _ik(
        self,
        target: np.ndarray,
        max_iterations: int = 180,
        data=None,
    ) -> np.ndarray | None:
        data = self.data if data is None else data
        original = data.qpos.copy()
        try:
            # Check the initial pose and the result of every update, including
            # the last one. Every returned solution meets both tolerances.
            for iteration in range(max_iterations + 1):
                self.mj.mj_forward(self.model, data)
                current_pos = data.site_xpos[self.site_id]
                current_rot = data.site_xmat[self.site_id].reshape(3, 3)
                position_error = target[:3, 3] - current_pos
                # mj_jacSite's angular Jacobian and this correction are both
                # expressed in world coordinates.
                rotation_error = rotation_vector_error(current_rot, target[:3, :3])
                if (
                    np.linalg.norm(position_error) < IK_POSITION_TOLERANCE_M
                    and np.linalg.norm(rotation_error) < TCP_ORIENTATION_TOLERANCE_RAD
                ):
                    return data.qpos[self.arm_qpos].copy()
                if iteration == max_iterations:
                    break
                error = np.r_[position_error, 0.25 * rotation_error]
                jacp = np.zeros((3, self.model.nv))
                jacr = np.zeros((3, self.model.nv))
                self.mj.mj_jacSite(self.model, data, jacp, jacr, self.site_id)
                jacobian = np.vstack((jacp[:, self.arm_dofs], 0.25 * jacr[:, self.arm_dofs]))
                damping = 0.035
                delta = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + damping**2 * np.eye(6), error
                )
                data.qpos[self.arm_qpos] += np.clip(delta, -0.08, 0.08)
                data.qpos[self.arm_qpos] = np.clip(
                    data.qpos[self.arm_qpos], self.arm_ranges[:, 0], self.arm_ranges[:, 1]
                )
            return None
        finally:
            data.qpos[:] = original
            self.mj.mj_forward(self.model, data)

    def _solve_from_current(self, pose: np.ndarray, max_iterations: int = 180) -> np.ndarray | None:
        """Solve on scratch state so the viewer can never display IK iterates."""
        planning = self._planning_data
        planning.qpos[:] = self.data.qpos
        planning.qvel[:] = self.data.qvel
        planning.ctrl[:] = self.data.ctrl
        self.mj.mj_forward(self.model, planning)
        return self._ik(pose, max_iterations=max_iterations, data=planning)

    def reset_control_metrics(self) -> None:
        self._control_metrics = {
            "grasp_mode": self.config.grasp_mode,
            "motion_planner": self.config.motion_planner,
            "slip_check_enabled": bool(self.config.slip_check_enabled),
            "motion_plans": [],
            "slip_events": [],
            "grasp_acquisitions": [],
            "collision_rejections": 0,
        }

    def get_control_metrics(self) -> dict[str, object]:
        plans: list[dict[str, object]] = list(self._control_metrics.get("motion_plans", []))
        rrt_triggered = sum(1 for item in plans if item.get("used_rrt"))
        rrt_succeeded = sum(1 for item in plans if item.get("used_rrt") and item.get("success"))
        total_plan_time = float(sum(float(item.get("planning_time_s", 0.0)) for item in plans))
        total_checks = int(sum(int(item.get("collision_checks", 0)) for item in plans))
        reductions = [
            float(item["path_length_reduction_ratio"])
            for item in plans
            if item.get("used_rrt") and item.get("success")
        ]
        slip_events = list(self._control_metrics.get("slip_events", []))
        return {
            "grasp_mode": self.config.grasp_mode,
            "motion_planner": self.config.motion_planner,
            "slip_check_enabled": bool(self.config.slip_check_enabled),
            "planned_segments": len(plans),
            "rrt_triggered": rrt_triggered,
            "rrt_succeeded": rrt_succeeded,
            "total_planning_time_s": round(total_plan_time, 4),
            "total_collision_checks": total_checks,
            "mean_rrt_path_reduction": (
                round(float(sum(reductions) / len(reductions)), 4) if reductions else None
            ),
            "collision_rejections": int(self._control_metrics.get("collision_rejections", 0)),
            "slip_count": len(slip_events),
            "slip_events": slip_events,
            "grasp_acquisitions": list(self._control_metrics.get("grasp_acquisitions", [])),
            "motion_plans": plans,
        }

    def set_perceived_obstacles(self, obstacles: list[ObstacleBox]) -> None:
        self._perceived_obstacles = list(obstacles)

    def clear_perceived_obstacles(self) -> None:
        self._perceived_obstacles = []

    def _gripper_telemetry(self) -> dict[str, float | int | bool]:
        """Read proprioceptive gripper joint angle and bilateral pad contacts.

        Strictly inspects pad contacts against non-robot geoms without querying
        privileged fruit identities or ground-truth poses.
        """
        driver_q = float(np.mean(self.data.qpos[self.gripper_driver_qpos]))
        left_contacts = 0
        right_contacts = 0
        left_force = 0.0
        right_force = 0.0
        wrench = np.zeros(6, dtype=float)
        robot_geoms = self.collision_checker.robot_geom_ids
        for idx in range(int(self.data.ncon)):
            contact = self.data.contact[idx]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            other = None
            pad_side = None
            if g1 in self.left_pad_geoms and g2 not in robot_geoms:
                pad_side, other = "left", g2
            elif g2 in self.left_pad_geoms and g1 not in robot_geoms:
                pad_side, other = "left", g1
            elif g1 in self.right_pad_geoms and g2 not in robot_geoms:
                pad_side, other = "right", g2
            elif g2 in self.right_pad_geoms and g1 not in robot_geoms:
                pad_side, other = "right", g1
            if pad_side is None or other is None:
                continue
            self.mj.mj_contactForce(self.model, self.data, idx, wrench)
            normal_force = float(abs(wrench[0]))
            if pad_side == "left":
                left_contacts += 1
                left_force += normal_force
            else:
                right_contacts += 1
                right_force += normal_force
        return {
            "driver_q": driver_q,
            "left_contacts": left_contacts,
            "right_contacts": right_contacts,
            "left_normal_force_n": round(left_force, 4),
            "right_normal_force_n": round(right_force, 4),
            "total_normal_force_n": round(left_force + right_force, 4),
            "has_contact": (left_contacts > 0 or right_contacts > 0),
            "bilateral_contact": (left_contacts > 0 and right_contacts > 0),
        }

    def _verify_physics_grasp_acquired(self) -> dict[str, float | int | bool]:
        """Verify force-closure grasp acquisition from proprioception only."""
        telemetry = self._gripper_telemetry()
        self._control_metrics["grasp_acquisitions"].append(telemetry)
        driver_q = float(telemetry["driver_q"])
        bilateral = bool(telemetry["bilateral_contact"])
        has_contact = bool(telemetry["has_contact"])
        normal_force = float(telemetry["total_normal_force_n"])
        # Robotiq 2F-85 closes fully at driver_q ~= 0.80 rad. A value >= 0.77
        # indicates empty fingers (gap < ~4 mm).
        if driver_q >= 0.77:
            raise PipelineError(
                PipelineState.PICK,
                f"physics grasp failed: gripper closed empty (driver_q={driver_q:.3f} rad)",
                retryable=True,
            )
        if not (bilateral or (has_contact and normal_force >= 0.25)):
            raise PipelineError(
                PipelineState.PICK,
                f"physics grasp failed: insufficient pad contact "
                f"(L={telemetry['left_contacts']}, R={telemetry['right_contacts']}, "
                f"Fn={normal_force:.2f} N)",
                retryable=True,
            )
        return telemetry

    def _check_physics_slip(self, stage: PipelineState, phase: str) -> None:
        """Detect object slip or drop during pure-physics lift/transport."""
        if not (self._physics_holding and self.config.slip_check_enabled):
            return
        telemetry = self._gripper_telemetry()
        driver_q = float(telemetry["driver_q"])
        has_contact = bool(telemetry["has_contact"])
        bilateral = bool(telemetry["bilateral_contact"])
        closure_jump = driver_q - self._physics_grasp_driver_q
        collapsed_empty = driver_q >= 0.775
        lost_grip = (not has_contact) or (closure_jump > 0.14 and not bilateral)
        if collapsed_empty or lost_grip:
            self._slip_consecutive_steps += 1
        else:
            self._slip_consecutive_steps = 0
        # Require 15 consecutive steps (~30 ms) to filter single-step solver jitter.
        if self._slip_consecutive_steps >= 15:
            reason = (
                "gripper collapsed empty"
                if collapsed_empty
                else f"pad contact lost (closure_jump={closure_jump:.3f} rad)"
            )
            event = {
                "stage": stage.value,
                "phase": phase,
                "reason": reason,
                "sim_time_s": round(float(self.data.time), 4),
                "initial_driver_q": round(self._physics_grasp_driver_q, 4),
                "telemetry": telemetry,
            }
            self._control_metrics["slip_events"].append(event)
            self._physics_holding = False
            self._slip_consecutive_steps = 0
            raise PipelineError(
                stage,
                f"slip detected during {phase}: {reason}",
                retryable=True,
            )

    def _move_pose(
        self,
        pose: np.ndarray,
        stage: PipelineState = PipelineState.PICK,
        *,
        avoid_obstacles: bool = True,
        monitor_slip: bool = False,
        held_radius_m: float = 0.0,
        phase: str = "move",
    ) -> None:
        target_q = self._solve_from_current(pose)
        if target_q is None:
            raise PipelineError(stage, "IK failed during execution")
        start = self.data.qpos[self.arm_qpos].copy()
        waypoints: list[np.ndarray] = [start, target_q]
        if self.config.motion_planner == "rrt_connect":
            self.collision_checker.sync_base_state(self.data)
            active_obstacles = self._perceived_obstacles if avoid_obstacles else []
            planned, stats = self.motion_planner.plan(
                start,
                target_q,
                obstacles=active_obstacles,
                held_radius_m=held_radius_m,
            )
            self._control_metrics["motion_plans"].append(stats.to_dict())
            if planned is None:
                self._control_metrics["collision_rejections"] = (
                    int(self._control_metrics.get("collision_rejections", 0)) + 1
                )
                raise PipelineError(
                    stage,
                    f"collision-free motion planning failed ({phase}): {stats.failure_reason}",
                )
            waypoints = planned

        if getattr(self, "_physics_holding", False):
            speed = self.config.held_joint_speed_rad_s
        else:
            speed = self.config.max_joint_speed_rad_s

        if self.config.motion_planner == "rrt_connect" or self.config.grasp_mode == "physics":
            samples = sample_joint_trajectory(
                waypoints,
                timestep=self.config.timestep,
                max_joint_speed_rad_s=speed,
                min_segment_steps=max(20, self.config.control_steps // 2)
                if len(waypoints) > 2
                else self.config.control_steps,
            )
            for q_cmd in samples:
                self.data.ctrl[:6] = q_cmd
                self._step(1)
                if monitor_slip:
                    self._check_physics_slip(stage, phase)
        else:
            # Longer joint moves need more time than a fixed 160/260-step ramp.
            # Bound the cubic command's peak joint speed to 1 rad/s so the next
            # waypoint does not start with large residual actuator motion.
            joint_distance = float(np.max(np.abs(target_q - start)))
            intervals = max(
                self.config.control_steps - 1,
                int(np.ceil(1.5 * joint_distance / (speed * self.config.timestep))),
            )
            for alpha in np.linspace(0, 1, intervals + 1):
                smooth = 3 * alpha**2 - 2 * alpha**3
                self.data.ctrl[:6] = (1 - smooth) * start + smooth * target_q
                self._step(1)
        # The last interpolation sample used to apply the target for only one
        # 2 ms physics step. Hold the command until the position-controlled arm
        # has actually converged before advancing to close/lift/place.
        converged = False
        for _ in range(max(240, self.config.control_steps * 2)):
            self.data.ctrl[:6] = target_q
            self._step(1)
            if monitor_slip:
                self._check_physics_slip(stage, phase)
            joint_error = float(
                np.max(np.abs(self.data.qpos[self.arm_qpos] - target_q))
            )
            position_error = float(
                np.linalg.norm(self.data.site_xpos[self.site_id] - pose[:3, 3])
            )
            orientation_error = float(np.linalg.norm(rotation_vector_error(
                self.data.site_xmat[self.site_id].reshape(3, 3), pose[:3, :3]
            )))
            if (
                joint_error < 0.025 and position_error < 0.018
                and orientation_error < TCP_ORIENTATION_TOLERANCE_RAD
            ):
                converged = True
                break
        # Loaded position actuators have a small steady-state error.  Apply a
        # bounded joint-error compensation and re-measure the TCP instead of
        # accepting a loose Cartesian threshold.
        for _ in range(3):
            if converged:
                break
            joint_residual = target_q - self.data.qpos[self.arm_qpos]
            compensated = np.clip(
                target_q + joint_residual,
                self.model.actuator_ctrlrange[:6, 0],
                self.model.actuator_ctrlrange[:6, 1],
            )
            self.data.ctrl[:6] = compensated
            if monitor_slip:
                for _ in range(240):
                    self._step(1)
                    self._check_physics_slip(stage, phase)
            else:
                self._step(240)
            joint_error = float(
                np.max(np.abs(self.data.qpos[self.arm_qpos] - target_q))
            )
            position_error = float(
                np.linalg.norm(self.data.site_xpos[self.site_id] - pose[:3, 3])
            )
            orientation_error = float(np.linalg.norm(rotation_vector_error(
                self.data.site_xmat[self.site_id].reshape(3, 3), pose[:3, :3]
            )))
            converged = (
                joint_error < 0.025 and position_error < 0.018
                and orientation_error < TCP_ORIENTATION_TOLERANCE_RAD
            )
        if not converged:
            position_error = float(
                np.linalg.norm(self.data.site_xpos[self.site_id] - pose[:3, 3])
            )
            raise PipelineError(
                stage,
                f"motion did not converge (TCP position error={position_error:.3f} m, "
                f"orientation error={orientation_error:.3f} rad)",
            )

    def _set_gripper(self, closed: bool, progressive: bool = False) -> None:
        target = 255.0 if closed else 0.0
        if progressive:
            start = float(self.data.ctrl[6])
            for alpha in np.linspace(0.0, 1.0, 120):
                self.data.ctrl[6] = start + alpha * (target - start)
                self._step(1)
            self.data.ctrl[6] = target
            self._step(180)
        else:
            self.data.ctrl[6] = target
            self._step(280)

    def _attach_nearest(self) -> bool:
        tcp = self.data.site_xpos[self.site_id]
        distances = [np.linalg.norm(self.data.xpos[body_id] - tcp) for body_id in self.fruit_ids]
        index = int(np.argmin(distances))
        if distances[index] > 0.10:
            return False
        fruit_geom = self.fruit_collision_geoms[index]
        pad_contacts = 0
        for contact in self.data.contact[: self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if fruit_geom in pair and pair.intersection(self.finger_pad_geoms):
                pad_contacts += 1
        # The assist stabilises a grasp only after the physical gripper has
        # genuinely touched the selected scanned mesh.  A near miss is never
        # converted into a successful pick.
        if pad_contacts == 0:
            return False
        joint_id = self.fruit_joint_ids[index]
        fruit = np.eye(4)
        fruit[:3, :3] = self.data.xmat[self.fruit_ids[index]].reshape(3, 3)
        fruit[:3, 3] = self.data.xpos[self.fruit_ids[index]]
        tcp_pose = np.eye(4)
        tcp_pose[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
        tcp_pose[:3, 3] = tcp
        self._held_offset = np.linalg.inv(tcp_pose) @ fruit
        self._held_joint = joint_id
        return True

    def execute_pick(self, candidate: GraspCandidate) -> None:
        pose = self._graspnet_pose_to_tcp(candidate.pose_world)
        approach = pose[:3, 2]
        pregrasp = pose.copy()
        pregrasp[:3, 3] -= approach * 0.11
        lift = pose.copy()
        lift[:3, 3] += np.asarray([0, 0, 0.18])
        self._physics_holding = False
        self._slip_consecutive_steps = 0
        self._set_gripper(False)
        self._move_pose(pregrasp, PipelineState.PICK, avoid_obstacles=True, phase="pick_pregrasp")
        self._move_pose(pose, PipelineState.PICK, avoid_obstacles=True, phase="pick_descend")
        if self.config.grasp_mode == "physics":
            self._set_gripper(True, progressive=True)
            telemetry = self._verify_physics_grasp_acquired()
            self._physics_grasp_driver_q = float(telemetry["driver_q"])
            self._physics_holding = True
            self._slip_consecutive_steps = 0
            self._held_joint = None
            self._move_pose(
                lift,
                PipelineState.PICK,
                avoid_obstacles=True,
                monitor_slip=True,
                held_radius_m=0.040,
                phase="pick_lift",
            )
            return
        self._set_gripper(True)
        if not self._attach_nearest():
            raise PipelineError(PipelineState.PICK, "gripper closed without acquiring a fruit")
        self._move_pose(lift, PipelineState.PICK, avoid_obstacles=True, phase="pick_lift")

    def execute_place(self, destination: BinName) -> None:
        # Use a canonical top-down release pose rather than carrying the arbitrary GraspNet
        # wrist roll into the bin approach, which can make an otherwise reachable position fail.
        release = np.eye(4)
        # TCP local +Z points down, local +Y is the finger closing axis.
        # Keep the closest collision-free wrist roll.  A fixed roll can force
        # a large wrist flip even though the same top-down position has many
        # equivalent solutions.
        current_rotation = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        best_rotation = None
        best_distance = float("inf")
        offsets = BIN_DROP_OFFSETS[destination]
        drop_offset = offsets[self._bin_drop_counts[destination] % len(offsets)]
        drop_position = BIN_CENTERS[destination].copy()
        drop_position[:2] += np.asarray(drop_offset)
        use_collision_check = self.config.motion_planner == "rrt_connect"
        if use_collision_check:
            self.collision_checker.sync_base_state(self.data)
        for degrees in range(-180, 181, 30):
            angle = np.deg2rad(degrees)
            rotation = np.asarray(
                [
                    [np.cos(angle), np.sin(angle), 0.0],
                    [np.sin(angle), -np.cos(angle), 0.0],
                    [0.0, 0.0, -1.0],
                ]
            )
            test = release.copy()
            test[:3, :3] = rotation
            test[:3, 3] = drop_position
            test[2, 3] = 0.35
            target_q = self._solve_from_current(test, max_iterations=260)
            if target_q is None:
                continue
            if use_collision_check and not self.collision_checker.is_state_valid(
                target_q,
                obstacles=self._perceived_obstacles,
                held_radius_m=0.040 if self._physics_holding else 0.0,
            ):
                continue
            distance = float(
                np.linalg.norm(target_q - self.data.qpos[self.arm_qpos])
                + 0.05 * np.linalg.norm(rotation - current_rotation)
            )
            if distance < best_distance:
                best_distance, best_rotation = distance, rotation
        if best_rotation is None:
            raise PipelineError(PipelineState.PLACE, "no reachable top-down bin pose")
        release[:3, :3] = best_rotation
        release[:3, 3] = drop_position
        release[2, 3] = 0.20
        above = release.copy()
        above[2, 3] = 0.35
        holding_physics = self._physics_holding
        self._move_pose(
            above,
            PipelineState.PLACE,
            avoid_obstacles=True,
            monitor_slip=holding_physics,
            held_radius_m=0.042 if holding_physics else 0.0,
            phase="place_transit",
        )
        self._move_pose(
            release,
            PipelineState.PLACE,
            avoid_obstacles=True,
            monitor_slip=holding_physics,
            held_radius_m=0.038 if holding_physics else 0.0,
            phase="place_descend",
        )
        self._physics_holding = False
        self._slip_consecutive_steps = 0
        self._set_gripper(False)
        self._held_joint = None
        self._bin_drop_counts[destination] += 1
        self._step(120, held=False)
        self._move_pose(above, PipelineState.PLACE, avoid_obstacles=True, phase="place_retreat")
        self.return_safe()

    def return_safe(self) -> None:
        self.last_safe_return = None
        start = self.data.qpos[self.arm_qpos].copy()
        self._held_joint = None
        self._physics_holding = False
        self._slip_consecutive_steps = 0
        self.data.ctrl[6] = 0
        if not np.isfinite(start).all():
            raise PipelineError(
                PipelineState.FAILED, "safe return has invalid joint positions", retryable=False
            )
        timestep = self.config.timestep
        used_planned_return = False
        if self.config.motion_planner == "rrt_connect":
            self.collision_checker.sync_base_state(self.data)
            planned, stats = self.motion_planner.plan(
                start, HOME_Q, obstacles=self._perceived_obstacles
            )
            self._control_metrics["motion_plans"].append(stats.to_dict())
            if planned is not None and len(planned) > 2:
                samples = sample_joint_trajectory(
                    planned,
                    timestep=timestep,
                    max_joint_speed_rad_s=self.config.max_joint_speed_rad_s,
                    min_segment_steps=max(20, self.config.control_steps // 2),
                )
                motion_steps = max(1, len(samples) - 1)
                if len(samples) * timestep > 15.0:
                    raise PipelineError(
                        PipelineState.FAILED,
                        "safe return exceeds the motion time limit",
                        retryable=False,
                    )
                for q_cmd in samples:
                    self.data.ctrl[:6] = q_cmd
                    self._step(1, held=False)
                used_planned_return = True
        if not used_planned_return:
            # A cubic smoothstep has peak derivative 1.5. Scale its duration so
            # the commanded joints move at no more than 1 rad/s, including long
            # returns from the bins. Start at measured positions, not stale or
            # load-compensated actuator commands.
            distance = float(np.max(np.abs(HOME_Q - start)))
            motion_seconds = max(1.0, 1.5 * distance)
            if motion_seconds > 15.0:
                raise PipelineError(
                    PipelineState.FAILED, "safe return exceeds the motion time limit", retryable=False
                )
            motion_steps = max(self.config.control_steps, int(np.ceil(motion_seconds / timestep)))
            for alpha in np.linspace(0, 1, motion_steps + 1):
                smooth = 3 * alpha**2 - 2 * alpha**3
                self.data.ctrl[:6] = start + smooth * (HOME_Q - start)
                self._step(1, held=False)
        # Require a continuous 100 ms window at HOME. This RK4/controller
        # combination has a measured ~0.134 rad/s steady-state velocity ripple;
        # also bound measured position excursion so that this numerical ripple
        # cannot hide a drifting arm behind a relaxed instantaneous speed limit.
        required_stable_steps = max(2, int(np.ceil(0.10 / timestep)) + 1)
        stable_positions = deque(maxlen=required_stable_steps)
        for settle_step in range(max(1, int(np.ceil(3.0 / timestep)))):
            self.data.ctrl[:6] = HOME_Q
            self._step(1, held=False)
            joint_error = float(np.max(np.abs(self.data.qpos[self.arm_qpos] - HOME_Q)))
            joint_speed = float(np.max(np.abs(self.data.qvel[self.arm_dofs])))
            if joint_error <= 0.025 and joint_speed <= 0.15:
                stable_positions.append(self.data.qpos[self.arm_qpos].copy())
                if len(stable_positions) == required_stable_steps:
                    position_span = float(np.max(np.ptp(np.asarray(stable_positions), axis=0)))
                    if position_span > 0.002:
                        continue
                    self.last_safe_return = {
                        "success": True,
                        "joint_error_rad": joint_error,
                        "joint_speed_rad_s": joint_speed,
                        "position_span_rad": position_span,
                        "stable_window_seconds": (required_stable_steps - 1) * timestep,
                        "motion_seconds": (motion_steps + 1) * timestep,
                        "settle_seconds": (settle_step + 1) * timestep,
                        "planned_avoidance": used_planned_return,
                    }
                    return
            else:
                stable_positions.clear()
        raise PipelineError(
            PipelineState.FAILED,
            f"safe return did not settle (joint error={joint_error:.3f} rad, "
            f"speed={joint_speed:.3f} rad/s)",
            retryable=False,
        )

    def grasp_is_reachable(self, pose_world: np.ndarray) -> bool:
        planning = self._planning_data
        planning.qpos[:] = self.data.qpos
        planning.qvel[:] = self.data.qvel
        self.mj.mj_forward(self.model, planning)
        tcp_pose = self._graspnet_pose_to_tcp(pose_world)
        return self._ik(tcp_pose, max_iterations=100, data=planning) is not None

    def grasp_path_is_reachable(self, pose_world: np.ndarray) -> bool:
        """Check pregrasp, grasp and lift sequentially without changing simulation state."""
        planning = self._planning_data
        planning.qpos[:] = self.data.qpos
        planning.qvel[:] = self.data.qvel
        self.mj.mj_forward(self.model, planning)
        tcp_pose = self._graspnet_pose_to_tcp(pose_world)
        approach = tcp_pose[:3, 2]
        pregrasp = tcp_pose.copy()
        pregrasp[:3, 3] -= approach * 0.11
        lift = tcp_pose.copy()
        lift[:3, 3] += np.asarray([0.0, 0.0, 0.18])
        self.last_reachability_failure = ""
        check_collisions = self.config.motion_planner == "rrt_connect"
        solved_q: list[np.ndarray] = []
        for stage, target in (("pregrasp", pregrasp), ("grasp", tcp_pose), ("lift", lift)):
            target_q = self._ik(target, max_iterations=140, data=planning)
            if target_q is None:
                self.last_reachability_failure = stage
                return False
            if check_collisions:
                diag = self.collision_checker.diagnose_collision(
                    target_q, obstacles=self._perceived_obstacles
                )
                if diag is not None:
                    self.last_reachability_failure = stage
                    self._control_metrics["collision_rejections"] = (
                        int(self._control_metrics.get("collision_rejections", 0)) + 1
                    )
                    return False
                if solved_q and not self.collision_checker.is_segment_valid(
                    solved_q[-1], target_q, obstacles=self._perceived_obstacles, skip_start=True
                ):
                    self.last_reachability_failure = stage
                    self._control_metrics["collision_rejections"] = (
                        int(self._control_metrics.get("collision_rejections", 0)) + 1
                    )
                    return False
                solved_q.append(target_q)
            planning.qpos[self.arm_qpos] = target_q
            self.mj.mj_forward(self.model, planning)
        return True

    def path_is_clear(self, pose_world: np.ndarray) -> bool:
        point = pose_world[:3, 3]
        in_workspace = 0.035 < point[2] < 0.65 and -0.62 < point[1] < 0.62 and -0.1 < point[0] < 0.88
        if not in_workspace:
            return False
        if self.config.motion_planner == "rrt_connect" and self._perceived_obstacles:
            for obs in self._perceived_obstacles:
                if obs.intersects_sphere(point, 0.015):
                    self._control_metrics["collision_rejections"] = (
                        int(self._control_metrics.get("collision_rejections", 0)) + 1
                    )
                    return False
        return True

    @staticmethod
    def _graspnet_pose_to_tcp(grasp_pose: np.ndarray) -> np.ndarray:
        tcp_pose = grasp_pose.copy()
        tcp_pose[:3, :3] = grasp_pose[:3, :3] @ GRASPNET_TO_TCP
        return tcp_pose

    def render_fruit_instance_masks(self) -> dict[str, np.ndarray]:
        """Offline-only ground-truth instance masks from MuJoCo segmentation rendering.

        This method is exclusively for post-episode evaluation and must never be
        called by perception, planning or runtime verification.
        """
        body_to_name = dict(zip(self.fruit_ids, FRUIT_BODIES, strict=True))
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera=self.camera_id)
            seg = self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()

        geom_type = int(self.mj.mjtObj.mjOBJ_GEOM)
        obj_ids = seg[..., 0]
        obj_types = seg[..., 1]
        is_geom = obj_types == geom_type
        masks: dict[str, np.ndarray] = {
            name: np.zeros(obj_ids.shape, dtype=bool) for name in FRUIT_BODIES
        }
        unique_geoms = np.unique(obj_ids[is_geom])
        for geom_id in unique_geoms:
            if geom_id < 0 or geom_id >= self.model.ngeom:
                continue
            body_id = int(self.model.geom_bodyid[geom_id])
            name = body_to_name.get(body_id)
            if name is not None:
                masks[name] |= is_geom & (obj_ids == geom_id)
        return masks

    def get_ground_truth_state(self, include_masks: bool = False) -> dict[str, object]:
        """Read-only MuJoCo ground-truth snapshot for offline evaluation only."""
        intrinsics, camera_to_world = self._camera_matrices()
        world_to_camera = np.linalg.inv(camera_to_world)
        masks = self.render_fruit_instance_masks() if include_masks else {}
        fruits: list[dict[str, object]] = []
        for body_name, body_id in zip(FRUIT_BODIES, self.fruit_ids, strict=True):
            pos_world = self.data.xpos[body_id].astype(float)
            pos_cam = (world_to_camera @ np.r_[pos_world, 1.0])[:3]
            pixel = project_point(pos_cam, intrinsics)
            mask = masks.get(body_name)
            bbox_xyxy = None
            mask_pixels = 0
            if mask is not None:
                ys, xs = np.nonzero(mask)
                mask_pixels = len(xs)
                if mask_pixels > 0:
                    bbox_xyxy = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            entry: dict[str, object] = {
                "body_name": body_name,
                "fruit_class": FRUIT_CLASS_BY_BODY[body_name],
                "scale": FRUIT_SCALE_BY_BODY[body_name],
                "position_world": pos_world.tolist(),
                "pixel_xy": [float(pixel[0]), float(pixel[1])] if pixel is not None else None,
                "bbox_xyxy": bbox_xyxy,
                "mask_pixels": mask_pixels,
            }
            if include_masks:
                entry["mask"] = mask
            fruits.append(entry)
        return {
            "sim_time": float(self.data.time),
            "image_width": int(self.config.image_width),
            "image_height": int(self.config.image_height),
            "intrinsics": intrinsics.tolist(),
            "camera_to_world": camera_to_world.tolist(),
            "bin_bounds": {key.value: value for key, value in BIN_EVAL_BOUNDS.items()},
            "fruits": fruits,
        }

    def close(self) -> None:
        self.renderer.close()
        if self.viewer is not None:
            self.viewer.close()
