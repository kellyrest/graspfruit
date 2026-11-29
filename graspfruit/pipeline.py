from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .artifacts import RunArtifacts
from .models import ExecutionResult, PipelineError, PipelineState, VerificationEvidence
from .motion_planning import ObstacleBox
from .protocols import GraspPlanner, RobotEnv, Segmenter, Verifier, VLMProvider
from .scene_graph import SceneGraphConfig, build_scene_graph, render_som_image
from .semantic import ClipSemanticGuard, FruitSemanticGuard, SemanticCheck
from .task import parse_task


@dataclass
class ClosedLoopPipeline:
    vlm: VLMProvider
    segmenter: Segmenter
    planner: GraspPlanner
    robot: RobotEnv
    verifier: Verifier
    artifacts: RunArtifacts
    max_attempts: int = 3
    finalize_artifacts: bool = True
    semantic_guard: FruitSemanticGuard | ClipSemanticGuard = field(default_factory=FruitSemanticGuard)
    grounding_mode: str = "direct_bbox"
    scene_graph_config: SceneGraphConfig = field(default_factory=SceneGraphConfig)

    def run(self, command: str) -> ExecutionResult:
        started = time.perf_counter()
        evidence: list[VerificationEvidence] = []
        excluded: list[np.ndarray] = []
        last_stage: PipelineState | None = None
        last_reason = ""
        attempts_used = 0
        decision = None
        robot_moved = False
        semantic_backend = "clip" if isinstance(self.semantic_guard, ClipSemanticGuard) else "hsv"
        semantic_metrics = {
            "enabled": True,
            "backend": semantic_backend,
            "scope": (
                "open_vocabulary_clip_crop_verification"
                if semantic_backend == "clip"
                else "class_consistency_only"
            ),
            "task": None,
            "attempt_checks": [],
        }
        if hasattr(self.robot, "reset_control_metrics"):
            self.robot.reset_control_metrics()
        if hasattr(self.robot, "clear_perceived_obstacles"):
            self.robot.clear_perceived_obstacles()
        try:
            try:
                task = parse_task(command)
            except ValueError as exc:
                raise PipelineError(
                    PipelineState.GROUND, f"unsupported task: {exc}", retryable=False
                ) from exc
            semantic_metrics["task"] = asdict(task)
            self.artifacts.write_json("task.json", asdict(task))
            for attempt in range(1, self.max_attempts + 1):
                attempts_used = attempt
                selected = None
                try:
                    self._event(PipelineState.OBSERVE, attempt, "capturing RGB-D")
                    stage_started = time.perf_counter()
                    before = self.robot.observe()
                    self.artifacts.observation(f"attempt_{attempt}_before", before)
                    self._timing(PipelineState.OBSERVE, attempt, stage_started)

                    som_segmentation = None
                    if decision is None:
                        self._event(PipelineState.GROUND, attempt, f"grounding command ({self.grounding_mode})")
                        stage_started = time.perf_counter()
                        if self.grounding_mode == "som_3d" and hasattr(
                            self.vlm, "ground_with_scene_graph"
                        ):
                            scene_graph = build_scene_graph(
                                before, segmenter=self.segmenter, config=self.scene_graph_config
                            )
                            self.artifacts.write_json(
                                f"attempt_{attempt}_scene_graph.json", scene_graph.to_dict()
                            )
                            som_rgb = render_som_image(before.rgb, scene_graph)
                            if hasattr(self.artifacts, "save_rgb"):
                                self.artifacts.save_rgb(f"attempt_{attempt}_som", som_rgb)
                            decision, selected_node = self.vlm.ground_with_scene_graph(
                                command, som_rgb, scene_graph, task, raw_rgb=before.rgb
                            )
                            som_segmentation = selected_node.segmentation
                            if hasattr(self.robot, "set_perceived_obstacles"):
                                margin = float(
                                    getattr(
                                        getattr(self.robot, "config", None),
                                        "obstacle_margin_m",
                                        0.012,
                                    )
                                )
                                obstacles = [
                                    ObstacleBox.from_scene_node(node, margin_m=margin)
                                    for node in scene_graph.nodes
                                    if node.node_id != selected_node.node_id
                                ]
                                self.robot.set_perceived_obstacles(obstacles)
                        else:
                            decision = self.vlm.ground(command, before.rgb)
                            if hasattr(self.robot, "clear_perceived_obstacles"):
                                self.robot.clear_perceived_obstacles()
                        raw = getattr(self.vlm, "last_raw_response", None)
                        self.artifacts.grounding(decision, raw)
                        relation_evidence = getattr(self.vlm, "last_relation_evidence", None)
                        if relation_evidence is not None:
                            self.artifacts.write_json("grounding_relation.json", relation_evidence)
                            self.artifacts.write_json(f"attempt_{attempt}_grounding_relation.json", relation_evidence)
                        self._timing(PipelineState.GROUND, attempt, stage_started)
                    else:
                        self._event(
                            PipelineState.GROUND,
                            attempt,
                            "reusing target grounding; refreshing RGB-D and mask",
                        )

                    if (
                        decision.target_name != task.target_class
                        or decision.destination != task.destination
                    ):
                        check = SemanticCheck(
                            status="CONFLICT", expected_class=task.target_class,
                            observed_class=decision.target_name,
                            reason="grounding class or destination conflicts with the parsed task",
                            measurements={
                                "source": "grounding_fields",
                                "expected_destination": task.destination.value,
                                "observed_destination": decision.destination.value,
                            },
                        )
                        self._record_semantic(
                            check, attempt, PipelineState.GROUND,
                            semantic_metrics["attempt_checks"],
                        )
                        decision = None
                        raise PipelineError(PipelineState.GROUND, check.reason)

                    self._event(PipelineState.SEGMENT, attempt, "segmenting selected target")
                    stage_started = time.perf_counter()
                    if som_segmentation is not None:
                        segmentation = som_segmentation
                    else:
                        bbox = decision.bbox_pixels(before.rgb.shape[1], before.rgb.shape[0])
                        segmentation = self.segmenter.segment(before, bbox)
                    self.artifacts.segmentation(f"attempt_{attempt}", segmentation)
                    self.artifacts.overlay(
                        f"attempt_{attempt}", before, PipelineState.SEGMENT, decision, segmentation
                    )
                    self._timing(PipelineState.SEGMENT, attempt, stage_started)

                    check = self.semantic_guard.check(before, segmentation, task.target_class)
                    self._record_semantic(
                        check, attempt, PipelineState.SEGMENT,
                        semantic_metrics["attempt_checks"],
                    )
                    if check.status != "PASS":
                        # A rejected crop must trigger new grounding; reusing
                        # the same cached box would repeat the semantic error.
                        decision = None
                        raise PipelineError(
                            PipelineState.SEGMENT, f"semantic {check.status}: {check.reason}"
                        )

                    self._event(PipelineState.PLAN_GRASP, attempt, "planning filtered 6D grasps")
                    stage_started = time.perf_counter()
                    candidates = self.planner.plan(before, segmentation, excluded)
                    self.artifacts.write_json(
                        f"attempt_{attempt}_grasps.json",
                        [candidate.model_dump() for candidate in candidates],
                    )
                    self._timing(PipelineState.PLAN_GRASP, attempt, stage_started)
                    selected = candidates[0]

                    self._event(PipelineState.PICK, attempt, "executing pregrasp-descend-close-lift")
                    robot_moved = True
                    self.robot.execute_pick(selected)
                    after_pick = self.robot.observe()
                    self.artifacts.observation(f"attempt_{attempt}_after_pick", after_pick)

                    self._event(PipelineState.VERIFY_PICK, attempt, "visual pick verification")
                    pick_track = self.segmenter.track(before, after_pick, segmentation)
                    pick_evidence = self.verifier.verify_pick(
                        before, after_pick, segmentation, pick_track
                    )
                    evidence.append(pick_evidence)
                    if not pick_evidence.success:
                        raise PipelineError(
                            PipelineState.VERIFY_PICK, pick_evidence.reason, retryable=True
                        )

                    self._event(PipelineState.PLACE, attempt, f"placing into {decision.destination.value}")
                    place_slip_error: PipelineError | None = None
                    try:
                        self.robot.execute_place(decision.destination)
                    except PipelineError as exc:
                        if exc.stage == PipelineState.PLACE and exc.retryable:
                            place_slip_error = exc
                            self._event(
                                PipelineState.PLACE,
                                attempt,
                                "slip interrupted place; returning safely to visually verify bin",
                                error=str(exc),
                            )
                            self.robot.return_safe()
                            robot_moved = False
                        else:
                            raise
                    after_place = self.robot.observe()
                    self.artifacts.observation(f"attempt_{attempt}_after_place", after_place)

                    self._event(PipelineState.VERIFY_PLACE, attempt, "visual place verification")
                    place_track = self.segmenter.track(after_pick, after_place, pick_track or segmentation)
                    place_evidence = self.verifier.verify_place(
                        after_pick, after_place, decision.destination, place_track
                    )
                    evidence.append(place_evidence)
                    if not place_evidence.success:
                        if place_slip_error is not None:
                            raise place_slip_error
                        raise PipelineError(
                            PipelineState.VERIFY_PLACE, place_evidence.reason, retryable=False
                        )

                    elapsed = time.perf_counter() - started
                    self._event(PipelineState.DONE, attempt, "task completed")
                    control_metrics = (
                        self.robot.get_control_metrics()
                        if hasattr(self.robot, "get_control_metrics")
                        else None
                    )
                    result = ExecutionResult(
                        status=PipelineState.DONE,
                        command=command,
                        attempts=attempt,
                        evidence=evidence,
                        run_directory=str(self.artifacts.path),
                        metrics={"elapsed_seconds": elapsed, "mock_mode": self._mock_mode(),
                                 "grounding_mode": self.grounding_mode,
                                 "semantic_backend": semantic_backend,
                                 "safe_return": getattr(self.robot, "last_safe_return", None),
                                 "control_metrics": control_metrics,
                                 "semantic_guard": semantic_metrics},
                    )
                    self.artifacts.write_json("result.json", result)
                    return result
                except PipelineError as exc:
                    last_stage, last_reason = exc.stage, str(exc)
                    if exc.stage in (
                        PipelineState.PICK,
                        PipelineState.VERIFY_PICK,
                        PipelineState.PLACE,
                    ) and exc.retryable:
                        if selected is not None:
                            excluded.append(selected.pose_world.copy())
                        # Execution may have disturbed or dropped the object, so a cached
                        # image-space box is no longer safe after robot motion.
                        decision = None
                    self._event(exc.stage, attempt, "attempt failed", error=str(exc))
                    if robot_moved:
                        robot_moved = False
                        # A failed safe return is already a terminal control
                        # error. Do not blindly run the same trajectory again.
                        if exc.stage != PipelineState.FAILED:
                            try:
                                self.robot.return_safe()
                            except Exception as safe_exc:  # noqa: BLE001 - recovery failure is terminal
                                last_stage = PipelineState.FAILED
                                last_reason = f"{exc}; safe return failed: {safe_exc}"
                                self._event(PipelineState.FAILED, attempt, "safe return failed", error=str(safe_exc))
                                break
                    if not exc.retryable or attempt == self.max_attempts:
                        break
                    self._event(PipelineState.RETRY, attempt, "re-observing for next attempt")
            elapsed = time.perf_counter() - started
            control_metrics = (
                self.robot.get_control_metrics()
                if hasattr(self.robot, "get_control_metrics")
                else None
            )
            result = ExecutionResult(
                status=PipelineState.FAILED,
                command=command,
                attempts=attempts_used,
                failure_stage=last_stage,
                reason=last_reason or "retry limit reached",
                evidence=evidence,
                run_directory=str(self.artifacts.path),
                metrics={"elapsed_seconds": elapsed, "mock_mode": self._mock_mode(),
                         "grounding_mode": self.grounding_mode,
                         "semantic_backend": semantic_backend,
                         "control_metrics": control_metrics,
                         "semantic_guard": semantic_metrics},
            )
            self.artifacts.write_json("result.json", result)
            return result
        except PipelineError as exc:
            # Task parsing fails before the first observation/model call.
            self._event(exc.stage, attempts_used, "task rejected", error=str(exc))
            result = ExecutionResult(
                status=PipelineState.FAILED, command=command, attempts=attempts_used,
                failure_stage=exc.stage, reason=str(exc),
                run_directory=str(self.artifacts.path),
                metrics={"elapsed_seconds": time.perf_counter() - started,
                         "mock_mode": self._mock_mode(), "semantic_guard": semantic_metrics},
            )
            self.artifacts.write_json("result.json", result)
            return result
        except Exception as exc:  # noqa: BLE001 - top-level robot safety boundary
            if robot_moved:
                try:
                    self.robot.return_safe()
                except Exception as safe_exc:  # noqa: BLE001 - preserve the original failure
                    self.artifacts.event(
                        PipelineState.FAILED,
                        attempts_used,
                        "safe return also failed",
                        error=str(safe_exc),
                    )
            result = ExecutionResult(
                status=PipelineState.FAILED,
                command=command,
                attempts=attempts_used,
                failure_stage=last_stage or PipelineState.FAILED,
                reason=f"unexpected error: {exc}",
                evidence=evidence,
                run_directory=str(self.artifacts.path),
                metrics={"elapsed_seconds": time.perf_counter() - started,
                         "mock_mode": self._mock_mode(), "semantic_guard": semantic_metrics},
            )
            self.artifacts.write_json("result.json", result)
            return result
        finally:
            if self.finalize_artifacts:
                self.artifacts.finalize()

    def _record_semantic(
        self, check: SemanticCheck, attempt: int, stage: PipelineState, history: list[dict]
    ) -> None:
        details = asdict(check)
        payload = {"attempt": attempt, **details}
        history.append(payload)
        self.artifacts.write_json(f"attempt_{attempt}_semantic.json", payload)
        self._event(stage, attempt, "target class consistency check", **details)

    def _event(self, state: PipelineState, attempt: int, message: str, **details) -> None:
        print(f"[{state.value}] {message}")
        self.artifacts.event(state, attempt, message, **details)

    def _timing(self, state: PipelineState, attempt: int, started: float) -> None:
        elapsed = time.perf_counter() - started
        self._event(state, attempt, f"completed in {elapsed:.2f}s", elapsed_seconds=elapsed)

    def _mock_mode(self) -> bool:
        return any(type(component).__name__.startswith(("Heuristic", "Box", "Centroid")) for component in (self.vlm, self.segmenter, self.planner))
