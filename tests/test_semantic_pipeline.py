"""Verify that semantic rejection prevents motion and invalidates grounding."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from graspfruit.artifacts import RunArtifacts
from graspfruit.models import (
    BinName,
    GraspCandidate,
    GroundingDecision,
    Observation,
    PipelineState,
    SegmentationResult,
    VerificationEvidence,
)
from graspfruit.pipeline import ClosedLoopPipeline
from graspfruit.semantic import SemanticCheck

COMMAND = "把离香蕉最近的苹果放进蓝色篮子"


def decision(index=0, name="apple", destination=BinName.BLUE):
    left = 0.1 + index * 0.1
    return GroundingDecision(
        target_name=name, destination=destination, reasoning="controlled proposal",
        bbox_norm=(left, 0.1, left + 0.2, 0.3), confidence=1,
    )


class SequenceVLM:
    def __init__(self, decisions=None):
        self.decisions = decisions or [decision(index) for index in range(3)]
        self.calls = 0

    def ground(self, command, rgb):
        self.calls += 1
        return self.decisions[min(self.calls - 1, len(self.decisions) - 1)]


class SolidSegmenter:
    def __init__(self):
        self.boxes = []

    def segment(self, observation, bbox):
        self.boxes.append(bbox)
        return SegmentationResult(
            mask=np.ones((30, 30), dtype=bool), quality=1, center_xy=(15, 15),
            valid_depth_points=900, valid_depth_ratio=1,
        )

    def track(self, before, after, initial):
        return initial


class CountingRobot:
    def __init__(self):
        self.observations = self.picks = self.places = self.safe_returns = 0

    def observe(self):
        self.observations += 1
        return Observation(
            rgb=np.full((30, 30, 3), [190, 25, 25], np.uint8),
            depth_m=np.ones((30, 30), np.float32), intrinsics=np.eye(3),
            camera_to_world=np.eye(4), timestamp=float(self.observations),
        )

    def execute_pick(self, candidate):
        self.picks += 1

    def execute_place(self, destination):
        self.places += 1

    def return_safe(self):
        self.safe_returns += 1


class CountingPlanner:
    def __init__(self):
        self.calls = 0

    def plan(self, observation, segmentation, excluded):
        self.calls += 1
        return [GraspCandidate(
            pose_camera=np.eye(4), pose_world=np.eye(4), width=0.06,
            score=1, source_index=0,
        )]


class PassingVerifier:
    def verify_pick(self, *args):
        return VerificationEvidence(success=True, confidence=1, reason="controlled pass")

    def verify_place(self, *args):
        return VerificationEvidence(success=True, confidence=1, reason="controlled pass")


class SequenceGuard:
    def __init__(self, statuses):
        self.statuses = statuses
        self.expected_classes = []

    def check(self, observation, segmentation, expected_class):
        index = len(self.expected_classes)
        self.expected_classes.append(expected_class)
        status = self.statuses[min(index, len(self.statuses) - 1)]
        return SemanticCheck(
            status=status, expected_class=expected_class,
            observed_class=expected_class if status == "PASS" else "banana",
            reason=f"controlled {status}", measurements={"fixture": True},
        )


def make_pipeline(tmp_path, statuses, proposals=None, max_attempts=3):
    robot, planner, vlm = CountingRobot(), CountingPlanner(), SequenceVLM(proposals)
    segmenter, guard = SolidSegmenter(), SequenceGuard(statuses)
    artifacts = RunArtifacts(tmp_path, COMMAND, 1)
    subject = ClosedLoopPipeline(
        vlm=vlm, segmenter=segmenter, planner=planner, robot=robot,
        verifier=PassingVerifier(), artifacts=artifacts,
        max_attempts=max_attempts, semantic_guard=guard,
    )
    return subject, robot, planner, vlm, segmenter, guard, artifacts


@pytest.mark.parametrize("status", ["CONFLICT", "UNKNOWN"])
def test_semantic_rejection_relocalizes_and_never_sends_motion(tmp_path, status):
    subject, robot, planner, vlm, segmenter, guard, artifacts = make_pipeline(tmp_path, [status])

    result = subject.run(COMMAND)

    assert result.status == PipelineState.FAILED
    assert result.attempts == 3
    assert planner.calls == robot.picks == robot.places == robot.safe_returns == 0
    assert vlm.calls == 3
    assert len(set(segmenter.boxes)) == 3, "Each retry must use the newly grounded proposal"
    assert guard.expected_classes == ["apple"] * 3
    for attempt in range(1, 4):
        evidence = json.loads((artifacts.path / f"attempt_{attempt}_semantic.json").read_text(encoding="utf-8"))
        assert evidence["status"] == status
        assert evidence["expected_class"] == "apple"
        assert evidence["attempt"] == attempt
    metrics = result.metrics["semantic_guard"]
    assert metrics["enabled"] is True
    assert metrics["scope"] == "class_consistency_only"
    assert len(metrics["attempt_checks"]) == 3


@pytest.mark.parametrize("first_status", ["CONFLICT", "UNKNOWN"])
def test_relocalization_can_recover_when_the_new_proposal_passes(tmp_path, first_status):
    subject, robot, planner, vlm, segmenter, guard, _ = make_pipeline(tmp_path, [first_status, "PASS"])

    result = subject.run(COMMAND)

    assert result.status == PipelineState.DONE
    assert result.attempts == 2
    assert vlm.calls == 2
    assert len(set(segmenter.boxes)) == 2
    assert planner.calls == robot.picks == robot.places == 1
    assert robot.safe_returns == 0
    assert guard.expected_classes == ["apple", "apple"]
    assert [entry["status"] for entry in result.metrics["semantic_guard"]["attempt_checks"]] == [first_status, "PASS"]


def test_reference_fruit_is_not_used_as_expected_target_class(tmp_path):
    subject, robot, planner, vlm, _, guard, _ = make_pipeline(tmp_path, ["PASS"])

    result = subject.run(COMMAND)

    assert result.status == PipelineState.DONE
    assert guard.expected_classes == ["apple"]
    assert planner.calls == robot.picks == robot.places == vlm.calls == 1
    task = result.metrics["semantic_guard"]["task"]
    assert task["target_class"] == "apple"
    assert task["reference_class"] == "banana"


@pytest.mark.parametrize("wrong_field", ["class", "route"])
def test_grounding_fields_cannot_override_task_constraints(tmp_path, wrong_field):
    proposal = decision(name="banana", destination=BinName.GREEN) if wrong_field == "class" else (
        GroundingDecision.model_construct(
            target_name="apple", destination=BinName.GREEN, reasoning="invalid provider output",
            bbox_norm=(0.1, 0.1, 0.3, 0.3), confidence=1,
        )
    )
    subject, robot, planner, vlm, segmenter, guard, artifacts = make_pipeline(
        tmp_path, ["PASS"], [proposal], max_attempts=2,
    )

    result = subject.run(COMMAND)

    assert result.status == PipelineState.FAILED
    assert result.failure_stage == PipelineState.GROUND
    assert planner.calls == robot.picks == robot.places == robot.safe_returns == 0
    assert not segmenter.boxes and not guard.expected_classes
    assert vlm.calls == 2
    evidence = json.loads((artifacts.path / "attempt_1_semantic.json").read_text(encoding="utf-8"))
    assert evidence["status"] == "CONFLICT"
    assert evidence["expected_class"] == "apple"
    assert evidence["measurements"]["source"] == "grounding_fields"


def test_unsupported_instruction_stops_before_perception_or_motion(tmp_path):
    subject, robot, planner, vlm, segmenter, guard, _ = make_pipeline(tmp_path, ["PASS"])

    result = subject.run("把苹果和香蕉都扔掉")

    assert result.status == PipelineState.FAILED
    assert result.failure_stage == PipelineState.GROUND
    assert result.attempts == 0
    assert robot.observations == vlm.calls == planner.calls == 0
    assert robot.picks == robot.places == robot.safe_returns == 0
    assert not segmenter.boxes and not guard.expected_classes


@pytest.mark.parametrize("seed,expected_status", [(2, PipelineState.DONE), (5, PipelineState.FAILED)])
def test_default_guard_gates_saved_visual_evidence_before_planning(tmp_path, seed, expected_status):
    batch = (
        Path(__file__).resolve().parents[1]
        / "output/batch-fix-20261110/batches/20261110-140345-c9b3847bcc4c4db6aa59bd204a75b731"
    )
    runs = sorted((batch / f"episode_{seed:03d}/runs").glob("*"))
    if not runs:
        pytest.skip("Saved local batch evidence is not bundled with the source checkout")
    assert len(runs) == 1
    run = runs[0]
    raw_rgb = cv2.imread(str(run / "attempt_1_before_rgb.png"))
    raw_mask = cv2.imread(str(run / "attempt_1_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert raw_rgb is not None and raw_mask is not None
    rgb = cv2.cvtColor(raw_rgb, cv2.COLOR_BGR2RGB)
    mask = raw_mask > 0
    obs = Observation(
        rgb=rgb, depth_m=np.load(run / "attempt_1_before_depth.npy", allow_pickle=False),
        intrinsics=np.eye(3), camera_to_world=np.eye(4), timestamp=0,
    )
    ys, xs = np.nonzero(mask)
    seg = SegmentationResult(
        mask=mask, quality=1, center_xy=(round(float(xs.mean())), round(float(ys.mean()))),
        valid_depth_points=int(mask.sum()), valid_depth_ratio=1,
    )

    class SavedRobot(CountingRobot):
        def observe(self):
            self.observations += 1
            return obs

    class SavedSegmenter(SolidSegmenter):
        def segment(self, observation, bbox):
            self.boxes.append(bbox)
            return seg

    proposal = GroundingDecision.model_validate(
        json.loads((run / "grounding.json").read_text(encoding="utf-8"))
    )
    robot, planner, vlm = SavedRobot(), CountingPlanner(), SequenceVLM([proposal])
    subject = ClosedLoopPipeline(
        vlm=vlm, segmenter=SavedSegmenter(), planner=planner, robot=robot,
        verifier=PassingVerifier(), artifacts=RunArtifacts(tmp_path, COMMAND, seed),
        max_attempts=2,
        # Intentionally use the production default guard, not SequenceGuard.
    )

    result = subject.run(COMMAND)

    assert result.status == expected_status
    checks = result.metrics["semantic_guard"]["attempt_checks"]
    if seed == 5:
        assert vlm.calls == 2
        assert planner.calls == robot.picks == robot.places == robot.safe_returns == 0
        assert all(check["status"] == "CONFLICT" for check in checks)
    else:
        assert vlm.calls == planner.calls == robot.picks == robot.places == 1
        assert checks[0]["status"] == "PASS"
