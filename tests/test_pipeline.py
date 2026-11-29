from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from graspfruit.artifacts import RunArtifacts
from graspfruit.models import (
    BinName,
    GraspCandidate,
    GroundingDecision,
    Observation,
    PipelineError,
    PipelineState,
    SegmentationResult,
    VerificationEvidence,
)
from graspfruit.pipeline import ClosedLoopPipeline


def observation():
    return Observation(
        rgb=np.full((20, 20, 3), [190, 25, 25], np.uint8),
        depth_m=np.ones((20, 20), np.float32),
        intrinsics=np.eye(3), camera_to_world=np.eye(4), timestamp=0,
    )


class VLM:
    def ground(self, command, rgb):
        return GroundingDecision(target_name="apple", reasoning="test", bbox_norm=(0, 0, 1, 1), destination=BinName.BLUE, confidence=1)


class Segmenter:
    def segment(self, obs, bbox):
        return SegmentationResult(mask=np.ones((20, 20), bool), quality=1, center_xy=(10, 10), valid_depth_points=400, valid_depth_ratio=1)

    def track(self, before, after, initial):
        return initial


class Planner:
    def __init__(self, fail_count=0): self.calls, self.fail_count = 0, fail_count
    def plan(self, obs, seg, excluded):
        self.calls += 1
        if self.calls <= self.fail_count:
            raise PipelineError(PipelineState.PLAN_GRASP, "empty")
        return [GraspCandidate(pose_camera=np.eye(4), pose_world=np.eye(4), width=.05, score=1, source_index=0)]


class Robot:
    def __init__(self): self.picks = 0; self.safe = 0
    def observe(self): return observation()
    def execute_pick(self, candidate): self.picks += 1
    def execute_place(self, destination): pass
    def return_safe(self): self.safe += 1
    def grasp_is_reachable(self, pose): return True
    def path_is_clear(self, pose): return True


class Verifier:
    def verify_pick(self, *args): return VerificationEvidence(success=True, confidence=1, reason="ok")
    def verify_place(self, *args): return VerificationEvidence(success=True, confidence=1, reason="ok")


def pipeline(tmp_path: Path, planner):
    robot = Robot()
    artifacts = RunArtifacts(tmp_path, "把苹果放进蓝色篮子", 1)
    return robot, ClosedLoopPipeline(VLM(), Segmenter(), planner, robot, Verifier(), artifacts, 3)


def test_pipeline_success(tmp_path):
    robot, subject = pipeline(tmp_path, Planner())
    result = subject.run("把苹果放进蓝色篮子")
    assert result.status == PipelineState.DONE
    assert result.attempts == 1
    assert robot.picks == 1


def test_retry_limit_and_no_motion_on_empty_candidates(tmp_path):
    robot, subject = pipeline(tmp_path, Planner(fail_count=10))
    result = subject.run("把苹果放进蓝色篮子")
    assert result.status == PipelineState.FAILED
    assert result.attempts == 3
    assert robot.picks == 0
    # Perception/planning failures happen before the robot moves.  Issuing a
    # redundant home trajectory here used to make the viewer appear to move
    # during PLAN_GRASP, so the safety invariant is strictly zero commands.
    assert robot.safe == 0


def test_pear_routes_to_green_bin():
    decision = GroundingDecision(
        target_name="pear",
        reasoning="green pear shares the green bin",
        bbox_norm=(0.1, 0.1, 0.2, 0.3),
        destination="green_bin",
        confidence=1,
    )
    assert decision.destination is BinName.GREEN


def test_wrong_fruit_to_bin_route_is_rejected_before_motion():
    with pytest.raises(ValidationError, match="pear must go to green_bin"):
        GroundingDecision(
            target_name="pear",
            reasoning="wrong model output",
            bbox_norm=(0.1, 0.1, 0.2, 0.3),
            destination="blue_bin",
            confidence=1,
        )


def test_failed_safe_return_is_terminal_and_not_repeated(tmp_path):
    robot, subject = pipeline(tmp_path, Planner())

    def place_with_failed_return(destination):
        raise PipelineError(PipelineState.FAILED, "safe return did not settle", retryable=False)

    robot.execute_place = place_with_failed_return
    result = subject.run("把苹果放进蓝色篮子")
    assert result.status == PipelineState.FAILED
    assert result.attempts == 1
    assert result.failure_stage == PipelineState.FAILED
    assert "safe return did not settle" in result.reason
    assert robot.safe == 0


def test_failed_recovery_stops_and_preserves_both_errors(tmp_path):
    robot, subject = pipeline(tmp_path, Planner())

    def failed_pick(candidate):
        raise PipelineError(PipelineState.PICK, "missed fruit")

    def failed_recovery():
        robot.safe += 1
        raise PipelineError(PipelineState.FAILED, "safe return did not settle", retryable=False)

    robot.execute_pick = failed_pick
    robot.return_safe = failed_recovery
    result = subject.run("把苹果放进蓝色篮子")
    assert result.status == PipelineState.FAILED
    assert result.attempts == 1
    assert "missed fruit" in result.reason
    assert "safe return did not settle" in result.reason
    assert robot.safe == 1
