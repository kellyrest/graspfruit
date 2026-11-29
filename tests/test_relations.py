import json

import numpy as np
import pytest

from graspfruit.config import VLMConfig
from graspfruit.models import GroundingDecision, PipelineError, PipelineState
from graspfruit.relations import INITIAL_SCENE_FRUIT_COUNTS, nearest_relation, resolve_nearest
from graspfruit.vlm import OpenAICompatibleVLM


COMMAND = "把离香蕉最近的苹果放进蓝色篮子"


def instance(name, x, y, confidence=0.95):
    return {"target_name": name, "bbox_norm": [x - 0.01, y - 0.01, x + 0.01, y + 0.01],
            "confidence": confidence}


def decision(box=(0.59, 0.49, 0.61, 0.51)):
    return GroundingDecision(target_name="apple", bbox_norm=box, destination="blue_bin",
                             confidence=0.95, reasoning="model guess")


def test_nearest_replaces_wrong_vlm_target_and_compares_all_references():
    inventory = [instance("apple", 0.6, 0.5), instance("apple", 0.42, 0.68),
                 instance("apple", 0.6, 0.3), instance("banana", 0.42, 0.5),
                 instance("banana", 0.51, 0.67), instance("banana", 0.6, 0.68)]
    result, proof = resolve_nearest(nearest_relation(COMMAND), decision(), inventory, 640, 480)
    assert result.bbox_norm == tuple(inventory[1]["bbox_norm"])
    assert proof["selected_reference_index"] == 4
    assert proof["selection_corrected"] is True
    assert len(proof["target_distances"]) == 3


def test_nearest_distance_uses_image_aspect_ratio():
    inventory = [instance("apple", 0.7, 0.5), instance("apple", 0.5, 0.8),
                 instance("banana", 0.5, 0.5)]
    # Normalized-coordinate distance would incorrectly prefer the first apple.
    result, proof = resolve_nearest(nearest_relation(COMMAND), decision(), inventory, 1000, 100)
    assert result.bbox_norm == tuple(inventory[1]["bbox_norm"])
    assert proof["target_distances"][0]["distance_pixels"] == pytest.approx(30)


@pytest.mark.parametrize("inventory, error", [
    (None, "requires instances"),
    ([instance("apple", 0.2, 0.2)], "missing target or reference"),
    ([instance("apple", 0.2, 0.2), instance("banana", 0.7, 0.7, 0.1)], "uncertain"),
    ([instance("apple", 0.2, 0.2), instance("apple", 0.2, 0.2), instance("banana", 0.7, 0.7)], "duplicated"),
    ([instance("apple", 0.3, 0.5), instance("apple", 0.7, 0.5), instance("banana", 0.5, 0.5)], "ambiguous"),
    ([instance("apple", 0.2, 0.2), instance("banana", 0.4, 0.4),
      instance("banana", 0.5, 0.5), instance("banana", 0.6, 0.6),
      instance("banana", 0.7, 0.7)], "too many banana"),
])
def test_missing_uncertain_duplicate_or_tied_inventory_is_rejected(inventory, error):
    with pytest.raises(ValueError, match=error):
        resolve_nearest(nearest_relation(COMMAND), decision(), inventory, 640, 480)


def test_non_nearest_commands_keep_existing_grounding_path():
    assert nearest_relation("把最右边的苹果放进蓝色篮子") is None


def test_reference_and_target_aliases_cannot_compare_an_instance_to_itself():
    with pytest.raises(ValueError, match="distinct reference"):
        nearest_relation("把离梨最近的鸭梨放进绿色篮子")


def subject_with_responses(responses, expected_counts=None):
    subject = OpenAICompatibleVLM.__new__(OpenAICompatibleVLM)
    subject.config = VLMConfig(api_key="unit-test", repair_attempts=1)
    subject.minimum_confidence = 0.35
    subject.expected_counts = expected_counts
    subject.calls = []

    def request(command, rgb, repair=None):
        subject.calls.append(repair)
        return json.dumps(responses[len(subject.calls) - 1])

    subject._request = request
    return subject


def test_vlm_repairs_missing_inventory_before_returning_checked_target():
    original = decision().model_dump(mode="json")
    repaired = {**original, "instances": [instance("apple", 0.6, 0.5),
                instance("apple", 0.42, 0.68), instance("banana", 0.5, 0.67)]}
    subject = subject_with_responses([original, repaired])
    result = subject.ground(COMMAND, np.zeros((480, 640, 3), np.uint8))
    assert result.bbox_norm == tuple(repaired["instances"][1]["bbox_norm"])
    assert "requires instances" in subject.calls[1]
    assert subject.last_relation_evidence["selection_corrected"]


def test_vlm_does_not_accept_unchecked_nearest_response_after_repair_limit():
    original = decision().model_dump(mode="json")
    subject = subject_with_responses([original, original])
    with pytest.raises(PipelineError, match="requires instances") as error:
        subject.ground(COMMAND, np.zeros((480, 640, 3), np.uint8))
    assert error.value.stage == PipelineState.GROUND
    assert subject.last_relation_evidence is None


def test_qualified_reference_is_not_silently_treated_as_any_reference():
    subject = subject_with_responses([])
    with pytest.raises(PipelineError) as error:
        subject.ground("把离最左边的香蕉最近的苹果放进蓝色篮子", np.zeros((480, 640, 3), np.uint8))
    assert not error.value.retryable
    assert subject.calls == []


@pytest.mark.parametrize("command", [
    "把最小的、离香蕉最近的苹果放进蓝色篮子",
    "把离香蕉最近的苹果中最左的那个放进蓝色篮子",
    "把不是离香蕉最近的苹果放进蓝色篮子",
    "不要把离香蕉最近的苹果放进蓝色篮子",
    "把离香蕉最近的苹果放进蓝色篮子，然后抓梨",
])
def test_extended_or_negated_nearest_commands_are_rejected_before_request(command):
    subject = subject_with_responses([])
    with pytest.raises(PipelineError, match="extra qualifiers") as caught:
        subject.ground(command, np.zeros((480, 640, 3), np.uint8))
    assert not caught.value.retryable
    assert subject.calls == []


def test_fresh_scene_cannot_accept_an_omitted_target_or_reference():
    incomplete = {**decision().model_dump(mode="json"), "instances": [
        instance("apple", 0.6, 0.5), instance("banana", 0.5, 0.67)]}
    subject = subject_with_responses([incomplete, incomplete], INITIAL_SCENE_FRUIT_COUNTS)
    with pytest.raises(PipelineError, match="incomplete"):
        subject.ground(COMMAND, np.zeros((480, 640, 3), np.uint8))
    assert subject.last_relation_evidence is None


def test_fresh_scene_complete_inventory_is_accepted_and_expected_counts_saved():
    complete = {**decision().model_dump(mode="json"), "instances": [
        instance("apple", 0.6, 0.5), instance("apple", 0.42, 0.68),
        instance("apple", 0.6, 0.3), instance("banana", 0.42, 0.5),
        instance("banana", 0.51, 0.67), instance("banana", 0.6, 0.68)]}
    subject = subject_with_responses([complete], INITIAL_SCENE_FRUIT_COUNTS)
    result = subject.ground(COMMAND, np.zeros((480, 640, 3), np.uint8))
    assert result.bbox_norm == tuple(complete["instances"][1]["bbox_norm"])
    assert subject.last_relation_evidence["expected_counts"] == {"apple": 3, "banana": 3}


def test_non_nearest_command_does_not_require_full_scene_inventory():
    subject = subject_with_responses([decision().model_dump(mode="json")], INITIAL_SCENE_FRUIT_COUNTS)
    result = subject.ground("把最右边的苹果放进蓝色篮子", np.zeros((480, 640, 3), np.uint8))
    assert result.target_name == "apple"
    assert subject.last_relation_evidence is None
