import json

import numpy as np
import pytest

from graspfruit.models import PipelineError
from graspfruit.segmentation import build_result, score_masks
from graspfruit.vlm import extract_json


def test_extract_json_from_fenced_response():
    payload = {"target_name": "apple", "confidence": 0.8}
    assert extract_json(f"```json\n{json.dumps(payload)}\n```") == payload


def test_mask_scoring_prefers_box_and_valid_depth():
    masks = np.zeros((2, 10, 10), dtype=bool)
    masks[0, 0:3, 0:3] = True
    masks[1, 3:8, 3:8] = True
    depth = np.ones((10, 10), dtype=float)
    scored = score_masks(masks, np.asarray([0.9, 0.8]), (3, 3, 8, 8), depth)
    assert max(scored)[1] == 1


def test_build_result_rejects_bad_depth():
    mask = np.ones((20, 20), dtype=bool)
    with pytest.raises(PipelineError):
        build_result(mask, 0.8, np.zeros((20, 20)), 10, 0.5)

