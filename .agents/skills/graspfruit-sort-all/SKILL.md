---
name: graspfruit-sort-all
description: Operate and verify the GraspFruit Qwen3-VL closed-loop sorter for all fruit in one MuJoCo scene. Use when asked to sort, clear, or batch-process the tabletop apples, bananas, and green pears; diagnose a sort-all run; or inspect its per-item evidence.
---

# GraspFruit Sort All

Run the repository command from its root:

```powershell
python -m graspfruit.demo --sort-all --seed 7 --record
```

Add `--headless` when no viewer is needed. Use `--mock-perception` only for development; never count mock results as experimental evidence.

## Preserve the contract

- Expect exactly nine tabletop items: three apples, three bananas, and three green pears.
- Keep the routing fixed: apple to `blue_bin`; banana and pear to `green_bin`.
- Select only fruit in the tabletop sorting area. Never re-select fruit already inside any bin.
- Process one item per visual closed loop. Re-observe after every verified placement because all image-space coordinates become stale after robot motion.
- Prefer an unoccluded instance near the left-side robot, especially in the lower-left or
  middle of the fruit array; image isolation alone does not imply robot reachability.
- Stop on the first unverified item. Do not report success unless all nine placements pass pick and place verification.
- Do not use MuJoCo fruit body poses or identity as runtime perception input; they are simulation truth reserved for final scoring and tests.
- Preserve the overhead camera for full-scene grounding and bin verification; do not switch
  to an oblique presentation view during a formal sort-all run.
- When recording, write the synchronised oblique presentation stream to
  `presentation_replay.mp4`; it must never be supplied to Qwen3-VL, SAM, or grasp planning.

## Read the result

Find the latest `runs/*/sort_result.json`. Require:

- `status == "DONE"`
- `expected_items == 9`
- `completed_items == 9`
- every `items[*].result.status == "DONE"`

On failure, report `failed_item`, `reason`, and the matching `item_NN_*` observations, grounding, masks, grasps, and summary. When recording is enabled, use `replay.mp4` for the overhead decision view, `presentation_replay.mp4` for the front presentation view, and the overlays for perception evidence.

## Qwen3-VL setup

Read credentials only from environment variables. The default model is `qwen3-vl-plus` through the configured OpenAI-compatible endpoint:

```powershell
$env:GRASPFRUIT_VLM_API_KEY = "..."
$env:GRASPFRUIT_VLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:GRASPFRUIT_VLM_MODEL = "qwen3-vl-plus"
```
