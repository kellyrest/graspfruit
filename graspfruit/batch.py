from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import yaml

from .models import ExecutionResult, PipelineState

CASES = [
    "把最左边的香蕉放进绿色篮子",
    "把较小的苹果放进蓝色篮子",
    "把离香蕉最近的苹果放进蓝色篮子",
]


def collect_episode(
    root: Path, seed: int, command: str, exit_code: int | None, mock_requested: bool
) -> dict:
    """Collect only the fresh, private root supplied to this child process."""
    row = {
        "seed": seed,
        "command": command,
        "exit_code": exit_code,
        "status": "NO_RESULT",
        "result_status": None,
        "attempts": None,
        "failure_stage": "NO_RESULT",
        "reason": "no result.json produced by this episode",
        "elapsed_seconds": None,
        "mock_mode": None,
        "valid_result": False,
        "formal_success": False,
        "episode_root": str(root),
        "result_path": None,
        "run_directory": None,
        "retry_events": None,
        "failed_attempts": None,
        "recovered": None,
        "events_error": None,
        "semantic_review": "PENDING",
        "evaluation_path": None,
        "evaluation_error": None,
        "semantic_task_success": None,
        "grounding_target_hit": None,
        "grounding_expected_iou": None,
        "sam_expected_iou": None,
        "false_positive": None,
        "false_negative": None,
        "collateral_max_displacement_m": None,
        "collateral_knocked_count": None,
        "failure_taxonomy": None,
        "grasp_mode": None,
        "motion_planner": None,
        "rrt_triggered": None,
        "slip_count": None,
        "collision_rejections": None,
        "total_planning_time_s": None,
    }
    result_files = sorted(root.glob("*/result.json"))
    row["result_paths"] = [str(path) for path in result_files]
    if not result_files:
        return row
    try:
        if len(result_files) != 1:
            raise ValueError(f"expected exactly one result.json, found {len(result_files)}")
        result_path = result_files[0]
        row["result_path"] = str(result_path)
        directory = result_path.parent.resolve()
        row["run_directory"] = str(directory)
        if not directory.is_relative_to(root.resolve()):
            raise ValueError("run directory is outside the episode root")
        metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise TypeError("run.json must contain an object")
        if type(metadata.get("seed")) is not int or metadata["seed"] != seed:
            raise ValueError("run.json seed does not match the requested seed")
        if metadata.get("command") != command:
            raise ValueError("run.json command does not match the requested command")
        raw = result_path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        required = {
            "status",
            "command",
            "attempts",
            "failure_stage",
            "reason",
            "evidence",
            "run_directory",
            "metrics",
        }
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("result.json is not a complete ExecutionResult object")
        row["result_status"] = payload["status"]
        result = ExecutionResult.model_validate_json(raw, strict=True)
        if result.status not in (PipelineState.DONE, PipelineState.FAILED):
            raise ValueError("result status must be DONE or FAILED")
        if result.command != command:
            raise ValueError("result.json command does not match the requested command")
        if not result.run_directory or Path(result.run_directory).resolve() != directory:
            raise ValueError("result run_directory does not match its actual directory")
        if result.status == PipelineState.DONE:
            if exit_code != 0 or result.attempts < 1 or result.failure_stage is not None:
                raise ValueError("DONE result conflicts with exit code, attempts or failure stage")
            if len(result.evidence) < 2 or not all(e.success for e in result.evidence[-2:]):
                raise ValueError("DONE result is missing successful pick and place evidence")
        elif exit_code != 2 or result.failure_stage is None:
            raise ValueError("FAILED result conflicts with exit code or failure stage")
        elapsed = result.metrics.get("elapsed_seconds")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed_seconds must be a finite nonnegative number")
        mock_mode = result.metrics.get("mock_mode")
        if mock_mode is not None and type(mock_mode) is not bool:
            raise ValueError("mock_mode must be a boolean when present")
        if type(mock_mode) is bool and mock_mode != mock_requested:
            raise ValueError("mock_mode conflicts with the requested perception mode")
        row.update(
            status=result.status.value,
            attempts=result.attempts,
            failure_stage=result.failure_stage.value if result.failure_stage else None,
            reason=result.reason,
            elapsed_seconds=elapsed,
            mock_mode=mock_mode,
            valid_result=True,
            formal_success=result.status == PipelineState.DONE and mock_mode is False,
        )
        ctrl = result.metrics.get("control_metrics")
        if isinstance(ctrl, dict):
            row.update(
                grasp_mode=ctrl.get("grasp_mode"),
                motion_planner=ctrl.get("motion_planner"),
                rrt_triggered=ctrl.get("rrt_triggered"),
                slip_count=ctrl.get("slip_count"),
                collision_rejections=ctrl.get("collision_rejections"),
                total_planning_time_s=ctrl.get("total_planning_time_s"),
            )
    except (OSError, ValueError, TypeError) as exc:
        row.update(status="DATA_ERROR", failure_stage="DATA_ERROR", reason=str(exc))
        return row

    # Missing or damaged event logs must not turn into a claim of zero retries.
    try:
        events = []
        valid_states = {state.value for state in PipelineState}
        for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if (
                not isinstance(event, dict)
                or event.get("state") not in valid_states
                or type(event.get("attempt")) is not int
                or not 0 <= event["attempt"] <= result.attempts
                or not isinstance(event.get("message"), str)
                or not isinstance(event.get("details", {}), dict)
            ):
                raise ValueError("invalid event object")
            events.append(event)
        if not events:
            raise ValueError("events.jsonl is empty")
        retries = sum(event["state"] == "RETRY" for event in events)
        failures = [
            {
                "stage": event["state"],
                "attempt": event["attempt"],
                "reason": event.get("details", {}).get("error", ""),
            }
            for event in events
            if event["message"] == "attempt failed"
        ]
        row.update(
            retry_events=retries,
            failed_attempts=failures,
            recovered=row["status"] == "DONE" and retries > 0,
        )
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        row["events_error"] = str(exc)

    eval_path = directory / "evaluation.json"
    if eval_path.is_file():
        row["evaluation_path"] = str(eval_path)
        try:
            eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
            if not isinstance(eval_payload, dict) or eval_payload.get("scope") != "offline_mujoco_ground_truth":
                raise ValueError("invalid evaluation.json schema")
            if eval_payload.get("evaluatable") is True:
                sem_ok = bool(eval_payload.get("semantic_task_success"))
                grounding = eval_payload.get("grounding", {})
                segmentation = eval_payload.get("segmentation", {})
                collateral = eval_payload.get("collateral", {})
                row.update(
                    semantic_review="AUTO_GT_PASS" if sem_ok else "AUTO_GT_FAIL",
                    semantic_task_success=sem_ok,
                    grounding_target_hit=grounding.get("target_hit"),
                    grounding_expected_iou=grounding.get("expected_iou"),
                    sam_expected_iou=segmentation.get("expected_iou"),
                    false_positive=bool(eval_payload.get("false_positive")),
                    false_negative=bool(eval_payload.get("false_negative")),
                    collateral_max_displacement_m=collateral.get("max_displacement_m"),
                    collateral_knocked_count=collateral.get("knocked_count"),
                    failure_taxonomy=eval_payload.get("failure_taxonomy"),
                )
        except (OSError, ValueError, TypeError) as exc:
            row["evaluation_error"] = str(exc)
    return row


def _mean_or_none(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def summarize(results: list[dict], mock_requested: bool) -> dict:
    successes = sum(item["formal_success"] for item in results)
    runner_successes = sum(item["status"] == "DONE" for item in results)
    formal = not mock_requested and all(
        item["valid_result"] and item["mock_mode"] is False for item in results
    )
    episodes = len(results)
    rate = successes / episodes

    evaluated = [item for item in results if item.get("semantic_task_success") is not None]
    if evaluated:
        sem_successes = sum(item["semantic_task_success"] is True for item in evaluated)
        grounding_checks = [
            item["grounding_target_hit"]
            for item in evaluated
            if item.get("grounding_target_hit") is not None
        ]
        grounding_ious = [
            float(item["grounding_expected_iou"])
            for item in evaluated
            if isinstance(item.get("grounding_expected_iou"), (int, float))
        ]
        sam_ious = [
            float(item["sam_expected_iou"])
            for item in evaluated
            if isinstance(item.get("sam_expected_iou"), (int, float))
        ]
        collateral_maxes = [
            float(item["collateral_max_displacement_m"])
            for item in evaluated
            if isinstance(item.get("collateral_max_displacement_m"), (int, float))
        ]
        false_positives = sum(item.get("false_positive") is True for item in evaluated)
        false_negatives = sum(item.get("false_negative") is True for item in evaluated)
        taxonomy_counts: dict[str, int] = {}
        for item in evaluated:
            key = item.get("failure_taxonomy") or "unknown"
            taxonomy_counts[key] = taxonomy_counts.get(key, 0) + 1
        semantic_review: dict[str, object] = {
            "status": "AUTO_GROUND_TRUTH",
            "reviewed": len(evaluated),
            "successes": sem_successes,
            "semantic_success_rate": sem_successes / episodes,
            "grounding_accuracy": (
                sum(bool(v) for v in grounding_checks) / len(grounding_checks)
                if grounding_checks
                else None
            ),
            "mean_grounding_iou": _mean_or_none(grounding_ious),
            "mean_sam_iou": _mean_or_none(sam_ious),
            "false_positives": false_positives,
            "false_positive_rate": false_positives / len(evaluated),
            "false_negatives": false_negatives,
            "mean_collateral_displacement_m": _mean_or_none(collateral_maxes),
            "max_collateral_displacement_m": max(collateral_maxes) if collateral_maxes else None,
            "failure_taxonomy_counts": taxonomy_counts,
        }
    else:
        semantic_review = {"status": "PENDING", "reviewed": 0, "successes": None}

    ctrl_rows = [item for item in results if item.get("grasp_mode") is not None]
    control_summary: dict[str, object] = {}
    if ctrl_rows:
        rrt_counts = [int(item.get("rrt_triggered") or 0) for item in ctrl_rows]
        slip_counts = [int(item.get("slip_count") or 0) for item in ctrl_rows]
        col_rejects = [int(item.get("collision_rejections") or 0) for item in ctrl_rows]
        plan_times = [
            float(item["total_planning_time_s"])
            for item in ctrl_rows
            if isinstance(item.get("total_planning_time_s"), (int, float))
        ]
        control_summary = {
            "grasp_modes": sorted({str(item["grasp_mode"]) for item in ctrl_rows}),
            "motion_planners": sorted({str(item["motion_planner"]) for item in ctrl_rows}),
            "episodes_with_control_metrics": len(ctrl_rows),
            "total_rrt_triggered": sum(rrt_counts),
            "total_slip_events": sum(slip_counts),
            "episodes_with_slip": sum(1 for c in slip_counts if c > 0),
            "total_collision_rejections": sum(col_rejects),
            "mean_planning_time_s": _mean_or_none(plan_times),
        }

    return {
        "formal_experiment": formal,
        "successes": successes,
        "episodes": episodes,
        "success_rate": rate,
        "runner_successes": runner_successes,
        "runner_success_rate": runner_successes / episodes,
        "valid_results": sum(item["valid_result"] for item in results),
        "no_results": sum(item["status"] == "NO_RESULT" for item in results),
        "data_errors": sum(item["status"] == "DATA_ERROR" for item in results),
        "failed_results": sum(item["status"] == "FAILED" for item in results),
        "mock_results": sum(item["mock_mode"] is True for item in results),
        "unknown_mode_results": sum(
            item["valid_result"] and item["mock_mode"] is None for item in results
        ),
        "recovered_successes": sum(item["recovered"] is True for item in results),
        "acceptance_threshold": 0.8,
        "acceptance_min_episodes": 24,
        "acceptance_scope": "runner_status_only",
        "accepted": formal and episodes >= 24 and rate >= 0.8,
        "semantic_review": semantic_review,
        "control_summary": control_summary,
        "episodes_detail": results,
    }


def _fmt_pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "N/A"


def _fmt_num(value: float | None, digits: int = 3, suffix: str = "") -> str:
    return f"{value:.{digits}f}{suffix}" if value is not None else "N/A"


def format_markdown_report(summary: dict) -> str:
    """Format a concise Markdown summary suitable for experiment logs and ablations."""
    sem = summary.get("semantic_review", {})
    lines = [
        "# GraspFruit Batch Evaluation Report",
        "",
        f"- **Episodes**: {summary['episodes']} (formal={summary['formal_experiment']}, accepted={summary['accepted']})",
        f"- **Runner DONE**: {summary['runner_successes']}/{summary['episodes']} ({summary['runner_success_rate']:.1%})",
        f"- **Formal Success**: {summary['successes']}/{summary['episodes']} ({summary['success_rate']:.1%})",
    ]
    if sem.get("status") == "AUTO_GROUND_TRUTH":
        lines.extend(
            [
                f"- **GT Semantic Success**: {sem['successes']}/{summary['episodes']} ({_fmt_pct(sem.get('semantic_success_rate'))})",
                f"- **Grounding Instance Accuracy**: {_fmt_pct(sem.get('grounding_accuracy'))}",
                f"- **Mean Grounding Box IoU**: {_fmt_num(sem.get('mean_grounding_iou'), 3)}",
                f"- **Mean SAM Mask IoU**: {_fmt_num(sem.get('mean_sam_iou'), 3)}",
                f"- **False Positives**: {sem['false_positives']} ({_fmt_pct(sem.get('false_positive_rate'))})",
                (
                    "- **Collateral Max Displacement (mean / max)**: "
                    f"{_fmt_num(sem.get('mean_collateral_displacement_m'), 4, ' m')} / "
                    f"{_fmt_num(sem.get('max_collateral_displacement_m'), 4, ' m')}"
                ),
            ]
        )
        counts = sem.get("failure_taxonomy_counts") or {}
        if counts:
            lines.extend(["", "## Outcome & Failure Taxonomy", "", "| Category | Count |", "|---|---:|"])
            for key, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"| `{key}` | {count} |")
    else:
        lines.append("- **GT Semantic Review**: PENDING (no `evaluation.json` found)")
    ctrl = summary.get("control_summary") or {}
    if ctrl:
        lines.extend(
            [
                "",
                "## Control & Motion Planning Summary",
                "",
                f"- **Grasp Mode / Motion Planner**: `{','.join(ctrl.get('grasp_modes', []))}` / `{','.join(ctrl.get('motion_planners', []))}`",
                f"- **RRT-Connect Triggered**: {ctrl.get('total_rrt_triggered', 0)}",
                f"- **Collision Rejections (Pre-Execution)**: {ctrl.get('total_collision_rejections', 0)}",
                f"- **Slip Events**: {ctrl.get('total_slip_events', 0)} (episodes={ctrl.get('episodes_with_slip', 0)})",
                f"- **Mean Planning Time**: {_fmt_num(ctrl.get('mean_planning_time_s'), 4, ' s')}",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the fixed-seed regression protocol")
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--mock-perception", action="store_true")
    parser.add_argument("--config", type=Path, default=None, help="optional YAML overrides for ablation runs")
    parser.add_argument("--grounding-mode", choices=("direct_bbox", "som_3d"), default=None)
    parser.add_argument("--semantic-backend", choices=("hsv", "clip"), default=None)
    parser.add_argument("--grasp-mode", choices=("assist", "physics"), default=None)
    parser.add_argument("--motion-planner", choices=("direct", "rrt_connect"), default=None)
    parser.add_argument("--output", type=Path, default=Path("runs/batch_summary.json"))
    parser.add_argument("--report", type=Path, default=None, help="optional Markdown report output path")
    args = parser.parse_args(argv)
    if args.seeds <= 0:
        parser.error("--seeds must be a positive number of episodes")
    base_override = {}
    if args.config is not None:
        base_override = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.grounding_mode is not None:
        base_override.setdefault("grounding", {})["mode"] = args.grounding_mode
    if args.semantic_backend is not None:
        base_override.setdefault("semantic", {})["backend"] = args.semantic_backend
    if args.grasp_mode is not None:
        base_override.setdefault("simulation", {})["grasp_mode"] = args.grasp_mode
    if args.motion_planner is not None:
        base_override.setdefault("simulation", {})["motion_planner"] = args.motion_planner
    # Reserve a new namespace before launching anything. It remains separate
    # even when two batches use the same seeds and start in the same second.
    batch_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex}"
    batch_root = args.output.resolve().parent / "batches" / batch_id
    batch_root.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in range(args.seeds):
        command = CASES[seed % len(CASES)]
        episode_dir = batch_root / f"episode_{seed:03d}"
        run_root = episode_dir / "runs"
        run_root.mkdir(parents=True, exist_ok=False)
        config_path = episode_dir / "config.yaml"
        episode_cfg = json.loads(json.dumps(base_override))
        episode_cfg.setdefault("runtime", {})["run_root"] = str(run_root)
        config_path.write_text(
            yaml.safe_dump(episode_cfg, allow_unicode=True),
            encoding="utf-8",
        )
        call = [
            sys.executable,
            "-m",
            "graspfruit.demo",
            "--headless",
            "--seed",
            str(seed),
            "--command",
            command,
            "--config",
            str(config_path),
        ]
        if args.mock_perception:
            call.append("--mock-perception")
        started = time.perf_counter()
        exit_code = None
        launch_error = None
        stdout_path, stderr_path = episode_dir / "stdout.log", episode_dir / "stderr.log"
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            try:
                completed = subprocess.run(
                    call,
                    check=False,
                    stdout=stdout,
                    stderr=stderr,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
                exit_code = completed.returncode
            except OSError as exc:
                launch_error = str(exc)
                stderr.write(launch_error + "\n")
        row = collect_episode(run_root, seed, command, exit_code, args.mock_perception)
        row.update(
            subprocess_seconds=time.perf_counter() - started,
            config_path=str(config_path),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            launch_error=launch_error,
        )
        results.append(row)
        print(f"seed={seed}: {row['status']}; exit={exit_code}; {row['reason']}", flush=True)
    summary = summarize(results, args.mock_perception)
    summary.update(batch_id=batch_id, batch_directory=str(batch_root))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(summary, ensure_ascii=False, indent=2)
    (batch_root / "batch_summary.json").write_text(serialized, encoding="utf-8")
    args.output.write_text(serialized, encoding="utf-8")
    report_md = format_markdown_report(summary)
    (batch_root / "batch_report.md").write_text(report_md, encoding="utf-8")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_md, encoding="utf-8")
    print(
        f"formal success={summary['successes']}/{len(results)} ({summary['success_rate']:.1%}); "
        f"runner DONE={summary['runner_successes']}; accepted={summary['accepted']}; "
        f"summary={args.output}"
    )
    return 0 if summary["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
