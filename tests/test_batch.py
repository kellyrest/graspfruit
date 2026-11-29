import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from graspfruit import batch


def write_episode(call, *, status="DONE", attempts=1, events=None):
    """Produce only the artifacts the child process really owns."""
    config = yaml.safe_load(Path(call[call.index("--config") + 1]).read_text(encoding="utf-8"))
    root = Path(config["runtime"]["run_root"])
    assert root.is_absolute()
    seed = int(call[call.index("--seed") + 1])
    command = call[call.index("--command") + 1]
    run_dir = root / f"20261110-120000-seed{seed}"
    run_dir.mkdir(parents=True)
    metadata = {"seed": seed, "command": command, "created_at": 1794283200.0}
    payload = {
        "status": status,
        "command": command,
        "attempts": attempts,
        "failure_stage": "PLAN_GRASP" if status == "FAILED" else None,
        "reason": "no reachable candidates" if status == "FAILED" else "",
        "evidence": [] if status == "FAILED" else [
            {"success": True, "confidence": 0.9, "reason": "pick", "measurements": {}},
            {"success": True, "confidence": 0.9, "reason": "place", "measurements": {}},
        ],
        "run_directory": str(run_dir),
        "metrics": {"elapsed_seconds": 12.5, "mock_mode": "--mock-perception" in call},
    }
    (run_dir / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    if events is None:
        events = [{"timestamp": 1.0, "state": status, "attempt": attempts,
                   "message": "task completed" if status == "DONE" else "attempt failed",
                   "details": {} if status == "DONE" else {"error": payload["reason"]}}]
    (run_dir / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return root, run_dir, metadata, payload


def invoke(monkeypatch, tmp_path, writer, *, seeds=1, extra=()):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_run(call, **kwargs):
        calls.append(call)
        return SimpleNamespace(returncode=writer(call))

    monkeypatch.setattr(batch.subprocess, "run", fake_run)
    output = tmp_path / "batch_summary.json"
    exit_code = batch.main(["--seeds", str(seeds), "--output", str(output), *extra])
    return exit_code, json.loads(output.read_text(encoding="utf-8")), calls


def test_initialization_failure_cannot_inherit_historical_done(monkeypatch, tmp_path):
    old = tmp_path / "runs" / "20990101-000000-seed0"
    old.mkdir(parents=True)
    (old / "result.json").write_text(
        json.dumps({"status": "DONE", "command": batch.CASES[0], "attempts": 1,
                    "metrics": {"mock_mode": False}}), encoding="utf-8"
    )
    code, summary, calls = invoke(monkeypatch, tmp_path, lambda call: 3)
    row = summary["episodes_detail"][0]
    assert code == 2
    assert len(calls) == 1
    assert row["status"] == "NO_RESULT"
    assert row["exit_code"] == 3
    assert row["reason"]
    assert summary["no_results"] == 1
    assert summary["successes"] == summary["valid_results"] == 0
    assert summary["episodes"] == 1
    assert summary["accepted"] is False


def test_valid_episode_preserves_result_and_uses_isolated_root(monkeypatch, tmp_path):
    roots = []

    def writer(call):
        root, _, _, _ = write_episode(call)
        roots.append(root)
        return 0

    code, summary, calls = invoke(monkeypatch, tmp_path, writer, seeds=3)
    assert code == 2
    assert summary["episodes"] == summary["valid_results"] == summary["successes"] == 3
    assert summary["runner_successes"] == 3
    assert summary["success_rate"] == summary["runner_success_rate"] == 1.0
    assert summary["formal_experiment"] is True
    assert summary["accepted"] is False
    assert summary["acceptance_min_episodes"] == 24
    assert summary["acceptance_scope"] == "runner_status_only"
    assert len(set(roots)) == 3
    assert all(root.is_relative_to(tmp_path) for root in roots)
    for seed, (row, call) in enumerate(zip(summary["episodes_detail"], calls)):
        assert row["seed"] == seed
        assert row["command"] == batch.CASES[seed]
        assert row["status"] == "DONE"
        assert row["attempts"] == 1
        assert row["elapsed_seconds"] == 12.5
        assert row["mock_mode"] is False
        assert "--headless" in call


def test_two_batches_with_same_seeds_do_not_share_artifacts(monkeypatch, tmp_path):
    roots = []

    def writer(call):
        root, _, _, _ = write_episode(call)
        roots.append(root)
        return 0

    invoke(monkeypatch, tmp_path, writer)
    invoke(monkeypatch, tmp_path, writer)
    assert len(set(roots)) == 2
    assert all(root.exists() for root in roots)


@pytest.mark.parametrize("fault", [
    "seed", "metadata_command", "result_command", "run_directory", "missing_metadata",
    "broken_metadata", "broken_result", "multiple_results", "invalid_status",
    "invalid_attempts", "invalid_elapsed", "invalid_mock_mode", "boolean_seed",
])
def test_ambiguous_damaged_or_mismatched_artifacts_are_data_errors(monkeypatch, tmp_path, fault):
    def writer(call):
        root, run_dir, metadata, payload = write_episode(call)
        if fault == "seed":
            metadata["seed"] += 1
        elif fault == "boolean_seed":
            metadata["seed"] = False
        elif fault == "metadata_command":
            metadata["command"] = "another instruction"
        elif fault == "result_command":
            payload["command"] = "another instruction"
        elif fault == "run_directory":
            payload["run_directory"] = str(tmp_path / "foreign-run")
        elif fault == "invalid_status":
            payload["status"] = "PICK"
        elif fault == "invalid_attempts":
            payload["attempts"] = -1
        elif fault == "invalid_elapsed":
            payload["metrics"]["elapsed_seconds"] = -1
        elif fault == "invalid_mock_mode":
            payload["metrics"]["mock_mode"] = "false"
        (run_dir / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
        (run_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        if fault == "missing_metadata":
            (run_dir / "run.json").unlink()
        elif fault == "broken_metadata":
            (run_dir / "run.json").write_text("{broken", encoding="utf-8")
        elif fault == "broken_result":
            (run_dir / "result.json").write_text("{broken", encoding="utf-8")
        elif fault == "multiple_results":
            other = root / "20261110-120001-seed0"
            other.mkdir()
            (other / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        return 0

    code, summary, _ = invoke(monkeypatch, tmp_path, writer)
    row = summary["episodes_detail"][0]
    assert code == 2
    assert row["status"] == "DATA_ERROR"
    assert row["reason"]
    assert summary["data_errors"] == 1
    assert summary["valid_results"] == summary["successes"] == 0


@pytest.mark.parametrize("mode", ["mock", "unknown"])
def test_mock_or_missing_mode_never_counts_as_formal_success(monkeypatch, tmp_path, mode):
    def writer(call):
        _, run_dir, _, payload = write_episode(call)
        if mode == "unknown":
            del payload["metrics"]["mock_mode"]
        (run_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        return 0

    code, summary, _ = invoke(
        monkeypatch, tmp_path, writer, extra=("--mock-perception",) if mode == "mock" else ()
    )
    assert code == 2
    assert summary["episodes_detail"][0]["status"] == "DONE"
    assert summary["successes"] == 0
    assert summary["valid_results"] == summary["runner_successes"] == 1
    assert summary["runner_success_rate"] == 1.0
    assert summary["formal_experiment"] is False
    assert summary["accepted"] is False


def test_nonzero_process_exit_cannot_count_done(monkeypatch, tmp_path):
    def writer(call):
        write_episode(call)
        return 3

    code, summary, _ = invoke(monkeypatch, tmp_path, writer)
    assert code == 2
    assert summary["episodes_detail"][0]["status"] == "DATA_ERROR"
    assert summary["successes"] == 0


def test_valid_failure_preserves_stage_reason_attempts_and_elapsed(monkeypatch, tmp_path):
    def writer(call):
        write_episode(call, status="FAILED", attempts=5)
        return 2

    code, summary, _ = invoke(monkeypatch, tmp_path, writer)
    row = summary["episodes_detail"][0]
    assert code == 2
    assert row["status"] == "FAILED"
    assert row["failure_stage"] == "PLAN_GRASP"
    assert row["reason"] == "no reachable candidates"
    assert row["attempts"] == 5
    assert row["elapsed_seconds"] == 12.5
    assert summary["valid_results"] == 1
    assert summary["data_errors"] == summary["successes"] == 0


def test_recovered_done_uses_retry_events_and_retains_failure_details(monkeypatch, tmp_path):
    events = [
        {"timestamp": 1.0, "state": "PLAN_GRASP", "attempt": 1,
         "message": "attempt failed", "details": {"error": "empty candidates"}},
        {"timestamp": 2.0, "state": "RETRY", "attempt": 1,
         "message": "re-observing for next attempt", "details": {}},
        {"timestamp": 3.0, "state": "DONE", "attempt": 2,
         "message": "task completed", "details": {}},
    ]

    def writer(call):
        write_episode(call, attempts=2, events=events)
        return 0

    code, summary, _ = invoke(monkeypatch, tmp_path, writer)
    row = summary["episodes_detail"][0]
    assert code == 2
    assert row["status"] == "DONE"
    assert row["recovered"] is True
    assert row["retry_events"] == 1
    assert "empty candidates" in json.dumps(row, ensure_ascii=False)
    assert summary["successes"] == 1


@pytest.mark.parametrize("successes", [19, 20, 24])
def test_acceptance_requires_24_episodes_and_eighty_percent(monkeypatch, tmp_path, successes):
    def writer(call):
        seed = int(call[call.index("--seed") + 1])
        done = seed < successes
        write_episode(call, status="DONE" if done else "FAILED")
        return 0 if done else 2

    code, summary, _ = invoke(monkeypatch, tmp_path, writer, seeds=24)
    accepted = successes >= 20
    assert code == (0 if accepted else 2)
    assert summary["accepted"] is accepted
    assert summary["successes"] == successes
    assert summary["success_rate"] == pytest.approx(successes / 24)
    assert summary["formal_experiment"] is True
    assert summary["valid_results"] == 24
    assert summary["semantic_review"]["status"] == "PENDING"


def test_launch_failure_is_recorded_and_remaining_episodes_still_run(monkeypatch, tmp_path):
    def writer(call):
        if int(call[call.index("--seed") + 1]) == 0:
            raise OSError("child process could not start")
        write_episode(call)
        return 0

    _, summary, calls = invoke(monkeypatch, tmp_path, writer, seeds=2)
    assert len(calls) == 2
    first, second = summary["episodes_detail"]
    assert first["status"] == "NO_RESULT"
    assert first["exit_code"] is None
    assert "could not start" in first["launch_error"]
    assert second["status"] == "DONE"
    assert summary["successes"] == summary["no_results"] == 1
    assert summary["success_rate"] == 0.5


@pytest.mark.parametrize("fault", [
    "missing", "invalid_json", "invalid_object", "empty", "invalid_state", "list_state",
    "negative_attempt", "future_attempt", "boolean_attempt", "invalid_details", "invalid_message",
])
def test_unreadable_event_history_keeps_retry_counts_unknown(monkeypatch, tmp_path, fault):
    def writer(call):
        _, run_dir, _, _ = write_episode(call)
        events_path = run_dir / "events.jsonl"
        if fault == "missing":
            events_path.unlink()
        elif fault == "invalid_json":
            events_path.write_text("{broken\n", encoding="utf-8")
        elif fault == "invalid_object":
            events_path.write_text("null\n", encoding="utf-8")
        elif fault == "empty":
            events_path.write_text("", encoding="utf-8")
        else:
            event = {"state": "DONE", "attempt": 1, "message": "task completed", "details": {}}
            if fault == "invalid_state":
                event["state"] = "UNKNOWN_STAGE"
            elif fault == "list_state":
                event["state"] = ["DONE"]
            elif fault == "negative_attempt":
                event["attempt"] = -1
            elif fault == "future_attempt":
                event["attempt"] = 2
            elif fault == "boolean_attempt":
                event["attempt"] = True
            elif fault == "invalid_details":
                event["details"] = ["error"]
            elif fault == "invalid_message":
                event["message"] = False
            events_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
        return 0

    _, summary, _ = invoke(monkeypatch, tmp_path, writer)
    row = summary["episodes_detail"][0]
    assert row["status"] == "DONE"
    assert row["events_error"]
    assert row["retry_events"] is row["recovered"] is None
    assert row["failed_attempts"] is None
    assert summary["valid_results"] == summary["successes"] == 1


def test_mock_launch_with_false_model_marker_is_data_error(monkeypatch, tmp_path):
    def writer(call):
        _, run_dir, _, payload = write_episode(call)
        payload["metrics"]["mock_mode"] = False
        (run_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        return 0

    _, summary, _ = invoke(monkeypatch, tmp_path, writer, extra=("--mock-perception",))
    assert summary["episodes_detail"][0]["status"] == "DATA_ERROR"
    assert summary["successes"] == 0
    assert summary["formal_experiment"] is False


def test_missing_episode_stays_in_planned_denominator(monkeypatch, tmp_path):
    def writer(call):
        seed = int(call[call.index("--seed") + 1])
        if seed == 1:
            return 3
        write_episode(call)
        return 0

    code, summary, _ = invoke(monkeypatch, tmp_path, writer, seeds=3)
    assert code == 2
    assert summary["episodes"] == 3
    assert summary["valid_results"] == summary["successes"] == 2
    assert summary["no_results"] == 1
    assert summary["success_rate"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("seeds", ["0", "-1"])
def test_nonpositive_seed_count_rejected_without_starting_children(monkeypatch, seeds):
    def unexpected_child(*args, **kwargs):
        pytest.fail("invalid seed count must be rejected before launching subprocesses")

    monkeypatch.setattr(batch.subprocess, "run", unexpected_child)
    with pytest.raises(SystemExit) as exc:
        batch.main(["--seeds", seeds])
    assert exc.value.code == 2
