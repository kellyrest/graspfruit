from pathlib import Path

from graspfruit.artifacts import RunArtifacts
from graspfruit.models import ExecutionResult, PipelineState
from graspfruit.sorting import SortAllCoordinator


class FakePipeline:
    def __init__(self, results, commands):
        self.results = results
        self.commands = commands

    def run(self, command):
        self.commands.append(command)
        return self.results.pop(0)


def result(status=PipelineState.DONE, reason=""):
    return ExecutionResult(status=status, command="test", attempts=1, reason=reason)


def coordinator(tmp_path: Path, results):
    artifacts = RunArtifacts(tmp_path, "sort all", 7)
    commands = []

    def factory(_artifacts, _prefix):
        return FakePipeline(results, commands)

    return SortAllCoordinator(factory, artifacts), commands


def test_sort_all_runs_three_instances_of_each_class(tmp_path):
    subject, commands = coordinator(tmp_path, [result() for _ in range(9)])
    summary = subject.run()
    assert summary["status"] == PipelineState.DONE
    assert summary["completed_items"] == 9
    assert [item["target_name"] for item in summary["items"]] == (
        ["apple"] * 3 + ["banana"] * 3 + ["pear"] * 3
    )
    assert all("桌面待分拣区" in command for command in commands)
    assert all("靠近左侧机械臂" in command for command in commands)
    assert "绿框" in commands[-1]


def test_sort_all_stops_on_first_failed_item(tmp_path):
    subject, commands = coordinator(
        tmp_path,
        [result(), result(PipelineState.FAILED, "no grasp")],
    )
    summary = subject.run()
    assert summary["status"] == PipelineState.FAILED
    assert summary["completed_items"] == 1
    assert summary["failed_item"] == 2
    assert len(commands) == 2
