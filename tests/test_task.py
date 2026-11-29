from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from graspfruit.batch import CASES
from graspfruit.models import BinName, ExecutionResult, PipelineState
from graspfruit.task import TaskSpec, parse_task


@pytest.mark.parametrize("command,target,reference,selector,destination", [
    ("把离香蕉最近的苹果放进蓝色篮子", "apple", "banana", "nearest", BinName.BLUE),
    ("请把距离苹果最近的香蕉放入绿篮", "banana", "apple", "nearest", BinName.GREEN),
    ("帮我把离鸭梨最近的苹果放到蓝色果篮里！", "apple", "pear", "nearest", BinName.BLUE),
    ("把离香蕉最近的梨放进绿框", "pear", "banana", "nearest", BinName.GREEN),
    ("把香蕉左边较小的苹果放进蓝色篮子", "apple", "banana", "smaller_left_of", BinName.BLUE),
    ("把苹果左侧较小的香蕉放到绿色果篮", "banana", "apple", "smaller_left_of", BinName.GREEN),
    ("把最左边的香蕉放进绿色篮子", "banana", None, "leftmost", BinName.GREEN),
    ("把最左的苹果放进蓝篮", "apple", None, "leftmost", BinName.BLUE),
    ("把最右侧的鸭梨放入绿框", "pear", None, "rightmost", BinName.GREEN),
    ("把较小的苹果放到蓝色的果篮中", "apple", None, "smaller", BinName.BLUE),
    ("把最小香蕉放进绿色篮子", "banana", None, "smallest", BinName.GREEN),
    ("苹果放进蓝篮", "apple", None, "any", BinName.BLUE),
    ("请帮我把青绿色鸭梨放入绿篮", "pear", None, "any", BinName.GREEN),
    ("  请 把 苹果 放进 蓝色 的 篮子 里 。\n", "apple", None, "any", BinName.BLUE),
])
def test_supported_task_grammar(command, target, reference, selector, destination):
    assert parse_task(command) == TaskSpec(target, reference, selector, destination)


@pytest.mark.parametrize("basket", ["蓝篮", "蓝篮子", "蓝色篮子", "蓝色的篮子里", "蓝框", "蓝色果篮", "蓝色的果篮中", "蓝色篮内"])
def test_user_basket_aliases(basket):
    task = parse_task(f"把苹果放进{basket}")
    assert task.target_class == "apple"
    assert task.destination is BinName.BLUE


def test_all_current_batch_commands_parse_independently_of_model_decisions():
    tasks = [parse_task(command) for command in CASES]
    assert [(task.target_class, task.reference_class, task.selector) for task in tasks] == [
        ("banana", None, "leftmost"),
        ("apple", None, "smaller"),
        ("apple", "banana", "nearest"),
    ]


def test_actual_sorting_generated_commands_parse_for_all_three_classes():
    from graspfruit.sorting import SortAllCoordinator

    tasks = []

    class Pipeline:
        def run(self, command):
            tasks.append(parse_task(command))
            return ExecutionResult(status=PipelineState.DONE, command=command, attempts=1)

    artifacts = SimpleNamespace(
        scope=lambda prefix: None,
        write_json=lambda *args: None,
        finalize=lambda: None,
    )
    result = SortAllCoordinator(lambda *args: Pipeline(), artifacts, instances_per_class=1).run()
    assert result["status"] == "DONE"
    assert tasks == [
        TaskSpec("apple", None, "unsorted_tabletop", BinName.BLUE),
        TaskSpec("banana", None, "unsorted_tabletop", BinName.GREEN),
        TaskSpec("pear", None, "unsorted_tabletop", BinName.GREEN),
    ]


@pytest.mark.parametrize("command", [
    "把苹果放进绿篮",
    "把最小的苹果放进绿色篮子",
    "把香蕉放进蓝篮",
    "把梨放入蓝色果篮",
    "把离香蕉最近的苹果放进绿框",
    "把香蕉左边较小的苹果放进绿篮",
    (
        "从桌面待分拣区选择一只尚未分拣的苹果，"
        "优先选择靠近左侧机械臂、位于水果阵列左下或中部且无遮挡的实例，"
        "放进绿框。不要选择已经位于任何框内的水果。"
    ),
])
def test_class_route_conflicts_are_rejected(command):
    with pytest.raises(ValueError, match="route conflict"):
        parse_task(command)


@pytest.mark.parametrize("command", [
    "不要把苹果放进蓝篮", "别把香蕉放入绿篮", "把不是苹果的香蕉放进绿篮",
    "不能把最左边的苹果放进蓝篮", "把不选中的苹果放进蓝篮",
    "把苹果放进蓝篮。不要选择已经位于任何框内的水果。",
])
def test_negation_is_not_silently_discarded(command):
    with pytest.raises(ValueError, match="negation"):
        parse_task(command)


@pytest.mark.parametrize("command", [
    "把苹果和香蕉放进蓝篮", "把苹果与香蕉放进绿篮", "把苹果、梨放进蓝篮",
    "把苹果放进蓝篮，然后把香蕉放进绿篮", "把苹果放进蓝篮再把梨放进绿篮",
    "把苹果放进蓝篮把香蕉放进绿篮", "把苹果放进蓝篮；抓香蕉",
    "把苹果放进蓝篮。把梨放进绿篮", "把苹果放进蓝篮，再把它拿出来",
])
def test_multiple_targets_or_actions_are_rejected(command):
    with pytest.raises(ValueError):
        parse_task(command)


@pytest.mark.parametrize("command", [
    "把中间的苹果放进蓝篮", "把上面的香蕉放进绿篮", "把香蕉右边较小的苹果放进蓝篮",
    "把离机械臂最近的苹果放进蓝篮", "把离橙子最近的苹果放进蓝篮",
    "把离最左边的香蕉最近的苹果放进蓝篮", "把最小的离香蕉最近的苹果放进蓝篮",
    "把离苹果最近的苹果放进蓝篮", "把离梨最近的鸭梨放进绿篮",
    "把离香蕉最近的苹果中最左的那个放进蓝篮",
    "把框[0.1,0.2,0.3,0.4]里的苹果放进蓝篮",
    "把苹果放进红篮", "把苹果放进blue_bin", "把水果放进蓝篮",
    "把苹果放在蓝篮旁边", "抓起苹果", "把离香蕉最近的苹果", "苹果",
])
def test_unknown_selectors_references_or_formats_fail_closed(command):
    with pytest.raises(ValueError):
        parse_task(command)


@pytest.mark.parametrize("command", ["", " \n\t", None, 42])
def test_empty_or_non_string_task_is_rejected(command):
    with pytest.raises(ValueError, match="non-empty string"):
        parse_task(command)


def test_sorting_whitelist_does_not_accept_altered_position_or_extra_actions():
    template = (
        "从桌面待分拣区选择一只尚未分拣的苹果，"
        "优先选择靠近左侧机械臂、位于水果阵列左下或中部且无遮挡的实例，"
        "放进蓝框。不要选择已经位于任何框内的水果。"
    )
    for command in [template.replace("左下或中部", "右上"), template + "然后抓香蕉"]:
        with pytest.raises(ValueError):
            parse_task(command)


def test_task_spec_is_immutable():
    task = parse_task("把苹果放进蓝篮")
    with pytest.raises(FrozenInstanceError):
        task.target_class = "banana"
