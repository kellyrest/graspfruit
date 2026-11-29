import pytest

from graspfruit import demo


@pytest.mark.parametrize("sort_all", [False, True])
def test_demo_supplies_initial_inventory_only_for_fresh_single_item_scene(monkeypatch, sort_all):
    captured = {}

    class Robot:
        def __init__(self, config, headless):
            pass

        def reset(self, seed):
            pass

        def close(self):
            pass

    def vlm_factory(config, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(demo, "RunArtifacts", lambda *args: object())
    monkeypatch.setattr(demo, "MujocoFruitEnv", Robot)
    monkeypatch.setattr(demo, "OpenAICompatibleVLM", vlm_factory)
    monkeypatch.setattr(demo, "SAM2Segmenter", lambda config: object())
    monkeypatch.setattr(demo, "GraspNetPlanner", lambda *args, **kwargs: object())
    argv = ["--sort-all"] if sort_all else ["--command", "把离香蕉最近的苹果放进蓝色篮子"]
    demo.build_pipeline(demo.parser().parse_args(argv))
    assert captured["expected_counts"] == (None if sort_all else {"apple": 3, "banana": 3, "pear": 3})
