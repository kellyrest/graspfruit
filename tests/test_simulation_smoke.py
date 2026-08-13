import importlib.util

import pytest

from graspfruit.config import SimulationConfig


@pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="MuJoCo optional dependency")
def test_mujoco_scene_observation():
    from graspfruit.simulation import MujocoFruitEnv

    env = MujocoFruitEnv(SimulationConfig(image_width=160, image_height=120, settle_steps=5), headless=True)
    try:
        obs = env.observe()
        assert obs.rgb.shape == (120, 160, 3)
        assert obs.depth_m.shape == (120, 160)
        assert (obs.depth_m > 0).any()
        assert len(env.fruit_ids) == 9
        assert env.model.body("blue_bin").id >= 0
        assert env.model.body("green_bin").id >= 0
        assert (
            env.mj.mj_name2id(env.model, env.mj.mjtObj.mjOBJ_BODY, "black_bin") == -1
        )
    finally:
        env.close()
