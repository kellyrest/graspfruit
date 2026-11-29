import importlib.util

import numpy as np
import pytest

from graspfruit.config import SimulationConfig


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="MuJoCo optional dependency"
)


@pytest.fixture(scope="module")
def scene_env():
    from graspfruit.simulation import MujocoFruitEnv

    env = MujocoFruitEnv(
        SimulationConfig(image_width=160, image_height=120, settle_steps=500),
        headless=True,
    )
    try:
        yield env
    finally:
        env.close()


def _robot_geoms(model):
    base_id = model.body("base").id
    result = set()
    for geom_id, body_id in enumerate(model.geom_bodyid):
        while body_id:
            if body_id == base_id:
                result.add(geom_id)
                break
            body_id = model.body_parentid[body_id]
    return result


def _robot_table_penetrations(model, data):
    robot_geoms = _robot_geoms(model)
    table_id = model.geom("table").id
    penetrations = []
    for contact in data.contact[: data.ncon]:
        first, second = int(contact.geom1), int(contact.geom2)
        other = second if first == table_id else first if second == table_id else None
        if other in robot_geoms and contact.dist < -1e-6:
            penetrations.append(
                {
                    "body": model.body(model.geom_bodyid[other]).name,
                    "distance_m": float(contact.dist),
                }
            )
    return penetrations


def test_robot_mount_clears_table_before_physics(scene_env):
    from graspfruit.simulation import HOME_Q

    model = scene_env.model
    data = scene_env.mj.MjData(model)
    data.qpos[scene_env.arm_qpos] = HOME_Q
    data.ctrl[:6] = HOME_Q
    scene_env.mj.mj_forward(model, data)

    table_id = model.geom("table").id
    shoulder_id = model.body("shoulder_link").id
    shoulder_collision = [
        geom_id
        for geom_id in range(model.ngeom)
        if model.geom_bodyid[geom_id] == shoulder_id
        and model.geom_contype[geom_id] != 0
    ]
    assert len(shoulder_collision) == 1
    assert model.geom_contype[table_id] != 0
    assert model.geom_conaffinity[table_id] != 0
    assert model.geom_conaffinity[shoulder_collision[0]] != 0
    distance = scene_env.mj.mj_geomDistance(
        model, data, table_id, shoulder_collision[0], 1.0, None
    )
    assert distance > 0.0, f"shoulder intersects tabletop by {-distance:.6f} m"
    assert _robot_table_penetrations(model, data) == []


@pytest.mark.parametrize("seed", [0, 7, 19, 42])
def test_robot_has_no_table_penetration_after_settling(scene_env, seed):
    scene_env.reset(seed)
    assert _robot_table_penetrations(scene_env.model, scene_env.data) == []
    assert np.isfinite(scene_env.data.qpos).all()
