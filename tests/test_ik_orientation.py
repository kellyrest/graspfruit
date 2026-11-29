"""Orientation and final-iterate regressions using controlled kinematics only."""
from types import SimpleNamespace

import numpy as np
import pytest

from graspfruit import geometry
from graspfruit.config import SimulationConfig
from graspfruit.models import PipelineError
from graspfruit.simulation import MujocoFruitEnv


def axis_angle_matrix(axis, angle):
    """Independent Rodrigues construction for known test rotations."""
    axis = np.array(axis, dtype=float, copy=True)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def kinematic_env(*, translation_enabled=False):
    """A six-DOF API fixture; only world-X translation can optionally move."""
    env = object.__new__(MujocoFruitEnv)
    env.arm_qpos = np.arange(6)
    env.arm_dofs = np.arange(6)
    env.arm_ranges = np.tile([-10.0, 10.0], (6, 1))
    env.site_id = 0
    env.model = SimpleNamespace(nv=6)
    env.data = SimpleNamespace(
        qpos=np.zeros(6),
        site_xpos=np.zeros((1, 3)),
        site_xmat=np.eye(3).reshape(1, 9).copy(),
    )

    def forward(model, data):
        data.site_xpos[0] = [data.qpos[0] if translation_enabled else 0, 0, 0]
        data.site_xmat[0] = np.eye(3).reshape(9)

    def jac_site(model, data, jacp, jacr, site_id):
        if translation_enabled:
            jacp[0, 0] = 1.0

    env.mj = SimpleNamespace(mj_forward=forward, mj_jacSite=jac_site)
    return env


@pytest.mark.parametrize("degrees", [179.0, 180.0])
def test_ik_rejects_immobile_near_half_turn_at_correct_position(degrees):
    env = kinematic_env()
    target = np.eye(4)
    target[:3, :3] = axis_angle_matrix([1, -2, 3], np.deg2rad(degrees))
    original = env.data.qpos.copy()

    result = env._ik(target, max_iterations=2)

    assert result is None, "A matching position cannot excuse a 179/180 degree rotation error"
    np.testing.assert_array_equal(env.data.qpos, original)


@pytest.mark.parametrize("position_error,angle_error", [(0.009, 0.0), (0.0, 0.16)])
def test_ik_iteration_limit_rejects_out_of_tolerance_weighted_best(position_error, angle_error):
    env = kinematic_env()
    target = np.eye(4)
    target[0, 3] = position_error
    target[:3, :3] = axis_angle_matrix([0, 0, 1], angle_error)

    result = env._ik(target, max_iterations=1)

    assert result is None, "Exhaustion must enforce position < 8 mm AND rotation < 0.15 rad"
    np.testing.assert_array_equal(env.data.qpos, np.zeros(6))


def test_ik_accepts_target_reached_by_the_final_iteration_update():
    env = kinematic_env(translation_enabled=True)
    target = np.eye(4)
    target[0, 3] = 0.06

    result = env._ik(target, max_iterations=1)

    assert result is not None, "The last update reaches the target and must be evaluated"
    assert abs(result[0] - 0.06) < 0.008
    np.testing.assert_array_equal(env.data.qpos, np.zeros(6))
    np.testing.assert_array_equal(env.data.site_xpos, np.zeros((1, 3)))


@pytest.mark.parametrize("convergence_phase", ["hold", "compensation"])
def test_move_pose_rejects_correct_joints_and_position_with_wrong_orientation(convergence_phase):
    env = object.__new__(MujocoFruitEnv)
    env.config = SimulationConfig(control_steps=2, timestep=1.0)
    env.arm_qpos = np.arange(6)
    env.site_id = 0
    env.model = SimpleNamespace(actuator_ctrlrange=np.tile([-10.0, 10.0], (6, 1)))
    env.data = SimpleNamespace(
        qpos=np.zeros(6), ctrl=np.zeros(7),
        site_xpos=np.zeros((1, 3)),
        site_xmat=np.eye(3).reshape(1, 9).copy(),
    )
    env._solve_from_current = lambda pose: np.zeros(6)
    step_calls = []

    def step(count, held=True):
        step_calls.append(count)
        env.data.qpos[:] = 0.0
        # Delay position convergence until compensation in the second case.
        env.data.site_xpos[0] = [0.03 if convergence_phase == "compensation" and count == 1 else 0, 0, 0]
        env.data.site_xmat[0] = np.eye(3).reshape(9)

    env._step = step
    target = np.eye(4)
    target[:3, :3] = axis_angle_matrix([1, -2, 3], np.deg2rad(179))

    with pytest.raises(PipelineError, match="motion did not converge"):
        env._move_pose(target)

    assert 240 in step_calls, "Compensation must also reject the unchanged incorrect orientation"


@pytest.mark.parametrize("angle", [0.0, 1e-8, 1e-4, np.deg2rad(179.0), np.pi])
@pytest.mark.parametrize("rotated_current", [False, True])
def test_rotation_vector_error_matches_known_world_axis_angle(angle, rotated_current):
    axis = np.asarray([1.0, -2.0, 3.0])
    axis /= np.linalg.norm(axis)
    current = axis_angle_matrix([-1.0, 0.5, 2.0], 0.73) if rotated_current else np.eye(3)
    expected_delta = axis_angle_matrix(axis, angle)
    target = expected_delta @ current

    error = geometry.rotation_vector_error(current, target)

    assert error.shape == (3,)
    assert np.isfinite(error).all()
    actual_angle = np.linalg.norm(error)
    assert actual_angle == pytest.approx(angle, abs=1e-12)
    reconstructed = axis_angle_matrix(error, actual_angle) if actual_angle > 1e-15 else np.eye(3)
    np.testing.assert_allclose(reconstructed, expected_delta, atol=1e-12, rtol=0)
    # Exactly pi admits either axis sign; all smaller cases have a known sign.
    if angle < np.pi - 1e-8:
        np.testing.assert_allclose(error, axis * angle, atol=1e-12, rtol=0)


@pytest.mark.parametrize("outcome,use_scratch", [
    ("success", True), ("failure", False), ("failure", True),
    ("exception", False), ("exception", True),
])
def test_ik_restores_changed_kinematic_state_on_every_exit(outcome, use_scratch):
    env = kinematic_env(translation_enabled=True)
    env.data.qpos[:] = [0.17, 0.1, 0.2, 0.3, 0.4, 0.5]
    env.mj.mj_forward(env.model, env.data)
    live_original = env.data.qpos.copy()
    data = SimpleNamespace(
        qpos=np.asarray([0.12, 0.6, 0.7, 0.8, 0.9, 1.0]),
        site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9).copy(),
    ) if use_scratch else env.data
    env.mj.mj_forward(env.model, data)
    original = data.qpos.copy()
    original_position = data.site_xpos.copy()
    original_rotation = data.site_xmat.copy()
    target = np.eye(4)
    target[0, 3] = data.qpos[0] + 0.10
    if outcome == "failure":
        # Translation changes, but the angular Jacobian cannot satisfy this.
        target[:3, :3] = axis_angle_matrix([0, 0, 1], 0.3)
    if outcome == "exception":
        original_jac = env.mj.mj_jacSite
        jacobian_positions = []

        def fail_after_first_update(model, state, jacp, jacr, site_id):
            jacobian_positions.append(state.qpos.copy())
            if len(jacobian_positions) == 2:
                raise RuntimeError("controlled Jacobian failure")
            original_jac(model, state, jacp, jacr, site_id)

        env.mj.mj_jacSite = fail_after_first_update
        with pytest.raises(RuntimeError, match="controlled Jacobian failure"):
            env._ik(target, max_iterations=3, data=data)
        assert jacobian_positions[1][0] != original[0], "Exercise restoration after a real update"
    else:
        result = env._ik(target, max_iterations=3, data=data)
        assert (result is not None) == (outcome == "success")

    np.testing.assert_array_equal(data.qpos, original)
    np.testing.assert_array_equal(data.site_xpos, original_position)
    np.testing.assert_array_equal(data.site_xmat, original_rotation)
    np.testing.assert_array_equal(env.data.qpos, live_original)


@pytest.mark.parametrize("degrees", [179.0, 180.0])
def test_ik_converges_near_half_turn_on_minimal_mujoco_hinge(degrees):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body name="rotor">
              <joint name="axis" type="hinge" axis="1 -2 3" limited="false"/>
              <geom type="sphere" size="0.02" mass="1"/>
              <site name="tcp" pos="0 0 0" size="0.005"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    env = object.__new__(MujocoFruitEnv)
    env.mj, env.model, env.data = mujoco, model, mujoco.MjData(model)
    env.arm_qpos = env.arm_dofs = np.asarray([0])
    env.arm_ranges = np.asarray([[-2 * np.pi, 2 * np.pi]])
    env.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    mujoco.mj_forward(model, env.data)
    original_rotation = env.data.site_xmat.copy()
    target = np.eye(4)
    target[:3, :3] = axis_angle_matrix([1, -2, 3], np.deg2rad(degrees))

    result = env._ik(target, max_iterations=80)

    assert result is not None
    # Evaluate the returned joint on separate actual MuJoCo kinematics.
    solved = mujoco.MjData(model)
    solved.qpos[env.arm_qpos] = result
    mujoco.mj_forward(model, solved)
    actual_rotation = solved.site_xmat[env.site_id].reshape(3, 3)
    residual_angle = np.arccos(np.clip((np.trace(target[:3, :3] @ actual_rotation.T) - 1) / 2, -1, 1))
    assert residual_angle < 0.15
    assert np.linalg.norm(target[:3, 3] - solved.site_xpos[env.site_id]) < 0.008
    np.testing.assert_array_equal(env.data.qpos, np.zeros(model.nq))
    np.testing.assert_array_equal(env.data.site_xmat, original_rotation)
