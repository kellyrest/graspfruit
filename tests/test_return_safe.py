from types import SimpleNamespace

import numpy as np
import pytest

from graspfruit.config import SimulationConfig
from graspfruit.models import PipelineError, PipelineState
from graspfruit.simulation import HOME_Q, MujocoFruitEnv


def servo_env(start, *, stalled=False, speed_pattern=None):
    """Small actuator fixture for command continuity and failure conditions."""
    env = object.__new__(MujocoFruitEnv)
    env.config = SimulationConfig(control_steps=20, timestep=0.01)
    env.arm_qpos = np.arange(6)
    env.arm_dofs = np.arange(6)
    env.data = SimpleNamespace(
        qpos=np.asarray(start, dtype=float).copy(),
        qvel=np.zeros(6),
        # A stale command intentionally differs from the measured arm state.
        ctrl=np.r_[HOME_Q + 0.8, 255.0],
    )
    env._held_joint = 17
    commands = []

    def step(count, held=True):
        assert held is False
        assert env._held_joint is None
        assert env.data.ctrl[6] == 0.0
        for _ in range(count):
            commands.append(env.data.ctrl[:6].copy())
            previous = env.data.qpos.copy()
            if not stalled:
                env.data.qpos[:] = env.data.ctrl[:6]
            env.data.qvel[:] = (env.data.qpos - previous) / env.config.timestep
            if speed_pattern is not None:
                env.data.qvel[:] = speed_pattern(len(commands))

    env._step = step
    return env, commands


def test_return_safe_starts_at_measured_positions_and_scales_command_duration():
    start = HOME_Q + np.asarray([-2.4, 0.4, -0.3, 0.2, 0.0, -1.8])
    env, commands = servo_env(start)
    env.return_safe()

    np.testing.assert_allclose(commands[0], start)
    np.testing.assert_allclose(env.data.qpos, HOME_Q)
    command_speeds = np.diff(np.asarray(commands), axis=0) / env.config.timestep
    assert np.max(np.abs(command_speeds)) <= 1.0 + 1e-9

    short_env, short_commands = servo_env(HOME_Q + 0.1)
    short_env.return_safe()
    assert len(commands) * env.config.timestep >= 3.6
    assert len(commands) > 2 * len(short_commands)


def test_return_safe_raises_if_a_joint_cannot_reach_home():
    env, commands = servo_env(HOME_Q + np.asarray([0.5, 0, 0, 0, 0, 0]), stalled=True)

    with pytest.raises(PipelineError, match="safe return did not settle") as caught:
        env.return_safe()

    assert caught.value.stage == PipelineState.FAILED
    assert caught.value.retryable is False
    assert len(commands) * env.config.timestep <= 4.1


def test_return_safe_requires_a_continuous_low_speed_window():
    # Every fifth sample exceeds the speed limit. Position alone is already
    # perfect, but a briefly quiet sample must not count as a settled arm.
    env, commands = servo_env(
        HOME_Q, speed_pattern=lambda sample: 0.3 if sample % 5 == 0 else 0.0
    )

    with pytest.raises(PipelineError, match="safe return did not settle"):
        env.return_safe()

    assert len(commands) * env.config.timestep <= 4.1


def test_return_safe_returns_real_arm_to_home_and_waits_for_low_speed():
    pytest.importorskip("mujoco")
    env = MujocoFruitEnv(SimulationConfig(), headless=True)
    try:
        # A valid arm pose above the blue bin, far from HOME. Its actuator
        # command already says HOME, reproducing the premature-return state.
        env.data.qpos[env.arm_qpos] = [-4.039, -0.93, 0.79, -1.43, -1.57, -1.95]
        env.data.qvel[env.arm_dofs] = 0.0
        env.data.ctrl[:6] = HOME_Q
        env.mj.mj_forward(env.model, env.data)
        original_step = env._step
        final_states = []

        def record_step(count, held=True):
            for _ in range(count):
                original_step(1, held=held)
                final_states.append(
                    (
                        float(np.max(np.abs(env.data.qpos[env.arm_qpos] - HOME_Q))),
                        float(np.max(np.abs(env.data.qvel[env.arm_dofs]))),
                        env.data.qpos[env.arm_qpos].copy(),
                    )
                )

        env._step = record_step
        env.return_safe()

        stable_samples = int(np.ceil(0.10 / env.config.timestep)) + 1
        assert len(final_states) >= stable_samples
        assert all(error <= 0.025 and speed <= 0.15 for error, speed, _ in final_states[-stable_samples:])
        positions = np.asarray([positions for _, _, positions in final_states[-stable_samples:]])
        assert np.max(np.ptp(positions, axis=0)) <= 0.002
        assert env.last_safe_return["success"]
        np.testing.assert_allclose(env.data.ctrl[:6], HOME_Q)
        assert env._held_joint is None
        assert env.data.ctrl[6] == 0.0
    finally:
        env.close()


def test_return_safe_rejects_position_drift_even_when_error_and_speed_are_small():
    env, commands = servo_env(HOME_Q)

    def drifting_step(count, held=True):
        for _ in range(count):
            commands.append(env.data.ctrl[:6].copy())
            env.data.qpos[:] = HOME_Q
            # Remains inside the position tolerance, but moves too far over
            # every 100 ms window to count as a stationary arm.
            cycle = (len(commands) * env.config.timestep % 0.5) / 0.5
            env.data.qpos[0] += 0.01 * (1 - 4 * abs(cycle - 0.5))
            env.data.qvel[:] = 0.0
            env.data.qvel[0] = 0.08

    env._step = drifting_step
    with pytest.raises(PipelineError, match="safe return did not settle"):
        env.return_safe()
