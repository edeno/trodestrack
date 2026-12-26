"""The smoother corrects the orientation by turning the body, also through large turns."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import (
    apply_correction,
    correction_jacobian,
    difference_jacobian,
    state_difference,
    state_yaw,
)
from trodestrack.models.quaternion import (
    body_rotation_to_quaternion,
    quaternion_from_rotation_vector,
    quaternion_to_rotation_vector,
)
from trodestrack.models.state_layout import get_layout
from trodestrack.runtime.offline import rts_smoother

LAYOUT = get_layout("2d_cam_6dof_imu_orientation")
SPACING = 0.04
CONFIG = EKFConfig(
    led_distance=SPACING, enable_zupt=False, use_mahalanobis_gating=False
)


def _leds(yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * SPACING * np.column_stack([np.cos(yaw), np.sin(yaw)])
    return -half, half


def _yaw(states: jnp.ndarray) -> np.ndarray:
    return np.asarray(jax.vmap(lambda state: state_yaw(state, LAYOUT))(states))


TURNS = [[0.0, 0.0, 0.0], [1e-5, 0.0, 0.0], [0.2, -0.3, 0.1], [1.0, -1.5, 2.0]]


def _tilted_state() -> jnp.ndarray:
    state = np.arange(1.0, LAYOUT.n + 1.0)
    state[list(LAYOUT.heading_idx)] = quaternion_from_rotation_vector(
        jnp.array([0.4, -0.2, 2.5])
    )
    return jnp.asarray(state)


def _correction(state: jnp.ndarray, turn: list[float]) -> jnp.ndarray:
    quat_idx = jnp.array(LAYOUT.heading_idx)
    correction = jnp.linspace(-0.3, 0.3, LAYOUT.n)
    return correction.at[quat_idx].set(
        body_rotation_to_quaternion(state[quat_idx]) @ jnp.array(turn)
    )


@pytest.mark.parametrize("turn", TURNS)
def test_rotation_vector_round_trip(turn: list[float]) -> None:
    quat = quaternion_from_rotation_vector(jnp.array(turn))
    for same_rotation in (quat, -quat):
        np.testing.assert_allclose(
            quaternion_to_rotation_vector(same_rotation), turn, atol=1e-6
        )


@pytest.mark.parametrize("turn", TURNS)
def test_difference_undoes_a_correction(turn: list[float]) -> None:
    state = _tilted_state()
    correction = _correction(state, turn)
    corrected, _ = apply_correction(state, correction, jnp.eye(LAYOUT.n), LAYOUT)
    np.testing.assert_allclose(
        state_difference(corrected, state, LAYOUT), correction, atol=2e-6
    )


@pytest.mark.parametrize("turn", TURNS)
def test_correction_jacobians_match_finite_differences(turn: list[float]) -> None:
    """Both Jacobians, on the directions in which the state can move."""

    state = _tilted_state()
    correction = _correction(state, turn)
    zero_cov = jnp.zeros((LAYOUT.n, LAYOUT.n))
    corrected, _ = apply_correction(state, correction, zero_cov, LAYOUT)
    step = 1e-2

    for axis in jnp.eye(3):
        nudge = _correction(state, list(step * axis)) - _correction(state, [0.0] * 3)
        plus, minus = (
            apply_correction(state, correction + sign * nudge, zero_cov, LAYOUT)[0]
            for sign in (1.0, -1.0)
        )
        moved = 0.5 * (
            state_difference(plus, corrected, LAYOUT)
            - state_difference(minus, corrected, LAYOUT)
        )
        forward = correction_jacobian(state, correction, LAYOUT)
        backward = difference_jacobian(corrected, state, LAYOUT)
        np.testing.assert_allclose(forward @ nudge, moved, atol=2e-6)
        np.testing.assert_allclose(backward @ moved, nudge, atol=2e-6)


@pytest.mark.parametrize("num_iter", [1, 3])
@pytest.mark.parametrize("turn_deg", [20.0, 90.0, 150.0])
def test_smoother_spreads_an_unseen_turn_over_the_gap(
    turn_deg: float, num_iter: int
) -> None:
    """The rat turns at a steady rate while neither the IMU nor the LEDs see it."""

    t_cam = np.arange(0.0, 8.0, 1.0 / 30.0)
    t_imu = np.arange(0.0, 8.0, 0.01)
    t_imu = t_imu[(t_imu <= 3.0) | (t_imu >= 5.0)]
    imu = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], (t_imu.size, 1))
    yaw = np.deg2rad(turn_deg) * np.clip((t_cam - 3.0) / 2.0, 0.0, 1.0)
    visible = (t_cam <= 3.0) | (t_cam >= 5.0)
    leds = [np.where(visible[:, None], led, np.nan) for led in _leds(yaw)]

    inputs = (CONFIG, t_imu, imu, t_cam)
    filtered = extended_kalman_filter(*inputs, *leds, visible)
    smoothed = rts_smoother(filtered, *inputs, num_iter=num_iter, mask_cam=visible)

    error = np.angle(np.exp(1j * (_yaw(smoothed.smoothed_means) - yaw)))
    assert np.rad2deg(np.abs(error)).max() < 0.05 * turn_deg
    # Such a covariance can start another run, which needs it positive definite.
    assert np.linalg.eigvalsh(smoothed.smoothed_covariances).min() > 0.0
