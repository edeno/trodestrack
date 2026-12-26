"""The starting state must be as uncertain as the first frame leaves it."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from trodestrack.models.ekf import (
    EKFConfig,
    extended_kalman_filter,
)
from trodestrack.models.filter_common import initialize_state
from trodestrack.models.ukf import UKFConfig, unscented_kalman_filter

LED_DISTANCE = 0.04


def _led_pair(center: np.ndarray, heading: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * LED_DISTANCE * np.column_stack([np.cos(heading), np.sin(heading)])
    return center - half, center + half


@pytest.mark.parametrize("speed", [0.0, 0.8])
def test_starting_velocity_is_covered_by_its_uncertainty(speed: float) -> None:
    """LED noise must not turn into a confident but wrong starting velocity."""
    rng = np.random.default_rng(0)
    t = np.arange(5) / 30.0
    truth = np.column_stack([speed * t, np.zeros_like(t)])
    normalized = []
    for _ in range(100):
        leds = [
            jnp.asarray(led + rng.normal(scale=0.01, size=led.shape))
            for led in _led_pair(truth, np.zeros_like(t))
        ]
        state = initialize_state(*leds, jnp.ones(t.size, dtype=bool))
        error = np.asarray(state.mean[2:4]) - [speed, 0.0]
        normalized.append(error**2 / np.diag(np.asarray(state.cov))[2:4])

    assert np.mean(normalized) < 2.0


@pytest.mark.parametrize(
    ("run_filter", "config"),
    [(extended_kalman_filter, EKFConfig), (unscented_kalman_filter, UKFConfig)],
)
def test_first_frame_is_used_once(run_filter, config) -> None:
    """After one frame the position is as uncertain as that frame's LED center."""
    t_cam = np.arange(3) / 30.0
    t_imu = np.arange(20) / 200.0
    leds = _led_pair(np.zeros((3, 2)), np.zeros(3))
    settings = config(state_mode="2d_full", led_distance=LED_DISTANCE)
    result = run_filter(
        settings,
        t_imu,
        np.zeros((t_imu.size, 3)),
        t_cam,
        *leds,
        np.ones(3, dtype=bool),
    )

    variance = np.diag(np.asarray(result.filtered_covariances[0]))[:2]
    expected = settings.measurement_noise_pos / 2
    np.testing.assert_allclose(variance, expected, rtol=0.05)
