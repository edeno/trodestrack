"""Shared linear algebra must not depend on the units of the state."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import (
    compute_nis_and_loglik,
    gaussian_log_likelihood_masked,
    psd_solve,
)
from trodestrack.models.state_layout import get_layout
from trodestrack.runtime.offline import rts_smoother


@pytest.mark.parametrize("variance", [1.0, 1e-4, 1e-7, 1e-10])
def test_solve_is_exact_at_any_scale(variance: float) -> None:
    """A gain of P / P is one, however small P is."""
    solution = psd_solve(jnp.array([[variance]]), jnp.array([[variance]]))
    assert float(solution[0, 0]) == pytest.approx(1.0, rel=1e-5)


def test_solve_handles_mixed_units() -> None:
    """Meters and slowly drifting biases share one covariance matrix."""
    scale = np.sqrt([1.0, 1e-4, 1e-8])
    correlation = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    matrix = correlation * np.outer(scale, scale)
    rhs = matrix @ np.diag([1.0, 2.0, 3.0])

    solution = np.asarray(psd_solve(jnp.asarray(matrix), jnp.asarray(rhs)))

    # Compare in units where every entry is of order one.
    relative = solution * scale[:, None] / scale[None, :]
    np.testing.assert_allclose(relative, np.diag([1.0, 2.0, 3.0]), atol=1e-4)


def test_solve_of_singular_matrix_stays_finite() -> None:
    """States without any uncertainty occur, and must not produce NaN."""
    matrix = jnp.diag(jnp.array([1e-4, 0.0]))
    solution = psd_solve(matrix, matrix)
    np.testing.assert_allclose(solution, np.diag([1.0, 0.0]), atol=1e-5)


def test_likelihoods_are_exact_for_submillimeter_noise() -> None:
    """The normalized innovation decides which frames are rejected."""
    covariance = np.diag([1e-7, 2e-7, 1e-7, 2e-7]) + 5e-8
    innovation = np.array([4e-4, -3e-4, 2e-4, 5e-4])
    expected_nis = innovation @ np.linalg.solve(covariance, innovation)
    expected = multivariate_normal(np.zeros(4), covariance).logpdf(innovation)

    nis, log_lik = compute_nis_and_loglik(
        jnp.asarray(innovation), jnp.asarray(covariance), True, False, False
    )
    assert float(nis) == pytest.approx(expected_nis, rel=1e-3)
    assert float(log_lik) == pytest.approx(expected, rel=1e-3)

    active = np.array([True, True, False, False])
    expected = multivariate_normal(np.zeros(2), covariance[:2, :2]).logpdf(
        innovation[:2]
    )
    masked = gaussian_log_likelihood_masked(
        jnp.asarray(innovation), jnp.asarray(covariance), jnp.asarray(active)
    )
    assert float(masked) == pytest.approx(expected, rel=1e-3)


def test_smoother_carries_gyro_bias_back_to_the_start() -> None:
    """A nearly constant bias is known equally well throughout the recording."""
    rng = np.random.default_rng(0)
    t_imu = np.arange(0.0, 30.0, 0.01)
    t_cam = np.arange(0.0, 30.0, 1.0 / 30.0)
    gyro = 0.03 + rng.normal(scale=0.002, size=t_imu.size)
    U_imu = np.column_stack([gyro, np.zeros((t_imu.size, 2))])
    leds = [
        np.array([side * 0.02, 0.0]) + rng.normal(scale=0.005, size=(t_cam.size, 2))
        for side in (-1.0, 1.0)
    ]
    config = EKFConfig(state_mode="2d_full", led_distance=0.04, enable_zupt=False)
    mask = np.ones(t_cam.size, dtype=bool)
    filtered = extended_kalman_filter(config, t_imu, U_imu, t_cam, *leds, mask)
    smoothed = rts_smoother(filtered, config, t_imu, U_imu, t_cam)

    bias_idx = get_layout("2d_full").bias_gyro_idx[0]
    variance = np.asarray(smoothed.smoothed_covariances)[:, bias_idx, bias_idx]
    drift = config.process_noise_gyro_bias * t_cam[-1]
    # Going back to the start can only add what the bias may have drifted.
    assert variance[0] <= variance[t_cam.size // 2] + drift
