"""Tests for RTS smoother and sigma-point smoother.

This module tests the offline smoothing implementations:
    - RTS (Rauch-Tung-Striebel) smoother for EKF
    - Sigma-point smoother for UKF

Test strategy:
    - Use analytic simulations (stationary, constant velocity, circular)
    - Verify smoother improves upon filter (lower RMSE)
    - Check numerical stability and consistency
    - Verify smoothed covariances are smaller than filtered

References:
    - Särkkä (2013) "Bayesian Filtering and Smoothing", Algorithm 8.2 (RTS)
"""

import jax.numpy as jnp
import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.state_layout import get_layout
from trodestrack.models.ukf import UKFConfig, unscented_kalman_filter
from trodestrack.qa.metrics import compute_position_rmse
from trodestrack.runtime.offline import rts_smoother, sigma_point_smoother
from trodestrack.sim.simple import SimOut, simulate_circular, simulate_stationary


class TestRTSSmoother:
    """Test RTS smoother for EKF."""

    @pytest.mark.slow
    def test_rts_smoother_stationary_improves_estimates(self):
        """RTS smoother should improve position estimates on stationary scenario.

        Runtime (observed locally): ~5.1 s
        """
        # Generate stationary simulation
        sim: SimOut = simulate_stationary(seed=42)

        # Run EKF filter
        cfg = EKFConfig(state_mode="2d_cam_3d_imu")
        filter_result = extended_kalman_filter(
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run RTS smoother
        smoother_result = rts_smoother(
            filter_result=filter_result,
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Extract ground truth at camera times
        cam_times = sim["t_cam_exp"]
        truth_x = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 0])
        truth_y = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 1])
        truth_pos = np.column_stack([truth_x, truth_y])  # (N_cam, 2)

        # Compute RMSE: position only
        filtered_pos = np.array(filter_result.filtered_means[:, :2])  # (N_cam, 2)
        smoothed_pos = np.array(smoother_result.smoothed_means[:, :2])  # (N_cam, 2)

        rmse_filter = compute_position_rmse(filtered_pos, truth_pos)
        rmse_smoother = compute_position_rmse(smoothed_pos, truth_pos)

        # Smoother should improve estimates (lower or equal RMSE)
        # For stationary case with excellent measurements, improvement may be minimal
        # Allow small tolerance (100 microns) for numerical effects with low-noise hardware
        # (adaptive dropout Q alters smoothing path; realistic SpikeGadgets noise is very low)
        assert rmse_smoother <= rmse_filter + 1e-4, (
            f"Smoother RMSE {rmse_smoother:.6f} should be <= filter RMSE {rmse_filter:.6f}"
        )

        # Both should be within the acceptance target (2 cm + small tolerance)
        assert rmse_filter < 0.021, f"Filter RMSE {rmse_filter:.4f} exceeds 2 cm"
        assert rmse_smoother < 0.021, f"Smoother RMSE {rmse_smoother:.4f} exceeds 2 cm"

    @pytest.mark.slow
    def test_rts_smoother_circular_improves_bias_estimates(self):
        """RTS smoother should improve gyro bias estimates on circular motion.

        Runtime (observed locally): ~5.2 s
        """
        # Generate circular motion
        sim: SimOut = simulate_circular(seed=42)

        # Run EKF filter
        cfg = EKFConfig(state_mode="2d_cam_3d_imu")
        filter_result = extended_kalman_filter(
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run RTS smoother
        smoother_result = rts_smoother(
            filter_result=filter_result,
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Check final gyro bias estimate. Resolve the index from the
        # actual EKFConfig layout — under the default 10D 2d_cam_3d_imu
        # layout, b_gz is at index 6 (index 5 is the heading), so reading
        # column 5 silently validated heading instead of bias.
        layout = get_layout(cfg.state_mode)
        b_gz_idx = layout.bias_gyro_idx[0]
        true_bias = float(
            sim["bias_gyro"][0]
        )  # rad/s (constant bias, take first element)
        filtered_bias = float(filter_result.filtered_means[-1, b_gz_idx])
        smoothed_bias = float(smoother_result.smoothed_means[-1, b_gz_idx])

        bias_error_filter = abs(filtered_bias - true_bias)
        bias_error_smoother = abs(smoothed_bias - true_bias)

        # Smoother should improve bias estimate
        assert bias_error_smoother <= bias_error_filter, (
            f"Smoother bias error {bias_error_smoother:.6f} should be <= filter {bias_error_filter:.6f}"
        )

    @pytest.mark.slow
    def test_rts_smoother_reduces_covariance(self):
        """RTS smoother should produce smaller covariances than filter.

        Runtime (observed locally): ~5.0 s
        """
        # Generate simple stationary scenario
        sim: SimOut = simulate_stationary(seed=42)

        # Run EKF filter
        cfg = EKFConfig(state_mode="2d_cam_3d_imu")
        filter_result = extended_kalman_filter(
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run RTS smoother
        smoother_result = rts_smoother(
            filter_result=filter_result,
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Compare trace of covariances (sum of variances)
        filter_trace = jnp.trace(filter_result.filtered_covariances, axis1=1, axis2=2)
        smoother_trace = jnp.trace(
            smoother_result.smoothed_covariances, axis1=1, axis2=2
        )

        # Smoother covariances should be smaller (on average)
        mean_filter_trace = float(jnp.mean(filter_trace))
        mean_smoother_trace = float(jnp.mean(smoother_trace))

        assert mean_smoother_trace < mean_filter_trace, (
            f"Smoother cov trace {mean_smoother_trace:.6f} should be < filter {mean_filter_trace:.6f}"
        )

    @pytest.mark.slow
    def test_rts_smoother_deterministic(self):
        """RTS smoother should be deterministic (same inputs → same outputs).

        Runtime (observed locally): ~5.4 s
        """
        # Generate simulation
        sim: SimOut = simulate_stationary(seed=42)

        # Run EKF filter
        cfg = EKFConfig(state_mode="2d_cam_3d_imu")
        filter_result = extended_kalman_filter(
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run RTS smoother twice
        smoother_result_1 = rts_smoother(
            filter_result=filter_result,
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )
        smoother_result_2 = rts_smoother(
            filter_result=filter_result,
            ekf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Results should be identical
        np.testing.assert_allclose(
            smoother_result_1.smoothed_means,
            smoother_result_2.smoothed_means,
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            smoother_result_1.smoothed_covariances,
            smoother_result_2.smoothed_covariances,
            rtol=1e-10,
            atol=1e-12,
        )


class TestSigmaPointSmoother:
    """Test sigma-point smoother for UKF."""

    @pytest.mark.slow
    def test_sigma_point_smoother_stationary_improves_estimates(self):
        """Sigma-point smoother should improve position estimates.

        Runtime (observed locally): ~5.2 s
        """
        # Generate stationary simulation
        sim: SimOut = simulate_stationary(seed=42)

        # Run UKF filter
        cfg = UKFConfig()
        filter_result = unscented_kalman_filter(
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run sigma-point smoother
        smoother_result = sigma_point_smoother(
            filter_result=filter_result,
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Extract ground truth at camera times
        cam_times = sim["t_cam_exp"]
        truth_x = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 0])
        truth_y = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 1])
        truth_pos = np.column_stack([truth_x, truth_y])

        # Compute RMSE: position only
        filtered_pos = np.array(filter_result.filtered_means[:, :2])
        smoothed_pos = np.array(smoother_result.smoothed_means[:, :2])

        rmse_filter = compute_position_rmse(filtered_pos, truth_pos)
        rmse_smoother = compute_position_rmse(smoothed_pos, truth_pos)

        # Smoother should improve estimates (allow small numerical tolerance)
        # Note: For stationary scenarios with excellent camera measurements,
        # the smoother may not improve much and can show tiny numerical degradation
        # due to backward pass accumulation. With realistic SpikeGadgets noise (very low),
        # filter is already near-optimal. We allow 150 µm tolerance (0.15mm).
        assert rmse_smoother <= rmse_filter + 1.5e-4, (
            f"Smoother RMSE {rmse_smoother:.6f} should be <= filter RMSE {rmse_filter:.6f}"
        )

        # Both should be within the acceptance target (2 cm + small tolerance)
        assert rmse_filter < 0.021, f"Filter RMSE {rmse_filter:.4f} exceeds 2 cm"
        assert rmse_smoother < 0.021, f"Smoother RMSE {rmse_smoother:.4f} exceeds 2 cm"

    @pytest.mark.slow
    def test_sigma_point_smoother_reduces_covariance(self):
        """Sigma-point smoother should produce smaller covariances.

        Runtime (observed locally): ~5.0 s
        """
        # Generate simple stationary scenario
        sim: SimOut = simulate_stationary(seed=42)

        # Run UKF filter
        cfg = UKFConfig()
        filter_result = unscented_kalman_filter(
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run sigma-point smoother
        smoother_result = sigma_point_smoother(
            filter_result=filter_result,
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Compare trace of covariances
        filter_trace = jnp.trace(filter_result.filtered_covariances, axis1=1, axis2=2)
        smoother_trace = jnp.trace(
            smoother_result.smoothed_covariances, axis1=1, axis2=2
        )

        mean_filter_trace = float(jnp.mean(filter_trace))
        mean_smoother_trace = float(jnp.mean(smoother_trace))

        assert mean_smoother_trace < mean_filter_trace, (
            f"Smoother cov trace {mean_smoother_trace:.6f} should be < filter {mean_filter_trace:.6f}"
        )

    @pytest.mark.slow
    def test_sigma_point_smoother_deterministic(self):
        """Sigma-point smoother should be deterministic.

        Runtime (observed locally): ~5.4 s
        """
        # Generate simulation
        sim: SimOut = simulate_stationary(seed=42)

        # Run UKF filter
        cfg = UKFConfig()
        filter_result = unscented_kalman_filter(
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
            Z_cam_led1=sim["Z_cam_led1"],
            Z_cam_led2=sim["Z_cam_led2"],
            mask_cam=sim["mask_cam"],
        )

        # Run sigma-point smoother twice
        smoother_result_1 = sigma_point_smoother(
            filter_result=filter_result,
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )
        smoother_result_2 = sigma_point_smoother(
            filter_result=filter_result,
            ukf_config=cfg,
            t_imu=sim["t_imu"],
            U_imu=sim["U_imu"],
            t_cam=sim["t_cam_exp"],
        )

        # Results should be identical
        np.testing.assert_allclose(
            smoother_result_1.smoothed_means,
            smoother_result_2.smoothed_means,
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            smoother_result_1.smoothed_covariances,
            smoother_result_2.smoothed_covariances,
            rtol=1e-10,
            atol=1e-12,
        )


# Strict-improvement smoother regression guards.
#
# The stationary improvement tests above use a low-noise sim where the
# filter is already near-optimal and a buggy smoother could degrade RMSE
# by 100-150 microns and still pass. The tests below run on circular
# motion where any correct smoother MUST strictly improve position RMSE
# by a large margin — locally observed ~36% improvement, so a 5% floor
# leaves room for upstream noise tweaks but catches 10-20% regressions.


@pytest.fixture(scope="module")
def circular_sim_for_smoother() -> SimOut:
    """Circular motion with default sim noise.

    Default cam_noise_std=2 mm with circular motion gives the smoother
    enough information to strictly improve over the forward filter,
    while the filter itself remains well-behaved (no divergence). This
    is the regime where smoother regressions show up clearly.
    """
    return simulate_circular(seed=42)


@pytest.mark.slow
def test_rts_smoother_strictly_improves_circular(
    circular_sim_for_smoother: SimOut,
) -> None:
    """RTS smoother must strictly reduce position RMSE on circular motion."""
    sim = circular_sim_for_smoother
    cfg = EKFConfig(state_mode="2d_cam_3d_imu")
    filter_result = extended_kalman_filter(
        ekf_config=cfg,
        t_imu=sim["t_imu"],
        U_imu=sim["U_imu"],
        t_cam=sim["t_cam_exp"],
        Z_cam_led1=sim["Z_cam_led1"],
        Z_cam_led2=sim["Z_cam_led2"],
        mask_cam=sim["mask_cam"],
    )
    smoother_result = rts_smoother(
        filter_result=filter_result,
        ekf_config=cfg,
        t_imu=sim["t_imu"],
        U_imu=sim["U_imu"],
        t_cam=sim["t_cam_exp"],
    )

    cam_times = sim["t_cam_exp"]
    truth_x = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 0])
    truth_y = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 1])
    truth_pos = np.column_stack([truth_x, truth_y])

    rmse_filter = compute_position_rmse(
        np.array(filter_result.filtered_means[:, :2]), truth_pos
    )
    rmse_smoother = compute_position_rmse(
        np.array(smoother_result.smoothed_means[:, :2]), truth_pos
    )

    assert rmse_smoother < rmse_filter, (
        f"Smoother RMSE {rmse_smoother:.6f} must be strictly < "
        f"filter RMSE {rmse_filter:.6f} on circular sim"
    )
    assert rmse_smoother < rmse_filter * 0.95, (
        f"Smoother improvement < 5% on circular sim: "
        f"filter={rmse_filter:.6f}, smoother={rmse_smoother:.6f}"
    )


@pytest.mark.slow
def test_sigma_point_smoother_strictly_improves_circular(
    circular_sim_for_smoother: SimOut,
) -> None:
    """Sigma-point smoother must strictly reduce position RMSE on circular motion."""
    sim = circular_sim_for_smoother
    cfg = UKFConfig()
    filter_result = unscented_kalman_filter(
        ukf_config=cfg,
        t_imu=sim["t_imu"],
        U_imu=sim["U_imu"],
        t_cam=sim["t_cam_exp"],
        Z_cam_led1=sim["Z_cam_led1"],
        Z_cam_led2=sim["Z_cam_led2"],
        mask_cam=sim["mask_cam"],
    )
    smoother_result = sigma_point_smoother(
        filter_result=filter_result,
        ukf_config=cfg,
        t_imu=sim["t_imu"],
        U_imu=sim["U_imu"],
        t_cam=sim["t_cam_exp"],
    )

    cam_times = sim["t_cam_exp"]
    truth_x = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 0])
    truth_y = np.interp(cam_times, sim["t_imu"], sim["X_truth"][:, 1])
    truth_pos = np.column_stack([truth_x, truth_y])

    rmse_filter = compute_position_rmse(
        np.array(filter_result.filtered_means[:, :2]), truth_pos
    )
    rmse_smoother = compute_position_rmse(
        np.array(smoother_result.smoothed_means[:, :2]), truth_pos
    )

    assert rmse_smoother < rmse_filter, (
        f"Smoother RMSE {rmse_smoother:.6f} must be strictly < "
        f"filter RMSE {rmse_filter:.6f} on circular sim"
    )
    assert rmse_smoother < rmse_filter * 0.95, (
        f"Smoother improvement < 5% on circular sim: "
        f"filter={rmse_filter:.6f}, smoother={rmse_smoother:.6f}"
    )


@pytest.mark.parametrize(
    ("run_filter", "config", "smoother"),
    [
        (extended_kalman_filter, EKFConfig, rts_smoother),
        (unscented_kalman_filter, UKFConfig, sigma_point_smoother),
    ],
)
def test_smoothed_heading_stays_within_half_a_turn(
    run_filter, config, smoother
) -> None:
    """An animal that faces -x sits at the +-180 degree boundary."""
    rng = np.random.default_rng(0)
    t_cam = np.arange(0.0, 10.0, 1.0 / 30.0)
    t_imu = np.arange(0.0, 10.0, 1.0 / 100.0)
    U_imu = np.zeros((t_imu.size, 3))
    U_imu[:, 0] = rng.normal(scale=0.3, size=t_imu.size)
    led1 = np.tile([0.02, 0.0], (t_cam.size, 1)) + rng.normal(
        scale=0.002, size=(t_cam.size, 2)
    )
    led2 = led1 - [0.04, 0.0] + rng.normal(scale=0.002, size=led1.shape)
    mask = np.ones(t_cam.size, dtype=bool)
    settings = config(state_mode="2d_full", led_distance=0.04)

    filtered = run_filter(settings, t_imu, U_imu, t_cam, led1, led2, mask)
    smoothed = smoother(filtered, settings, t_imu, U_imu, t_cam, mask_cam=mask)

    heading = np.asarray(smoothed.smoothed_means)[:, 4]
    assert np.min(np.abs(heading)) > 2.5
    assert np.ptp(np.sign(heading)) == 2, "the heading should cross the boundary"
    assert np.max(np.abs(heading)) <= np.pi + 1e-6
