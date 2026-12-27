import jax.numpy as jnp
import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig
from trodestrack.models.filter_common import initialize_state
from trodestrack.models.process_noise import assemble_Q
from trodestrack.models.quaternion import (
    quaternion_from_rotation_vector,
    quaternion_multiply,
)
from trodestrack.models.state_layout import get_layout


def reference_Q(
    cfg: EKFConfig, theta: float, dt: float, has_vision: bool
) -> jnp.ndarray:
    """Compute process noise Q using the existing EKF-style logic as reference.

    Mirrors the logic in ekf.predict_step for the 8D state:
    - Time-scaled diagonal process diffusion (pos/vel/heading/biases)
    - Optional blackout scaling for pos/vel/bias RW terms
    - IMU input noise mapped via G(theta, dt) with optional blackout scaling
    - Optional bias freeze during blackout (zero-out bias blocks)
    """
    dtype = jnp.float32

    # Base diagonal diffusion scaled by dt
    q_px = jnp.asarray(cfg.process_noise_pos * dt, dtype=dtype)
    q_py = jnp.asarray(cfg.process_noise_pos * dt, dtype=dtype)
    q_vx = jnp.asarray(cfg.process_noise_vel * dt, dtype=dtype)
    q_vy = jnp.asarray(cfg.process_noise_vel * dt, dtype=dtype)
    q_th = jnp.asarray(cfg.heading_noise * dt, dtype=dtype)
    q_bg = jnp.asarray(cfg.process_noise_gyro_bias * dt, dtype=dtype)
    q_bax = jnp.asarray(cfg.process_noise_accel_bias * dt, dtype=dtype)
    q_bay = jnp.asarray(cfg.process_noise_accel_bias * dt, dtype=dtype)

    if cfg.adaptive_q_during_dropout and (not has_vision):
        q_px = q_px * cfg.dropout_q_pos_multiplier
        q_py = q_py * cfg.dropout_q_pos_multiplier
        q_vx = q_vx * cfg.dropout_q_vel_multiplier
        q_vy = q_vy * cfg.dropout_q_vel_multiplier
        q_bg = q_bg * cfg.dropout_q_bias_multiplier
        q_bax = q_bax * cfg.dropout_q_bias_multiplier
        q_bay = q_bay * cfg.dropout_q_bias_multiplier

    Q_proc = jnp.diag(
        jnp.array([q_px, q_py, q_vx, q_vy, q_th, q_bg, q_bax, q_bay], dtype=dtype)
    )

    # IMU input noise mapped into state via G
    std_w = cfg.imu_gyro_noise_density / np.sqrt(dt)
    std_f = cfg.imu_accel_noise_density / np.sqrt(dt)
    Qu = jnp.diag(jnp.array([std_w**2, std_f**2, std_f**2], dtype=dtype))

    if cfg.reduce_imu_noise_during_blackout and (not has_vision):
        Qu = Qu * cfg.blackout_imu_noise_scale

    c, s = jnp.cos(theta), jnp.sin(theta)
    G = jnp.zeros((8, 3), dtype=dtype)
    # ax, ay → vx, vy
    G = G.at[2, 1].set(dt * c).at[2, 2].set(-dt * s)
    G = G.at[3, 1].set(dt * s).at[3, 2].set(dt * c)
    # gz → heading
    G = G.at[4, 0].set(dt)

    Q = Q_proc + G @ Qu @ G.T

    if cfg.freeze_bias_during_blackout and (not has_vision):
        for idx in (5, 6, 7):
            Q = Q.at[idx, :].set(0.0)
            Q = Q.at[:, idx].set(0.0)

    # Symmetrize for safety
    return 0.5 * (Q + Q.T)


def test_assemble_Q_matches_reference_when_vision_present():
    cfg = EKFConfig(
        enable_experimental_accel_translation=True,
        adaptive_q_during_dropout=True,
        reduce_imu_noise_during_blackout=True,
        freeze_bias_during_blackout=True,
    )
    theta = 0.7
    dt = 1.0 / 200.0
    has_vision = True

    Q_ref = reference_Q(cfg, theta, dt, has_vision)
    Q_new = assemble_Q(cfg, theta, dt, n=8, has_vision=has_vision, dtype=jnp.float32)

    assert jnp.allclose(Q_new, Q_ref, rtol=1e-6, atol=1e-8)


def test_assemble_Q_matches_reference_in_blackout_with_bias_freeze():
    cfg = EKFConfig(
        adaptive_q_during_dropout=True,
        reduce_imu_noise_during_blackout=True,
        freeze_bias_during_blackout=True,
        dropout_q_pos_multiplier=10.0,
        dropout_q_vel_multiplier=10.0,
        dropout_q_bias_multiplier=0.1,
        blackout_imu_noise_scale=0.5,
    )

    theta = -1.1
    dt = 0.005
    has_vision = False

    Q_ref = reference_Q(cfg, theta, dt, has_vision)
    Q_new = assemble_Q(cfg, theta, dt, n=8, has_vision=has_vision, dtype=jnp.float32)

    assert jnp.allclose(Q_new, Q_ref, rtol=1e-6, atol=1e-8)


def test_assemble_Q_zeroes_bias_blocks_when_freeze_enabled():
    cfg = EKFConfig(
        freeze_bias_during_blackout=True,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
    )
    Q = assemble_Q(cfg, theta=0.0, dt=0.01, n=8, has_vision=False, dtype=jnp.float32)

    # Bias indices [5,6,7] rows/cols should be zero
    for idx in (5, 6, 7):
        assert jnp.allclose(Q[idx, :], 0.0)
        assert jnp.allclose(Q[:, idx], 0.0)


def test_build_input_noise_cov_supports_3d_accel():
    """Test that build_input_noise_cov can generate 4x4 Qu for 3D accel."""
    from trodestrack.models.process_noise import build_input_noise_cov

    cfg = EKFConfig()
    dt = 0.005

    # Request 4D input noise for [ω_z, f_x, f_y, f_z]
    Qu = build_input_noise_cov(cfg, dt, n_accel=3, dtype=jnp.float32)

    # Should be 4x4 (1 gyro + 3 accel)
    assert Qu.shape == (4, 4)

    # Diagonal structure expected
    assert jnp.allclose(Qu, jnp.diag(jnp.diag(Qu)), atol=1e-8)

    # Gyro noise
    sg = (cfg.imu_gyro_noise_density / np.sqrt(dt)) ** 2
    assert jnp.allclose(Qu[0, 0], sg, rtol=1e-6)

    # Accel noise (all 3 axes should be equal)
    sa = (cfg.imu_accel_noise_density / np.sqrt(dt)) ** 2
    assert jnp.allclose(Qu[1, 1], sa, rtol=1e-6)
    assert jnp.allclose(Qu[2, 2], sa, rtol=1e-6)
    assert jnp.allclose(Qu[3, 3], sa, rtol=1e-6)


def test_build_input_noise_cov_supports_3axis_gyro_and_3d_accel():
    """Quaternion orientation modes use full 6-axis IMU input noise."""
    from trodestrack.models.process_noise import build_input_noise_cov

    cfg = EKFConfig()
    dt = 0.005

    Qu = build_input_noise_cov(cfg, dt, n_accel=3, n_gyro=3, dtype=jnp.float32)

    assert Qu.shape == (6, 6)
    sg = (cfg.imu_gyro_noise_density / np.sqrt(dt)) ** 2
    sa = (cfg.imu_accel_noise_density / np.sqrt(dt)) ** 2
    assert jnp.allclose(jnp.diag(Qu)[:3], sg, rtol=1e-6)
    assert jnp.allclose(jnp.diag(Qu)[3:], sa, rtol=1e-6)


def test_input_noise_cov_matches_density_to_sample_std():
    """Noise density conversion must match simulator per-sample convention."""
    from trodestrack.models.process_noise import build_input_noise_cov
    from trodestrack.sim.utils import density_to_sample_std

    cfg = EKFConfig()
    dt = 1.0 / 200.0

    Qu = build_input_noise_cov(cfg, dt, n_accel=2, dtype=jnp.float32)

    gyro_var = density_to_sample_std(cfg.imu_gyro_noise_density, dt) ** 2
    accel_var = density_to_sample_std(cfg.imu_accel_noise_density, dt) ** 2

    assert jnp.allclose(Qu[0, 0], gyro_var, rtol=1e-6)
    assert jnp.allclose(Qu[1, 1], accel_var, rtol=1e-6)
    assert jnp.allclose(Qu[2, 2], accel_var, rtol=1e-6)


def test_assemble_Q_14d_quaternion_mode_uses_gyro_noise_density():
    """Quaternion Q should not ignore full-gyro input noise."""
    cfg_low = EKFConfig(
        state_mode="2d_cam_6dof_imu_orientation",
        imu_gyro_noise_density=1e-6,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )
    cfg_high = EKFConfig(
        state_mode="2d_cam_6dof_imu_orientation",
        imu_gyro_noise_density=1.0,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )

    Q_low = assemble_Q(cfg_low, theta=0.0, dt=0.01, n=14, has_vision=True)
    Q_high = assemble_Q(cfg_high, theta=0.0, dt=0.01, n=14, has_vision=True)

    assert Q_high[5, 5] > Q_low[5, 5]
    assert Q_high[6, 6] > Q_low[6, 6]
    assert Q_high[7, 7] > Q_low[7, 7]


def test_assemble_Q_14d_accel_translation_uses_accel_noise_density():
    """Experimental accel translation should include accel input noise in Q."""
    cfg_low = EKFConfig(
        state_mode="2d_cam_6dof_imu_orientation",
        enable_experimental_accel_translation=True,
        imu_accel_noise_density=1e-6,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )
    cfg_high = EKFConfig(
        state_mode="2d_cam_6dof_imu_orientation",
        enable_experimental_accel_translation=True,
        imu_accel_noise_density=1.0,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )

    Q_low = assemble_Q(cfg_low, theta=0.0, dt=0.01, n=14, has_vision=True)
    Q_high = assemble_Q(cfg_high, theta=0.0, dt=0.01, n=14, has_vision=True)

    assert Q_high[2, 2] > Q_low[2, 2]
    assert Q_high[3, 3] > Q_low[3, 3]


def test_assemble_Q_16d_3d_mode_maps_accel_noise_to_z_velocity():
    """Full 3D mode should include z accel input noise in Q."""
    cfg_low = EKFConfig(
        state_mode="3d_cam_6dof_imu",
        enable_experimental_accel_translation=True,
        imu_accel_noise_density=1e-6,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )
    cfg_high = EKFConfig(
        state_mode="3d_cam_6dof_imu",
        enable_experimental_accel_translation=True,
        imu_accel_noise_density=1.0,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )

    Q_low = assemble_Q(cfg_low, theta=0.0, dt=0.01, n=16, has_vision=True)
    Q_high = assemble_Q(cfg_high, theta=0.0, dt=0.01, n=16, has_vision=True)

    assert Q_high[3, 3] > Q_low[3, 3]
    assert Q_high[4, 4] > Q_low[4, 4]
    assert Q_high[5, 5] > Q_low[5, 5]


def test_assemble_Q_for_10d_state_with_3d_accel():
    """Test assemble_Q() with 10D state (2D pos + 3D vel + 3D accel bias)."""
    cfg = EKFConfig(
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
    )
    theta = 0.5
    dt = 0.005
    has_vision = True

    # 10D state: [x, y, vx, vy, vz, θ, b_gz, b_ax, b_ay, b_az]
    Q = assemble_Q(cfg, theta, dt, n=10, has_vision=has_vision, dtype=jnp.float32)

    # Check shape
    assert Q.shape == (10, 10)

    # Check symmetry
    assert jnp.allclose(Q, Q.T, atol=1e-8)

    # Check PSD (all eigenvalues non-negative)
    eigvals = jnp.linalg.eigvalsh(Q)
    assert jnp.all(eigvals >= -1e-8)

    # Verify diagonal entries are positive (process noise should be non-zero)
    diag_entries = jnp.diag(Q)
    assert jnp.all(diag_entries > 0)


def test_assemble_Q_10d_with_blackout_scaling():
    """Test that 10D state respects blackout scaling for all 3 accel bias terms."""
    cfg = EKFConfig(
        adaptive_q_during_dropout=True,
        dropout_q_pos_multiplier=10.0,
        dropout_q_vel_multiplier=10.0,
        dropout_q_bias_multiplier=0.1,
        reduce_imu_noise_during_blackout=True,
        blackout_imu_noise_scale=0.5,
    )
    theta = 0.0
    dt = 0.01

    Q_vision = assemble_Q(cfg, theta, dt, n=10, has_vision=True, dtype=jnp.float32)
    Q_blackout = assemble_Q(cfg, theta, dt, n=10, has_vision=False, dtype=jnp.float32)

    # Position noise should increase during blackout (indices 0, 1)
    assert Q_blackout[0, 0] > Q_vision[0, 0] * 5  # ~10x multiplier
    assert Q_blackout[1, 1] > Q_vision[1, 1] * 5

    # Velocity noise should increase during blackout (indices 2, 3, 4)
    assert Q_blackout[2, 2] > Q_vision[2, 2] * 5
    assert Q_blackout[3, 3] > Q_vision[3, 3] * 5
    assert Q_blackout[4, 4] > Q_vision[4, 4] * 5  # vz

    # Bias noise should decrease during blackout (indices 6, 7, 8, 9)
    # Note: bias indices are [6: b_gz, 7-9: b_ax, b_ay, b_az]
    assert Q_blackout[6, 6] < Q_vision[6, 6]  # b_gz
    assert Q_blackout[7, 7] < Q_vision[7, 7]  # b_ax
    assert Q_blackout[8, 8] < Q_vision[8, 8]  # b_ay
    assert Q_blackout[9, 9] < Q_vision[9, 9]  # b_az (NEW!)


def test_assemble_Q_10d_freezes_all_biases_during_blackout():
    """Test that freeze_bias_during_blackout zeros all 4 bias terms in 10D state."""
    cfg = EKFConfig(
        freeze_bias_during_blackout=True,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
    )
    Q = assemble_Q(cfg, theta=0.0, dt=0.01, n=10, has_vision=False, dtype=jnp.float32)

    # Bias indices in 10D: [6: b_gz, 7: b_ax, 8: b_ay, 9: b_az]
    # All bias rows/cols should be zero during blackout
    for idx in (6, 7, 8, 9):
        assert jnp.allclose(Q[idx, :], 0.0, atol=1e-10)
        assert jnp.allclose(Q[:, idx], 0.0, atol=1e-10)


# Property-based regression guards for assemble_Q.
#
# These tests replace the deleted regression/test_q_refactor_parity.py and
# regression/test_smoother_q_refactor_parity.py — both pinned to a 2024
# snapshot of assemble_Q via a hand-rolled reference. Property tests
# (symmetry, PSD, linear scaling in dt, monotonic in noise density) make
# regression guarantees that survive future refactors without snapshot drift.


def _assert_symmetric_psd(Q: jnp.ndarray, atol: float = 1e-6) -> None:
    """assemble_Q output must be symmetric and positive semidefinite."""
    assert jnp.allclose(Q, Q.T, atol=atol), "Q is not symmetric"
    eigvals = jnp.linalg.eigvalsh(Q)
    assert jnp.all(eigvals >= -atol), (
        f"Q is not PSD (min eigval {float(eigvals.min())})"
    )


@pytest.mark.parametrize(
    "n, state_mode",
    [
        (8, "2d_full"),
        (10, "2d_cam_3d_imu"),
    ],
)
@pytest.mark.parametrize("has_vision", [True, False])
def test_assemble_Q_symmetric_and_psd(
    n: int, state_mode: str, has_vision: bool
) -> None:
    cfg = EKFConfig(state_mode=state_mode)
    Q = assemble_Q(
        cfg, theta=0.7, dt=0.005, n=n, has_vision=has_vision, dtype=jnp.float32
    )
    assert Q.shape == (n, n)
    _assert_symmetric_psd(Q)


def test_assemble_Q_scales_linearly_with_dt_when_imu_noise_off() -> None:
    """With IMU input noise mapping off (G=0 contribution), Q ∝ dt.

    The base diagonal process diffusion Q_proc is constructed as
    cfg.process_noise_* * dt, so doubling dt doubles Q_proc exactly. The
    G·Qu·G^T term scales differently (G has dt factors and Qu has 1/dt),
    so we suppress it via tiny gyro/accel densities to isolate the
    process diffusion term.
    """
    cfg = EKFConfig(
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
        imu_gyro_noise_density=1e-12,
        imu_accel_noise_density=1e-12,
    )
    dt1 = 0.005
    dt2 = 0.010

    Q1 = assemble_Q(cfg, theta=0.0, dt=dt1, n=8, has_vision=True, dtype=jnp.float32)
    Q2 = assemble_Q(cfg, theta=0.0, dt=dt2, n=8, has_vision=True, dtype=jnp.float32)

    # Q2 ≈ 2 * Q1 on the diagonal positions/biases (process diffusion path)
    process_diag_indices = (0, 1, 2, 3, 4, 5, 6, 7)
    for idx in process_diag_indices:
        ratio = float(Q2[idx, idx]) / float(Q1[idx, idx])
        assert abs(ratio - 2.0) < 1e-4, (
            f"Q[{idx},{idx}] should scale linearly with dt: ratio={ratio:.6f}"
        )


@pytest.mark.parametrize("which", ["gyro", "accel"])
def test_assemble_Q_monotonic_in_imu_noise_density(which: str) -> None:
    """Doubling an IMU noise density must not decrease the corresponding Q block."""
    kwargs_low = {"imu_gyro_noise_density": 1e-3, "imu_accel_noise_density": 1e-3}
    kwargs_high = dict(kwargs_low)
    if which == "gyro":
        kwargs_high["imu_gyro_noise_density"] = 1e-2
    else:
        kwargs_high["imu_accel_noise_density"] = 1e-2

    cfg_low = EKFConfig(
        enable_experimental_accel_translation=True,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
        **kwargs_low,
    )
    cfg_high = EKFConfig(
        enable_experimental_accel_translation=True,
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
        **kwargs_high,
    )

    Q_low = assemble_Q(
        cfg_low, theta=0.5, dt=0.01, n=8, has_vision=True, dtype=jnp.float32
    )
    Q_high = assemble_Q(
        cfg_high, theta=0.5, dt=0.01, n=8, has_vision=True, dtype=jnp.float32
    )

    diag_low = jnp.diag(Q_low)
    diag_high = jnp.diag(Q_high)
    # Q_high must be ≥ Q_low element-wise on the diagonal (more noise → more uncertainty).
    assert bool(jnp.all(diag_high >= diag_low - 1e-8)), (
        "Doubling noise density must not decrease diagonal Q"
    )
    # And at least one element strictly increased (otherwise the density param was ignored).
    assert bool(jnp.any(diag_high > diag_low + 1e-8)), (
        f"No diagonal Q element increased when {which} noise density doubled"
    )


def test_assemble_Q_rotation_invariant_for_diagonal_process_terms() -> None:
    """Pure diagonal process noise must not depend on heading theta.

    The process diffusion Q_proc has no rotation; only G(theta) varies with
    theta. With IMU input noise suppressed, Q should be identical across
    theta values.
    """
    cfg = EKFConfig(
        adaptive_q_during_dropout=False,
        reduce_imu_noise_during_blackout=False,
        freeze_bias_during_blackout=False,
        imu_gyro_noise_density=1e-12,
        imu_accel_noise_density=1e-12,
    )

    Q0 = assemble_Q(cfg, theta=0.0, dt=0.01, n=8, has_vision=True, dtype=jnp.float32)
    Q_pi4 = assemble_Q(
        cfg, theta=jnp.pi / 4, dt=0.01, n=8, has_vision=True, dtype=jnp.float32
    )
    Q_pi = assemble_Q(
        cfg, theta=jnp.pi, dt=0.01, n=8, has_vision=True, dtype=jnp.float32
    )

    assert jnp.allclose(Q0, Q_pi4, atol=1e-8)
    assert jnp.allclose(Q0, Q_pi, atol=1e-8)


def _angle_variances(quat_cov: jnp.ndarray, quat: jnp.ndarray) -> np.ndarray:
    """Variance of small rotations about x, y, z of the world, ``(3,)``."""
    to_angle = []
    for axis in np.eye(3):
        tangent = quaternion_multiply(jnp.array([0.0, *axis]), quat)
        to_angle.append(2.0 * np.asarray(tangent))
    jacobian = np.stack(to_angle)
    return np.diag(jacobian @ np.asarray(quat_cov) @ jacobian.T)


@pytest.mark.parametrize(
    "state_mode", ["2d_cam_6dof_imu_orientation", "3d_cam_6dof_imu"]
)
@pytest.mark.parametrize("yaw", [0.0, 1.0, np.pi])
def test_quaternion_noise_equals_the_configured_angle_noise(
    state_mode: str, yaw: float
) -> None:
    """Both heading settings mean the same in quaternion and scalar-heading modes."""
    config = EKFConfig(
        state_mode=state_mode, process_noise_heading=2e-3, imu_gyro_noise_density=0.1
    )
    layout = get_layout(state_mode)
    quat = quaternion_from_rotation_vector(jnp.array([0.0, 0.0, yaw]))
    idx = np.array(layout.heading_idx)
    dt = 0.01

    Q = assemble_Q(
        config, yaw, dt, layout.n, has_vision=True, orientation_quaternion=quat
    )

    np.testing.assert_allclose(
        _angle_variances(Q[np.ix_(idx, idx)], quat), (2e-3 + 0.1**2) * dt, rtol=1e-3
    )


@pytest.mark.parametrize("heading", [0.0, 2.0, np.pi])
def test_quaternion_start_is_as_uncertain_as_scalar_heading(heading: float) -> None:
    layout = get_layout("2d_cam_6dof_imu_orientation")
    half = 0.02 * jnp.array([[np.cos(heading), np.sin(heading)]])
    state = initialize_state(-half, half, jnp.ones(1, dtype=bool), layout=layout)

    idx = np.array(layout.heading_idx)
    roll_pitch_yaw = _angle_variances(state.cov[np.ix_(idx, idx)], state.mean[idx])
    np.testing.assert_allclose(roll_pitch_yaw[2], (np.pi / 4) ** 2, rtol=1e-3)
    np.testing.assert_allclose(roll_pitch_yaw[:2], 0.35**2, rtol=1e-3)


@pytest.mark.parametrize("state_mode", ["2d_full", "2d_cam_3d_imu"])
def test_accelerometer_noise_counts_only_if_the_accelerometer_is_used(
    state_mode: str,
) -> None:
    layout = get_layout(state_mode)

    def Q(use_accel: bool = False, **noise: float) -> np.ndarray:
        config = EKFConfig(
            state_mode=state_mode,
            enable_experimental_accel_translation=use_accel,
            **noise,
        )
        return np.asarray(
            assemble_Q(config, 0.0, 0.01, layout.n, has_vision=jnp.asarray(True))
        )

    noisy_accel = {"imu_accel_noise_density": 1.0}
    vx, heading = layout.vel_idx[0], layout.heading_idx
    np.testing.assert_array_equal(Q(**noisy_accel), Q())
    assert Q(True, **noisy_accel)[vx, vx] > 2.0 * Q(True)[vx, vx]
    assert Q(imu_gyro_noise_density=1.0)[heading, heading] > 2.0 * Q()[heading, heading]
