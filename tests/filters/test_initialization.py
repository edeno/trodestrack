"""The starting state must be as uncertain as the first frame leaves it."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from trodestrack.models.ekf import (
    EKFConfig,
    EKFState,
    extended_kalman_filter,
    extended_kalman_filter_3d,
    update_step,
)
from trodestrack.models.filter_common import initialize_state
from trodestrack.models.sensors.camera_position import CameraPositionModel
from trodestrack.models.state_layout import get_layout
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


RUNNING_SPEED = 3.0  # m/s, about as fast as a rat can run


@pytest.mark.parametrize(
    ("run_filter", "config"),
    [(extended_kalman_filter, EKFConfig), (unscented_kalman_filter, UKFConfig)],
)
def test_rat_already_running_at_the_start_is_not_rejected(run_filter, config) -> None:
    """The first frame shows no speed, so the second may be far from the first."""
    t_cam = np.arange(30) / 30.0
    t_imu = np.arange(200) / 200.0
    center = np.column_stack([RUNNING_SPEED * t_cam, np.zeros_like(t_cam)])
    result = run_filter(
        config(led_distance=LED_DISTANCE, use_mahalanobis_gating=True),
        t_imu,
        np.zeros((t_imu.size, 3)),
        t_cam,
        *_led_pair(center, np.zeros_like(t_cam)),
        np.ones(t_cam.size, dtype=bool),
    )

    assert not np.asarray(result.camera_rejected).any()


def test_rat_already_running_at_the_start_is_not_lost_in_3d() -> None:
    """The 3D filter never accepts the camera again once it has lost the animal."""
    t_cam = np.arange(30) / 30.0
    t_imu = np.arange(200) / 200.0
    imu = np.zeros((t_imu.size, 6))
    imu[:, 5] = 9.81
    offsets = np.array([[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]])
    center = np.column_stack([RUNNING_SPEED * t_cam, np.zeros((t_cam.size, 2))])
    result = extended_kalman_filter_3d(
        EKFConfig(state_mode="3d_cam_6dof_imu", use_mahalanobis_gating=True),
        t_imu,
        imu,
        t_cam,
        center[:, None, :] + offsets,
        offsets,
    )

    error = np.asarray(result.filtered_means)[:, :3] - center
    assert np.abs(error).max() < 0.05


@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, 180.0, -120.0])
@pytest.mark.parametrize("n_leds", [2, 3])
@pytest.mark.parametrize("single_led_frames", [0, 1])
def test_3d_filter_starts_from_the_observed_orientation(
    yaw_deg: float, n_leds: int, single_led_frames: int
) -> None:
    """An animal that faces away from +x must not start half a turn off."""
    offsets = np.array([[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.02]])
    offsets = offsets[:n_leds]
    truth = Rotation.from_euler("z", yaw_deg, degrees=True)
    rng = np.random.default_rng(1)
    t_cam = np.arange(60) / 30.0
    t_imu = np.arange(400) / 200.0
    leds = truth.apply(offsets) + np.array([0.5, 0.4, 0.1])
    leds = leds[None] + rng.normal(scale=0.002, size=(t_cam.size, n_leds, 3))
    leds[:single_led_frames, 1:] = np.nan
    U_imu = np.zeros((t_imu.size, 6))
    U_imu[:, 5] = 9.80665

    result = extended_kalman_filter_3d(
        EKFConfig(state_mode="3d_cam_6dof_imu"), t_imu, U_imu, t_cam, leds, offsets
    )

    quat_idx = list(get_layout("3d_cam_6dof_imu").heading_idx)
    quats = np.asarray(result.filtered_means)[:, quat_idx]
    error = Rotation.from_quat(quats, scalar_first=True) * truth.inv()
    assert np.rad2deg(np.max(error.magnitude())) < 15.0


@pytest.mark.parametrize("prior_heading", [np.pi - 0.1, -np.pi + 0.1])
def test_iterated_update_crosses_plus_minus_pi(prior_heading: float) -> None:
    """Where the angle wraps must not change the iterated update."""
    layout = get_layout("2d_full")
    config = EKFConfig(
        state_mode="2d_full",
        led_distance=LED_DISTANCE,
        measurement_noise_pos=1e-6,
        num_iter=3,
    )
    cov = np.eye(layout.n) * 1e-4
    cov[layout.heading_idx, layout.heading_idx] = 0.04

    def corrected_heading(start: float, turn: float) -> float:
        leds = _led_pair(np.zeros((1, 2)), np.array([start + turn]))
        mean = np.zeros(layout.n)
        mean[layout.heading_idx] = start
        camera = CameraPositionModel(
            led_distance=LED_DISTANCE,
            measurement_noise_base=config.measurement_noise_pos,
            layout=layout,
            z_led1_all=jnp.asarray(leds[0]),
            z_led2_all=jnp.asarray(leds[1]),
        )
        state, *_ = update_step(
            EKFState(jnp.asarray(mean), jnp.asarray(cov)),
            camera,
            0,
            True,
            config,
            layout=layout,
        )
        change = float(state.mean[layout.heading_idx]) - start
        return float(np.angle(np.exp(1j * change)))

    turn = 0.2 * np.sign(prior_heading)
    assert corrected_heading(prior_heading, turn) == pytest.approx(
        corrected_heading(0.0, turn), abs=1e-3
    )


@pytest.mark.parametrize("hidden_s", [0.5, 2.0])
@pytest.mark.parametrize(
    ("run_filter", "config"),
    [(extended_kalman_filter, EKFConfig), (unscented_kalman_filter, UKFConfig)],
)
def test_start_is_unknown_while_the_leds_are_hidden(
    run_filter, config, hidden_s: float
) -> None:
    """The first visible pose says little about where the animal was before."""
    t_cam = np.arange(0.0, hidden_s + 1.0, 1.0 / 30.0)
    t_imu = np.arange(0.0, hidden_s + 1.0, 1.0 / 200.0)
    speed = 0.5
    truth = np.column_stack([speed * t_cam, np.zeros_like(t_cam)])
    leds = _led_pair(truth, np.zeros(t_cam.size))
    U_imu = np.tile([0.0, 0.0, 0.0, 9.81], (t_imu.size, 1))
    visible = t_cam >= hidden_s

    result = run_filter(
        config(state_mode="2d_cam_3d_imu", led_distance=LED_DISTANCE),
        t_imu,
        U_imu,
        t_cam,
        *leds,
        visible,
    )

    error = np.linalg.norm(np.asarray(result.filtered_means)[:, :2] - truth, axis=1)
    claimed_sd = np.sqrt(np.asarray(result.filtered_covariances)[:, 0, 0])
    assert np.all(error[~visible] < 3.0 * claimed_sd[~visible])
    assert np.max(error[visible]) < 0.02


@pytest.mark.parametrize("n_leds_before", [0, 1])
@pytest.mark.parametrize("pair_from_s", [0.5, 5.0])
def test_3d_start_does_not_borrow_a_later_position(
    n_leds_before: int, pair_from_s: float
) -> None:
    """The first complete LED pair shows where the animal is then, not at the start."""
    offsets = np.array([[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]])
    t_cam = np.arange(0.0, pair_from_s + 1.0, 1.0 / 30.0)
    t_imu = np.arange(0.0, pair_from_s + 1.0, 1.0 / 200.0)
    truth = np.column_stack([0.3 * t_cam, np.zeros((t_cam.size, 2))])
    rng = np.random.default_rng(0)
    leds = truth[:, None] + offsets + rng.normal(scale=0.001, size=(t_cam.size, 2, 3))
    before = t_cam < pair_from_s
    leds[before, n_leds_before:] = np.nan
    U_imu = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], (t_imu.size, 1))

    result = extended_kalman_filter_3d(
        EKFConfig(state_mode="3d_cam_6dof_imu"), t_imu, U_imu, t_cam, leds, offsets
    )

    error = np.linalg.norm(np.asarray(result.filtered_means)[:, :3] - truth, axis=1)
    claimed_sd = np.sqrt(np.asarray(result.filtered_covariances)[:, 0, 0])
    assert np.all(error[before] < 3.0 * claimed_sd[before])
    # One LED of unknown side leaves the center uncertain by the LED's offset
    seen = np.ones(t_cam.size, dtype=bool) if n_leds_before else ~before
    assert np.max(error[seen]) < 0.05
