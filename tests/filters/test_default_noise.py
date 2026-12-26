"""The default noise settings must follow an animal that moves like a rat."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.state_layout import get_layout
from trodestrack.qa.metrics import compute_velocity_rmse
from trodestrack.runtime.offline import rts_smoother

IMU_RATE_HZ = 100
STEPS_PER_FRAME = 4
LED_DISTANCE = 0.04
LED_NOISE = 0.0015


class Foraging(NamedTuple):
    t_imu: np.ndarray
    turn_rate: np.ndarray
    accel_body: np.ndarray
    t_cam: np.ndarray
    leds: tuple[np.ndarray, np.ndarray]
    truth: np.ndarray  # x, y, vx, vy, heading at the camera frames


def _smooth_noise(
    rng: np.random.Generator, n: int, n_dims: int, sd: float, tau_s: float
) -> np.ndarray:
    decay = np.exp(-1.0 / (IMU_RATE_HZ * tau_s))
    values = np.zeros((n, n_dims))
    steps = rng.normal(scale=sd * np.sqrt(1.0 - decay**2), size=(n, n_dims))
    for i in range(1, n):
        values[i] = decay * values[i - 1] + steps[i]
    return values


@pytest.fixture(scope="module", params=[0, 1, 2])
def foraging(request) -> Foraging:
    """Thirty seconds at about 0.4 m/s, with 1 m/s^2 of acceleration and fast turns."""
    rng = np.random.default_rng(request.param)
    n, dt = 30 * IMU_RATE_HZ, 1.0 / IMU_RATE_HZ
    velocity = _smooth_noise(rng, n, 2, sd=0.35, tau_s=1.0)
    velocity = np.apply_along_axis(
        lambda v: np.convolve(np.pad(v, 10, mode="edge"), np.full(21, 1 / 21), "valid"),
        0,
        velocity,
    )
    turn_rate = _smooth_noise(rng, n, 1, sd=2.0, tau_s=0.2)[:, 0]

    accel = np.diff(velocity, axis=0, prepend=velocity[:1]) / dt
    position = np.cumsum(velocity * dt, axis=0)
    heading = np.cumsum(turn_rate * dt)
    cos, sin = np.cos(heading), np.sin(heading)
    accel_body = np.column_stack(
        [
            cos * accel[:, 0] + sin * accel[:, 1],
            -sin * accel[:, 0] + cos * accel[:, 1],
            np.full(n, 9.81),
        ]
    )

    frames = slice(None, None, STEPS_PER_FRAME)
    half = 0.5 * LED_DISTANCE * np.column_stack([cos, sin])[frames]
    noise = rng.normal(scale=LED_NOISE, size=(2, *half.shape))
    t_imu = np.arange(n) * dt
    return Foraging(
        t_imu=t_imu,
        turn_rate=turn_rate,
        accel_body=accel_body,
        t_cam=t_imu[frames],
        leds=(position[frames] - half + noise[0], position[frames] + half + noise[1]),
        truth=np.column_stack([position, velocity, heading])[frames],
    )


def _run(
    state_mode: str, session: Foraging, visible: np.ndarray, **settings
) -> tuple[np.ndarray, np.ndarray]:
    """Filtered means and covariances with default noise."""
    turn = session.turn_rate[:, None]
    U_imu = {
        "vision_only": np.zeros((turn.size, 3)),
        "2d_cam_3d_imu": np.hstack([turn, session.accel_body]),
        "2d_cam_6dof_imu_orientation": np.hstack(
            [np.zeros((turn.size, 2)), turn, session.accel_body]
        ),
    }[state_mode]
    result = extended_kalman_filter(
        EKFConfig(state_mode=state_mode, led_distance=LED_DISTANCE, **settings),
        session.t_imu,
        U_imu,
        session.t_cam,
        *session.leds,
        visible,
    )
    return np.asarray(result.filtered_means), np.asarray(result.filtered_covariances)


@pytest.mark.parametrize(
    ("state_mode", "settings"),
    [
        ("vision_only", {"enable_zupt": False}),
        ("2d_cam_3d_imu", {}),
        ("2d_cam_6dof_imu_orientation", {}),
    ],
)
def test_defaults_keep_up_with_the_animal(
    state_mode: str, settings: dict, foraging: Foraging
) -> None:
    """Outlier rejection stays on: a lagging track would start rejecting frames."""
    visible = np.ones(foraging.t_cam.size, dtype=bool)
    means, covs = _run(state_mode, foraging, visible, **settings)
    vel_idx = list(get_layout(state_mode).vel_idx[:2])
    settled = foraging.t_cam > 1.0

    position_error = (means[:, :2] - foraging.truth[:, :2])[settled]
    velocity_error = (means[:, vel_idx] - foraging.truth[:, 2:4])[settled]
    velocity_var = np.diagonal(covs, axis1=1, axis2=2)[settled][:, vel_idx]

    assert np.max(np.linalg.norm(position_error, axis=1)) < 0.03
    assert np.mean(velocity_error**2 / velocity_var) < 2.0
    assert (
        compute_velocity_rmse(foraging.truth[settled, 2:4], means[settled][:, vel_idx])
        < 0.12
    )


def test_velocity_is_better_without_the_accelerometer_of_a_nodding_head(
    foraging: Foraging,
) -> None:
    pitch = np.deg2rad(20.0) * np.sin(2.0 * np.pi * 0.3 * foraging.t_imu)
    accel = foraging.accel_body.copy()
    accel[:, 0] -= 9.81 * np.sin(pitch)
    accel[:, 2] = 9.81 * np.cos(pitch)
    U_imu = np.column_stack([foraging.turn_rate, accel])
    visible = np.ones(foraging.t_cam.size, dtype=bool)
    vel_idx = list(get_layout("2d_cam_3d_imu").vel_idx[:2])

    def errors(**settings: bool) -> tuple[float, float]:
        """RMSE (m/s) of the filtered and smoothed velocity."""
        config = EKFConfig(
            state_mode="2d_cam_3d_imu", led_distance=LED_DISTANCE, **settings
        )
        args = (foraging.t_imu, U_imu, foraging.t_cam)
        filtered = extended_kalman_filter(config, *args, *foraging.leds, visible)
        smoothed = rts_smoother(filtered, config, *args, mask_cam=visible)
        settled = foraging.t_cam > 1.0
        truth = foraging.truth[settled, 2:4]
        return (
            compute_velocity_rmse(
                truth, np.asarray(filtered.filtered_means)[settled][:, vel_idx]
            ),
            compute_velocity_rmse(
                truth, np.asarray(smoothed.smoothed_means)[settled][:, vel_idx]
            ),
        )

    default = errors()
    with_accel = errors(enable_experimental_accel_translation=True)

    assert default[0] < 0.12
    assert default[1] < 0.05
    assert default[0] < 0.7 * with_accel[0]


def test_vision_only_heading_is_honest_without_leds(foraging: Foraging) -> None:
    """Turns while the LEDs are hidden must be covered by the claimed uncertainty."""
    visible = foraging.t_cam % 1.0 < 0.7
    means, covs = _run("vision_only", foraging, visible, enable_zupt=False)

    error = np.angle(np.exp(1j * (means[:, 4] - foraging.truth[:, 4])))
    last_hidden = np.flatnonzero(~visible[:-1] & visible[1:])
    assert np.mean(error[last_hidden] ** 2 / covs[last_hidden, 4, 4]) < 5.0


def test_heading_noise_follows_the_mode() -> None:
    """Switching modes must not carry the default of the previous mode along."""
    fused = EKFConfig()
    camera_only = replace(fused, state_mode="vision_only", enable_zupt=False)

    assert camera_only.heading_noise > 10 * fused.heading_noise
    assert replace(camera_only, process_noise_heading=0.02).heading_noise == 0.02


def test_only_the_heading_noise_may_be_left_unset() -> None:
    assert EKFConfig(process_noise_heading=None).heading_noise > 0
    with pytest.raises(ValueError, match="process_noise_vel must be a finite"):
        EKFConfig(process_noise_vel=None)


def test_biases_are_learned_and_smoothed_errors_are_honest(foraging: Foraging) -> None:
    """Compared with the truth, which a consistently wrong sign cannot satisfy."""
    gyro_bias, accel_bias = 0.05, np.array([0.3, -0.2])
    U_imu = np.column_stack([foraging.turn_rate, foraging.accel_body])
    U_imu[:, :3] += np.r_[gyro_bias, accel_bias]
    visible = foraging.t_cam % 2.0 < 1.5
    config = EKFConfig(
        state_mode="2d_cam_3d_imu",
        enable_experimental_accel_translation=True,
        led_distance=LED_DISTANCE,
        measurement_noise_pos=LED_NOISE**2,
        measurement_noise_heading=2.0 * LED_NOISE**2 / LED_DISTANCE**2,
    )

    filtered = extended_kalman_filter(
        config, foraging.t_imu, U_imu, foraging.t_cam, *foraging.leds, visible
    )
    smoothed = rts_smoother(
        filtered, config, foraging.t_imu, U_imu, foraging.t_cam, mask_cam=visible
    )

    layout = get_layout("2d_cam_3d_imu")
    last = np.asarray(filtered.filtered_means)[-1]
    assert last[layout.bias_gyro_idx[0]] == pytest.approx(gyro_bias, abs=0.03)
    accel_estimate = last[np.array(layout.bias_accel_idx[:2])]
    np.testing.assert_allclose(accel_estimate, accel_bias, atol=0.15)

    error = np.asarray(smoothed.smoothed_means)[:, :2] - foraging.truth[:, :2]
    variance = np.diagonal(np.asarray(smoothed.smoothed_covariances), axis1=1, axis2=2)
    normalized = np.mean(error**2 / variance[:, :2], where=visible[:, None])
    assert 0.3 < normalized < 1.5
