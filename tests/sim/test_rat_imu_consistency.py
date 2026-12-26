"""The simulated IMU must describe the same motion as the simulated truth."""

from __future__ import annotations

import numpy as np
import pytest

from trodestrack.sim.rat_imu import RatIMUSimConfig, simulate_rat_imu


def _noiseless_config(**overrides) -> RatIMUSimConfig:
    settings = {
        "duration_s": 30.0,
        "gyro_noise_density": 0.0,
        "accel_noise_density": 0.0,
        "gyro_bias_rw_density": 0.0,
        "accel_bias_rw_density": 0.0,
        "imu_tilt_roll_deg": 0.0,
        "imu_tilt_pitch_deg": 0.0,
    }
    return RatIMUSimConfig(**(settings | overrides))


@pytest.mark.parametrize("fs_imu", [104.0, 500.0])
def test_accelerometer_integrates_to_true_velocity(fs_imu: float) -> None:
    """Speed limits and wall bounces are forces, so the accelerometer feels them."""
    # A fast animal in a small box reaches both the speed limit and the walls.
    config = _noiseless_config(
        fs_imu=fs_imu, arena_w=1.0, arena_h=1.0, sigma_a_fwd=4.0, speed_clip=0.8
    )
    sim = simulate_rat_imu(config, seed=0)
    velocity = sim["X_truth"][:, 2:4]
    speed = np.linalg.norm(velocity, axis=1)
    bounced = np.any(np.diff(np.sign(velocity), axis=0) != 0, axis=1)
    assert np.any(speed > 0.99 * config.speed_clip)
    assert np.any(bounced)

    # Each sample covers the step that ends at it, seen from the heading at the
    # start of that step. No step ends at the first sample.
    theta = sim["X_truth"][:-1, 4]
    c, s = np.cos(theta), np.sin(theta)
    force = sim["U_imu"][1:, 1:3]
    accel_world = np.column_stack(
        [c * force[:, 0] - s * force[:, 1], s * force[:, 0] + c * force[:, 1]]
    )
    integrated = velocity[0] + np.cumsum(accel_world, axis=0) / fs_imu

    np.testing.assert_allclose(integrated, velocity[1:], atol=1e-9)
    np.testing.assert_allclose(sim["accel_world_truth"][1:], accel_world, atol=1e-9)


def test_first_sample_is_the_starting_state() -> None:
    """No time has passed at the first sample, so nothing has moved or drifted."""
    start = np.array([0.6, 0.7, 0.3, -0.2, 0.5])
    sim = simulate_rat_imu(
        _noiseless_config(
            m0=start,
            P0=np.zeros((5, 5)),
            gyro_bias_rw_density=0.01,
            accel_bias_rw_density=0.01,
        )
    )

    assert sim["t_imu"][0] == 0.0
    np.testing.assert_allclose(sim["X_truth"][0], start, atol=1e-12)
    np.testing.assert_array_equal(sim["U_imu"][0], 0.0)
    assert sim["bias_gyro"][0] == 0.0
    assert not np.allclose(sim["X_truth"][1], start)


def test_gyro_integrates_to_true_heading() -> None:
    sim = simulate_rat_imu(_noiseless_config())
    heading = np.unwrap(sim["X_truth"][:, 4])
    turned = np.cumsum(sim["U_imu"][1:, 0]) * np.diff(sim["t_imu"])[0]

    np.testing.assert_allclose(heading[0] + turned, heading[1:], atol=1e-9)


def test_speed_does_not_depend_on_imu_rate() -> None:
    """The speed limit must not act as drag that grows with the sample rate."""
    median_speed = [
        np.median(
            np.concatenate(
                [
                    np.linalg.norm(
                        simulate_rat_imu(
                            _noiseless_config(duration_s=60.0, fs_imu=fs_imu),
                            seed=seed,
                        )["X_truth"][:, 2:4],
                        axis=1,
                    )
                    for seed in range(8)
                ]
            )
        )
        for fs_imu in (100.0, 800.0)
    ]

    assert median_speed[1] == pytest.approx(median_speed[0], rel=0.15)


def test_tilt_gravity_is_fixed_in_the_sensor() -> None:
    """A misaligned sensor on a turning animal reads a constant gravity offset."""
    roll_deg, pitch_deg = 3.0, 2.0
    sim = simulate_rat_imu(
        _noiseless_config(imu_tilt_roll_deg=roll_deg, imu_tilt_pitch_deg=pitch_deg),
        seed=0,
    )
    assert np.ptp(np.unwrap(sim["X_truth"][:, 4])) > np.pi

    offset = sim["U_imu"][:, 1:3] - sim["accel_body_truth"]
    roll, pitch = np.deg2rad([roll_deg, pitch_deg])
    expected = 9.80665 * np.array([-np.sin(pitch), np.sin(roll) * np.cos(pitch)])
    np.testing.assert_allclose(offset, np.broadcast_to(expected, offset.shape))
