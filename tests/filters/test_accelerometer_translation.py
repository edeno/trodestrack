"""The 2D modes move the animal by the accelerometer only on request."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.state_layout import get_layout
from trodestrack.models.ukf import UKFConfig, unscented_kalman_filter
from trodestrack.runtime.offline import rts_smoother, sigma_point_smoother

LED_DISTANCE = 0.04
GRAVITY = 9.80665

every_2d_filter = pytest.mark.parametrize(
    ("config_class", "run_filter", "run_smoother"),
    [
        (EKFConfig, extended_kalman_filter, rts_smoother),
        (UKFConfig, unscented_kalman_filter, sigma_point_smoother),
    ],
    ids=["ekf", "ukf"],
)
every_2d_mode = pytest.mark.parametrize("state_mode", ["2d_full", "2d_cam_3d_imu"])


class Walk(NamedTuple):
    t_imu: np.ndarray
    turn_rate: np.ndarray
    accel_body: np.ndarray  # Without gravity (m/s^2)
    t_cam: np.ndarray
    leds: tuple[np.ndarray, np.ndarray]
    visible: np.ndarray
    position: np.ndarray


@pytest.fixture(scope="module")
def walk() -> Walk:
    """Eight seconds of walking in curves, with the LEDs hidden from 5 to 7 s."""
    t_imu, t_cam = np.arange(0.0, 8.0, 0.01), np.arange(0.0, 8.0, 1.0 / 30.0)

    def position(t: np.ndarray) -> np.ndarray:
        return 0.4 * np.column_stack([np.sin(0.9 * t), np.sin(0.7 * t + 1.0)])

    def heading(t: np.ndarray) -> np.ndarray:
        return 1.2 * np.sin(0.8 * t)

    accel = -0.4 * np.column_stack(
        [0.81 * np.sin(0.9 * t_imu), 0.49 * np.sin(0.7 * t_imu + 1.0)]
    )
    c, s = np.cos(heading(t_imu)), np.sin(heading(t_imu))
    half = 0.5 * LED_DISTANCE
    offset = half * np.column_stack([np.cos(heading(t_cam)), np.sin(heading(t_cam))])
    noise = np.random.default_rng(0).normal(scale=0.0005, size=(2, *offset.shape))
    return Walk(
        t_imu=t_imu,
        turn_rate=0.96 * np.cos(0.8 * t_imu),
        accel_body=np.column_stack(
            [
                c * accel[:, 0] + s * accel[:, 1],
                -s * accel[:, 0] + c * accel[:, 1],
                np.zeros(t_imu.size),
            ]
        ),
        t_cam=t_cam,
        leds=(position(t_cam) - offset + noise[0], position(t_cam) + offset + noise[1]),
        visible=(t_cam < 5.0) | (t_cam > 7.0),
        position=position(t_cam),
    )


def _imu(walk: Walk, state_mode: str, pitch: np.ndarray | float) -> np.ndarray:
    """What the sensor reads if the head pitches by this angle (rad)."""
    gravity = np.zeros((walk.t_imu.size, 3))
    gravity[:, 0], gravity[:, 2] = -np.sin(pitch), np.cos(pitch)
    force = walk.accel_body + GRAVITY * gravity
    n_axes = 2 if state_mode == "2d_full" else 3
    return np.column_stack([walk.turn_rate, force[:, :n_axes]])


def _nodding(walk: Walk) -> np.ndarray:
    """Pitch (rad) of a head that slowly nods by 20 degrees."""
    return np.deg2rad(20.0) * np.sin(0.6 * walk.t_imu)


@every_2d_mode
@every_2d_filter
def test_head_tilt_does_not_move_the_animal(
    walk: Walk, config_class, run_filter, run_smoother, state_mode: str
) -> None:
    """Gravity on a nodding head looks like an acceleration."""
    # Zero-velocity detection reads the accelerometer too, so it is left out here
    config = config_class(
        state_mode=state_mode, led_distance=LED_DISTANCE, enable_zupt=False
    )
    layout = get_layout(state_mode)
    pose = [*layout.pos_idx, *layout.vel_idx, layout.heading_idx]

    results = []
    for pitch in (0.0, _nodding(walk)):
        U_imu = _imu(walk, state_mode, pitch)
        args = (walk.t_imu, U_imu, walk.t_cam)
        filtered = run_filter(config, *args, *walk.leds, walk.visible)
        smoothed = run_smoother(filtered, config, *args, mask_cam=walk.visible)
        results.append(
            [
                np.asarray(filtered.filtered_means)[:, pose],
                np.asarray(filtered.filtered_covariances)[:, pose][:, :, pose],
                np.asarray(smoothed.smoothed_means)[:, pose],
                np.asarray(smoothed.smoothed_covariances)[:, pose][:, :, pose],
            ]
        )

    for level, tilted in zip(*results, strict=True):
        np.testing.assert_allclose(tilted, level, atol=1e-6)


@every_2d_mode
@every_2d_filter
def test_a_gap_is_bridged_better_without_the_accelerometer_of_a_nodding_head(
    walk: Walk, config_class, run_filter, run_smoother, state_mode: str
) -> None:
    U_imu = _imu(walk, state_mode, _nodding(walk))

    def worst_errors(use_accel: bool) -> np.ndarray:
        """Largest filtered and smoothed position error in the gap (m)."""
        config = config_class(
            state_mode=state_mode,
            led_distance=LED_DISTANCE,
            enable_experimental_accel_translation=use_accel,
        )
        args = (walk.t_imu, U_imu, walk.t_cam)
        filtered = run_filter(config, *args, *walk.leds, walk.visible)
        smoothed = run_smoother(filtered, config, *args, mask_cam=walk.visible)
        tracks = np.stack([filtered.filtered_means, smoothed.smoothed_means])
        errors = np.linalg.norm(tracks[:, :, :2] - walk.position, axis=2)
        return errors[:, ~walk.visible].max(axis=1)

    assert np.all(worst_errors(False) < 0.5 * worst_errors(True))


@every_2d_mode
@every_2d_filter
def test_a_level_accelerometer_can_bridge_a_gap_on_request(
    walk: Walk, config_class, run_filter, run_smoother, state_mode: str
) -> None:
    U_imu = _imu(walk, state_mode, 0.0)
    last_hidden = np.flatnonzero(~walk.visible)[-1]

    def error(use_accel: bool) -> tuple[float, float]:
        config = config_class(
            state_mode=state_mode,
            led_distance=LED_DISTANCE,
            damping_coeff=0.0,
            imu_gravity_body=(0.0, 0.0, GRAVITY),
            enable_experimental_accel_translation=use_accel,
        )
        args = (walk.t_imu, U_imu, walk.t_cam)
        filtered = run_filter(config, *args, *walk.leds, walk.visible)
        smoothed = run_smoother(filtered, config, *args, mask_cam=walk.visible)
        middle = last_hidden - 30
        return (
            np.linalg.norm(
                np.asarray(filtered.filtered_means)[last_hidden, :2]
                - walk.position[last_hidden]
            ),
            np.linalg.norm(
                np.asarray(smoothed.smoothed_means)[middle, :2] - walk.position[middle]
            ),
        )

    without, with_accel = error(False), error(True)

    assert with_accel[0] < 0.5 * without[0]
    assert with_accel[1] < 0.5 * without[1]
