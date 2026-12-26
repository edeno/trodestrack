"""The outlier gate must not lock the camera out for good.

A gate that rejects a frame has two explanations: the camera is wrong, or the
estimate is. Both filters have to handle either.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import state_yaw
from trodestrack.models.state_layout import get_layout
from trodestrack.models.ukf import UKFConfig, unscented_kalman_filter
from trodestrack.runtime.offline import rts_smoother, sigma_point_smoother

ORIENTATION = "2d_cam_6dof_imu_orientation"
SPACING = 0.04
DASH_START_S, DASH_END_S = 5.0, 7.0

FILTERS = [
    pytest.param(extended_kalman_filter, rts_smoother, EKFConfig, "2d_full", id="ekf"),
    pytest.param(
        extended_kalman_filter,
        rts_smoother,
        EKFConfig,
        ORIENTATION,
        id="ekf-orientation",
    ),
    pytest.param(
        unscented_kalman_filter, sigma_point_smoother, UKFConfig, "2d_full", id="ukf"
    ),
]


class Recording(NamedTuple):
    t_imu: np.ndarray
    t_cam: np.ndarray
    center: np.ndarray
    heading: np.ndarray


def _recording(duration_s: float, *, dash_speed: float = 0.0) -> Recording:
    """A rat facing +x that rests, may dash along x for 2 s, and rests again."""

    t_cam = np.arange(0.0, duration_s, 1.0 / 30.0)
    dash_time = np.clip(t_cam, DASH_START_S, DASH_END_S) - DASH_START_S
    return Recording(
        t_imu=np.arange(0.0, duration_s, 0.01),
        t_cam=t_cam,
        center=np.column_stack([dash_speed * dash_time, np.zeros(t_cam.size)]),
        heading=np.zeros(t_cam.size),
    )


class Tracked(NamedTuple):
    filtered: Any
    position: np.ndarray
    yaw: np.ndarray
    smoothed_position: np.ndarray
    smoothed_covariances: np.ndarray


def _track(
    run_filter: Callable[..., Any],
    run_smoother: Callable[..., Any],
    config: Any,
    recording: Recording,
    seen_center: np.ndarray,
    seen_heading: np.ndarray,
) -> Tracked:
    """Filter and smooth LEDs drawn at the seen center and heading.

    The IMU always reports rest, so it cannot help the filter find the rat.
    """
    rng = np.random.default_rng(0)
    direction = np.column_stack([np.cos(seen_heading), np.sin(seen_heading)])
    half = 0.5 * SPACING * direction
    led1 = seen_center - half + rng.normal(0.0, 0.001, half.shape)
    led2 = seen_center + half + rng.normal(0.0, 0.001, half.shape)
    n_imu = recording.t_imu.size
    if config.state_mode == ORIENTATION:
        imu = rng.normal(0.0, 0.002, (n_imu, 6))
        imu[:, 5] += 9.81
    else:
        imu = rng.normal(0.0, 0.002, (n_imu, 3))
    mask = np.ones(recording.t_cam.size, dtype=bool)
    inputs = (config, recording.t_imu, imu, recording.t_cam)
    filtered = run_filter(*inputs, led1, led2, mask)
    smoothed = run_smoother(filtered, *inputs, mask_cam=mask)
    layout = get_layout(config.state_mode)
    return Tracked(
        filtered=filtered,
        position=np.asarray(filtered.filtered_means[:, :2]),
        yaw=np.asarray(
            jax.vmap(lambda state: state_yaw(state, layout))(filtered.filtered_means)
        ),
        smoothed_position=np.asarray(smoothed.smoothed_means[:, :2]),
        smoothed_covariances=np.asarray(smoothed.smoothed_covariances),
    )


def _config(config_class: Any, state_mode: str) -> Any:
    return config_class(
        state_mode=state_mode, led_distance=SPACING, use_mahalanobis_gating=True
    )


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_rat_is_found_again_after_an_unpredicted_dash(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    """Resting afterwards must not pin the estimate where the rat was lost."""

    recording = _recording(20.0, dash_speed=0.8)

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        recording.center,
        recording.heading,
    )

    rejected = np.asarray(tracked.filtered.camera_rejected)
    assert rejected.any(), "the dash must be surprising enough to test recovery"
    error = np.linalg.norm(tracked.position - recording.center, axis=1)
    assert error.max() < 0.25
    assert error[recording.t_cam > DASH_END_S + 1.5].max() < 0.01


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_brief_reflection_is_ignored(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    recording = _recording(12.0)
    reflected = (recording.t_cam > 8.0) & (recording.t_cam < 8.3)
    center = recording.center + np.where(reflected[:, None], [0.6, 0.0], 0.0)
    heading = np.where(reflected, 2.0, recording.heading)

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        center,
        heading,
    )

    np.testing.assert_array_equal(tracked.filtered.camera_rejected, reflected)
    after_start = recording.t_cam > 1.0
    assert np.abs(tracked.position[after_start]).max() < 0.01
    assert np.abs(tracked.smoothed_position[after_start]).max() < 0.01
    assert np.rad2deg(np.abs(tracked.yaw[after_start])).max() < 3.0


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_estimate_never_runs_beyond_what_the_camera_saw(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    """Accepting a long reflection must not leave the estimate flying off."""

    recording = _recording(16.0)
    reflected = (recording.t_cam > 6.0) & (recording.t_cam < 9.0)
    center = recording.center + np.where(reflected[:, None], [1.0, 0.0], 0.0)

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        center,
        recording.heading,
    )

    assert tracked.position[:, 0].min() > -0.1
    assert tracked.position[:, 0].max() < 1.1
    assert np.abs(tracked.position[recording.t_cam > 11.0]).max() < 0.02
    assert tracked.smoothed_position[:, 0].min() > -0.1
    assert tracked.smoothed_position[:, 0].max() < 1.1


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_lasting_heading_change_is_followed(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    """A heading the gyro missed must not keep position updates out either."""

    recording = _recording(14.0)
    turned = recording.t_cam > 6.0
    heading = np.where(turned, np.pi - 0.2, 0.0)

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        recording.center,
        heading,
    )

    settled = recording.t_cam > 9.0
    error = np.angle(np.exp(1j * (tracked.yaw - heading)))
    assert np.rad2deg(np.abs(error[settled])).max() < 5.0
    assert not np.asarray(tracked.filtered.camera_rejected)[settled].any()


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_smoother_bridges_the_rejected_frames(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    """Later frames show where the rat went while the camera was not believed."""

    recording = _recording(20.0, dash_speed=0.8)

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        recording.center,
        recording.heading,
    )

    error = np.linalg.norm(tracked.position - recording.center, axis=1)
    smoothed_error = np.linalg.norm(
        tracked.smoothed_position - recording.center, axis=1
    )
    rejected = np.asarray(tracked.filtered.camera_rejected)
    assert smoothed_error[rejected].max() < 0.5 * error[rejected].max()
    before = (recording.t_cam > 1.0) & (recording.t_cam < DASH_START_S - 0.5)
    assert smoothed_error[before].max() < 0.005
    smallest = np.linalg.eigvalsh(tracked.smoothed_covariances)[:, 0]
    assert smallest.min() > 0.0


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_single_rejected_heading_costs_no_more_than_a_missing_frame(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    """The gate rejects a few good headings by design; that is no reason to doubt."""

    recording = _recording(8.0)
    outlier = np.arange(recording.t_cam.size) == 180
    missing = np.where(outlier[:, None], np.nan, recording.center)
    config = _config(config_class, state_mode)

    with_outlier, with_gap = (
        _track(run_filter, run_smoother, config, recording, seen, heading)
        for seen, heading in (
            (recording.center, np.where(outlier, 3.0, 0.0)),
            (missing, recording.heading),
        )
    )

    rejection = with_outlier.filtered
    np.testing.assert_array_equal(np.asarray(rejection.heading_rejected), outlier)
    assert not np.asarray(rejection.camera_rejected).any()
    variance, expected = (
        np.diagonal(tracked.filtered.predicted_covariances[181])
        for tracked in (with_outlier, with_gap)
    )
    assert np.all(variance < 1.1 * expected)
