"""The outlier gate must not lock the camera out for good.

A gate that rejects a frame has two explanations: the camera is wrong, or the
estimate is. Both filters have to handle either.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import (
    FilterState,
    FrameRejection,
    RejectionRuns,
    state_yaw,
)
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
    has_led2: np.ndarray | None = None,
) -> Tracked:
    """Filter and smooth LEDs drawn at the seen center and heading.

    The IMU always reports rest, so it cannot help the filter find the rat.
    """
    rng = np.random.default_rng(0)
    direction = np.column_stack([np.cos(seen_heading), np.sin(seen_heading)])
    half = 0.5 * SPACING * direction
    led1 = seen_center - half + rng.normal(0.0, 0.001, half.shape)
    led2 = seen_center + half + rng.normal(0.0, 0.001, half.shape)
    if has_led2 is not None:
        led2[~has_led2] = np.nan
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


def _seen(recording: Recording, center: np.ndarray) -> Recording:
    """The same recording with the rat at another ``center`` ``(n_cam, 2)``."""

    return recording._replace(center=center)


def _position_error(tracked: Tracked, recording: Recording) -> np.ndarray:
    return np.linalg.norm(tracked.position - recording.center, axis=1)


@pytest.mark.parametrize("process_noise_vel", [0.005, 0.1])
@pytest.mark.parametrize("n_bad", [1, 6])
@pytest.mark.parametrize("speed", [0.8, 1.5, 3.0])
@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_reflection_does_not_lose_a_moving_rat(
    run_filter,
    run_smoother,
    config_class,
    state_mode,
    speed: float,
    n_bad: int,
    process_noise_vel: float,
) -> None:
    """The rat keeps moving while the filter waits for a frame it believes."""

    recording = _recording(14.0)
    recording = _seen(recording, np.outer(recording.t_cam, [speed, 0.0]))
    frame = np.arange(recording.t_cam.size)
    reflected = (frame >= 240) & (frame < 240 + n_bad)
    seen = recording.center + np.where(reflected[:, None], [0.0, 0.8], 0.0)
    config = dataclasses.replace(
        _config(config_class, state_mode), process_noise_vel=process_noise_vel
    )

    tracked = _track(
        run_filter, run_smoother, config, recording, seen, recording.heading
    )

    assert np.asarray(tracked.filtered.camera_rejected)[reflected].all()
    error = _position_error(tracked, recording)
    missed = speed * (n_bad + 1) / 30.0
    assert error[60:].max() < missed + 0.02
    assert error[240 + n_bad + 3 :].max() < 0.02


@pytest.mark.parametrize(("speed", "found_within_s"), [(1.5, 2.0), (3.0, 4.5)])
@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_faster_dash_than_expected_is_caught_up_with(
    run_filter,
    run_smoother,
    config_class,
    state_mode,
    speed: float,
    found_within_s: float,
) -> None:
    """No speed may outrun the doubt about the estimate."""

    recording = _recording(12.0)
    dash_time = np.clip(recording.t_cam - DASH_START_S, 0.0, None)
    recording = _seen(recording, np.outer(dash_time, [speed, 0.0]))

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        recording.center,
        recording.heading,
    )

    assert np.asarray(tracked.filtered.camera_rejected).any()
    error = _position_error(tracked, recording)
    assert error[recording.t_cam > DASH_START_S + found_within_s].max() < 0.02


@pytest.mark.parametrize(
    ("run_filter", "config_class"),
    [
        pytest.param(extended_kalman_filter, EKFConfig, id="ekf"),
        pytest.param(unscented_kalman_filter, UKFConfig, id="ukf"),
    ],
)
def test_wrong_accelerometer_bias_does_not_carry_the_estimate_away(
    run_filter, config_class
) -> None:
    """The rat runs one way while the bias pushes the estimate the other way."""

    recording = _recording(20.0)
    layout = get_layout("2d_full")
    mean = np.zeros(layout.n)
    mean[layout.bias_accel_idx[0]] = -0.35
    variance = np.full(layout.n, 1e-6)
    run_time = np.clip(recording.t_cam - 1.0, 0.0, None)
    recording = _seen(recording, np.outer(run_time, [-0.8, 0.0]))
    half = np.array([0.5 * SPACING, 0.0])
    hidden = (recording.t_cam > 1.0) & (recording.t_cam < 1.2)

    result = run_filter(
        _config(config_class, "2d_full"),
        recording.t_imu,
        np.zeros((recording.t_imu.size, 3)),
        recording.t_cam,
        recording.center - half,
        recording.center + half,
        ~hidden,
        initial_state=FilterState(jnp.asarray(mean), jnp.asarray(np.diag(variance))),
    )

    rejected = np.asarray(result.camera_rejected)
    assert rejected.any()
    assert not rejected[recording.t_cam > 4.0].any()
    error = np.linalg.norm(
        np.asarray(result.filtered_means)[:, :2] - recording.center, axis=1
    )
    assert error[recording.t_cam > 4.0].max() < 0.05


@pytest.mark.parametrize("hidden_s", [0.0, 2.0], ids=["jump", "moved_while_hidden"])
@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_rat_is_found_again_where_it_rests(
    run_filter, run_smoother, config_class, state_mode, hidden_s: float
) -> None:
    """Zero-velocity updates must not hold the estimate where the rat was."""

    # Little process noise, so that the camera is a surprise after the gap as well
    config = dataclasses.replace(
        _config(config_class, state_mode), process_noise_vel=0.005
    )
    recording = _recording(16.0)
    moved = recording.t_cam > 5.0
    recording = _seen(recording, np.where(moved[:, None], [0.8, 0.0], 0.0))
    hidden = moved & (recording.t_cam < 5.0 + hidden_s)

    tracked = _track(
        run_filter,
        run_smoother,
        config,
        recording,
        np.where(hidden[:, None], np.nan, recording.center),
        recording.heading,
    )

    assert np.asarray(tracked.filtered.camera_rejected).any()
    error = _position_error(tracked, recording)
    assert error[recording.t_cam > 5.0 + hidden_s + 1.5].max() < 0.01


@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_estimate_waits_while_the_camera_is_rejected(
    run_filter, run_smoother, config_class, state_mode
) -> None:
    """A rat that stops under a reflection must not be sent on at its old speed."""

    recording = _recording(12.0)
    run_time = np.clip(recording.t_cam, 5.0, 7.0) - 5.0
    recording = _seen(recording, np.outer(run_time, [0.5, 0.0]))
    reflected = (recording.t_cam > 7.0) & (recording.t_cam < 7.4)
    seen = recording.center + np.where(reflected[:, None], [0.0, 1.0], 0.0)

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        seen,
        recording.heading,
    )

    assert np.asarray(tracked.filtered.camera_rejected)[reflected].all()
    assert tracked.position[:, 0].max() < 1.0 + 0.04


@pytest.mark.parametrize("turn_deg", [90.0, 120.0, 170.0])
@pytest.mark.parametrize(
    ("run_filter", "run_smoother", "config_class", "state_mode"), FILTERS
)
def test_heading_is_corrected_although_one_led_flickers(
    run_filter, run_smoother, config_class, state_mode, turn_deg: float
) -> None:
    """Frames with one LED say nothing about the heading, for or against."""

    recording = _recording(14.0)
    heading = np.where(recording.t_cam > 6.0, np.deg2rad(turn_deg), 0.0)
    has_led2 = np.arange(recording.t_cam.size) % 2 == 0

    tracked = _track(
        run_filter,
        run_smoother,
        _config(config_class, state_mode),
        recording,
        recording.center,
        heading,
        has_led2=has_led2,
    )

    error = np.angle(np.exp(1j * (tracked.yaw - heading)))
    assert np.rad2deg(np.abs(error[recording.t_cam > 9.5])).max() < 5.0


@pytest.mark.parametrize(
    ("run_filter", "config_class"),
    [
        pytest.param(extended_kalman_filter, EKFConfig, id="ekf"),
        pytest.param(unscented_kalman_filter, UKFConfig, id="ukf"),
    ],
)
@pytest.mark.parametrize("state_mode", ["2d_full", "2d_cam_3d_imu"])
def test_gravity_of_a_tilted_head_does_not_carry_the_estimate_away(
    run_filter, config_class, state_mode: str
) -> None:
    """These modes take the gravity of a tilted head for acceleration."""

    recording = _recording(20.0)
    layout = get_layout(state_mode)
    tilted = (recording.t_imu > 5.0) & (recording.t_imu < 15.0)
    imu = np.zeros((recording.t_imu.size, 1 + len(layout.bias_accel_idx)))
    imu[tilted, 1] = 9.81 * np.sin(np.deg2rad(45.0))
    if state_mode == "2d_cam_3d_imu":
        imu[:, 3] = 9.81 * np.where(tilted, np.cos(np.deg2rad(45.0)), 1.0)
    half = np.array([0.5 * SPACING, 0.0])
    reflected = (recording.t_cam > 7.0) & (recording.t_cam < 7.5)
    seen = recording.center + np.where(reflected[:, None], [0.0, 1.5], 0.0)

    result = run_filter(
        _config(config_class, state_mode),
        recording.t_imu,
        imu,
        recording.t_cam,
        seen - half,
        seen + half,
        np.ones(recording.t_cam.size, dtype=bool),
    )

    assert np.asarray(result.camera_rejected)[reflected].all()
    position = np.asarray(result.filtered_means)[:, :2]
    assert np.linalg.norm(position, axis=1).max() < 0.3


def test_only_frames_that_judge_the_estimate_change_the_runs() -> None:
    """A pair that is too wide shows a fault of the camera, not of the estimate."""

    accepted = FrameRejection.none()
    yes = jnp.asarray(True)
    runs = RejectionRuns(camera=jnp.asarray(3), heading=jnp.asarray(2))

    def after(rejection: FrameRejection, **frame: bool) -> tuple[int, int]:
        seen = {"has_led": yes, "has_heading": yes}
        seen |= {name: jnp.asarray(value) for name, value in frame.items()}
        new = runs.after(rejection, **seen)
        return int(new.camera), int(new.heading)

    assert after(accepted) == (0, 0)
    assert after(accepted, has_heading=False) == (0, 2)
    assert after(accepted, has_led=False, has_heading=False) == (3, 2)
    assert after(accepted._replace(spacing=yes), has_heading=False) == (3, 2)
    assert after(accepted._replace(camera=yes)) == (4, 2)
    assert after(accepted._replace(heading=yes)) == (0, 3)
