"""Filters and smoothers must advance time where the IMU stream has no samples."""

from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np
import pytest

from trodestrack.models.ekf import (
    EKFConfig,
    extended_kalman_filter,
    extended_kalman_filter_3d,
)
from trodestrack.models.filter_common import state_yaw
from trodestrack.models.state_layout import get_layout
from trodestrack.models.ukf import UKFConfig, unscented_kalman_filter
from trodestrack.runtime.offline import (
    rts_smoother,
    sigma_point_smoother,
)

RADIUS_M = 0.8
YAW_RATE_RADPS = 0.5
GRAVITY_MPS2 = 9.81
LED_DISTANCE_M = 0.04
DURATION_S = 12.0

COVERAGE = {
    "gap": lambda t: (t < 5.0) | (t > 7.0),
    "ends_early": lambda t: t < 8.0,
    "starts_late": lambda t: t > 4.0,
}


class CircularSession(NamedTuple):
    t_imu: np.ndarray
    U_imu: np.ndarray
    t_cam: np.ndarray
    led1: np.ndarray
    led2: np.ndarray
    position: np.ndarray


def _circular_session(state_mode: str, *, t_start: float = 0.0) -> CircularSession:
    """Noise-free 0.4 m/s circle whose IMU matches the motion exactly."""

    t_cam = np.arange(0.0, DURATION_S, 1.0 / 30.0)
    t_imu = np.arange(0.004, DURATION_S, 1.0 / 104.0)
    angle = YAW_RATE_RADPS * t_cam
    outward = np.column_stack([np.cos(angle), np.sin(angle)])
    forward = np.column_stack([-np.sin(angle), np.cos(angle)])
    position = RADIUS_M * outward

    zeros = np.zeros_like(t_imu)
    yaw_rate = np.full_like(t_imu, YAW_RATE_RADPS)
    to_center = np.full_like(t_imu, RADIUS_M * YAW_RATE_RADPS**2)
    up = np.full_like(t_imu, GRAVITY_MPS2)
    channels = {
        "vision_only": [zeros, zeros, zeros],
        "2d_full": [yaw_rate, zeros, to_center],
        "2d_cam_3d_imu": [yaw_rate, zeros, to_center, up],
        "2d_cam_6dof_imu_orientation": [zeros, zeros, yaw_rate, zeros, to_center, up],
        "3d_cam_6dof_imu": [zeros, zeros, yaw_rate, zeros, to_center, up],
    }
    return CircularSession(
        t_imu=t_imu + t_start,
        U_imu=np.column_stack(channels[state_mode]),
        t_cam=t_cam + t_start,
        led1=position - 0.5 * LED_DISTANCE_M * forward,
        led2=position + 0.5 * LED_DISTANCE_M * forward,
        position=position,
    )


def _max_error_after_settling(means: np.ndarray, session: CircularSession) -> float:
    settled = session.t_cam - session.t_cam[0] > 1.0
    error = np.linalg.norm(np.asarray(means)[:, :2] - session.position, axis=1)
    return float(error[settled].max())


@pytest.mark.parametrize("coverage", COVERAGE)
@pytest.mark.parametrize(
    "state_mode",
    ["vision_only", "2d_full", "2d_cam_3d_imu", "2d_cam_6dof_imu_orientation"],
)
def test_ekf_and_smoother_follow_camera_without_imu(
    state_mode: str, coverage: str
) -> None:
    """The camera stays on, so losing the IMU must not cost position accuracy."""

    session = _circular_session(state_mode)
    keep = COVERAGE[coverage](session.t_imu)
    config = EKFConfig(
        state_mode=state_mode,
        led_distance=LED_DISTANCE_M,
        use_mahalanobis_gating=False,
        enable_zupt=False,
    )
    mask = np.ones(session.t_cam.size, dtype=bool)
    imu = (session.t_imu[keep], session.U_imu[keep])

    filtered = extended_kalman_filter(
        config, *imu, session.t_cam, session.led1, session.led2, mask
    )
    smoothed = rts_smoother(filtered, config, *imu, session.t_cam, mask_cam=mask)

    assert _max_error_after_settling(filtered.filtered_means, session) < 0.01
    assert _max_error_after_settling(smoothed.smoothed_means, session) < 0.01


@pytest.mark.parametrize("coverage", COVERAGE)
def test_ukf_and_smoother_follow_camera_without_imu(coverage: str) -> None:
    session = _circular_session("2d_full")
    keep = COVERAGE[coverage](session.t_imu)
    config = UKFConfig(
        state_mode="2d_full",
        led_distance=LED_DISTANCE_M,
        use_mahalanobis_gating=False,
        enable_zupt=False,
    )
    mask = np.ones(session.t_cam.size, dtype=bool)
    imu = (session.t_imu[keep], session.U_imu[keep])

    filtered = unscented_kalman_filter(
        config, *imu, session.t_cam, session.led1, session.led2, mask
    )
    smoothed = sigma_point_smoother(
        filtered, config, *imu, session.t_cam, mask_cam=mask
    )

    assert _max_error_after_settling(filtered.filtered_means, session) < 0.01
    assert _max_error_after_settling(smoothed.smoothed_means, session) < 0.01


@pytest.mark.parametrize("coverage", COVERAGE)
def test_3d_ekf_follows_camera_without_imu(coverage: str) -> None:
    session = _circular_session("3d_cam_6dof_imu")
    keep = COVERAGE[coverage](session.t_imu)
    config = EKFConfig(
        state_mode="3d_cam_6dof_imu", use_mahalanobis_gating=False, enable_zupt=False
    )
    leds = np.stack([session.led1, session.led2], axis=1)
    leds = np.concatenate([leds, np.zeros((*leds.shape[:2], 1))], axis=2)
    half = 0.5 * LED_DISTANCE_M
    offsets = np.array([[-half, 0.0, 0.0], [half, 0.0, 0.0]])

    filtered = extended_kalman_filter_3d(
        config,
        session.t_imu[keep],
        session.U_imu[keep],
        session.t_cam,
        leds,
        offsets,
    )

    assert _max_error_after_settling(filtered.filtered_means, session) < 0.01


def test_uncertainty_grows_when_camera_and_imu_are_both_lost() -> None:
    """Two blind seconds must leave the filter unsure, not frozen and confident."""

    session = _circular_session("2d_cam_6dof_imu_orientation")
    config = EKFConfig(
        state_mode="2d_cam_6dof_imu_orientation",
        led_distance=LED_DISTANCE_M,
        use_mahalanobis_gating=False,
        enable_zupt=False,
    )
    keep = COVERAGE["gap"](session.t_imu)
    mask = COVERAGE["gap"](session.t_cam)
    led1 = np.where(mask[:, None], session.led1, np.nan)
    led2 = np.where(mask[:, None], session.led2, np.nan)

    def last_blind_variance(imu_keep: np.ndarray) -> float:
        filtered = extended_kalman_filter(
            config,
            session.t_imu[imu_keep],
            session.U_imu[imu_keep],
            session.t_cam,
            led1,
            led2,
            mask,
        )
        last_blind = np.flatnonzero(~mask)[-1]
        return float(np.asarray(filtered.filtered_covariances)[last_blind, 0, 0])

    with_imu = last_blind_variance(np.ones(session.t_imu.size, dtype=bool))
    without_imu = last_blind_variance(keep)

    np.testing.assert_allclose(without_imu, with_imu, rtol=0.05)


def test_unix_timestamps_give_the_same_estimate_as_session_time() -> None:
    """Sample spacing must be computed before times are rounded to float32."""

    estimates = []
    for t_start in (0.0, 1_700_000_000.0):
        session = _circular_session("2d_cam_6dof_imu_orientation", t_start=t_start)
        config = EKFConfig(
            state_mode="2d_cam_6dof_imu_orientation", led_distance=LED_DISTANCE_M
        )
        mask = np.ones(session.t_cam.size, dtype=bool)
        filtered = extended_kalman_filter(
            config,
            session.t_imu,
            session.U_imu,
            session.t_cam,
            session.led1,
            session.led2,
            mask,
        )
        estimates.append(np.asarray(filtered.filtered_means))

    np.testing.assert_allclose(estimates[1], estimates[0], atol=1e-3)


def test_held_sample_is_not_evidence_of_rest() -> None:
    """A quiet sample from before an IMU gap must not keep declaring rest.

    Zero-velocity updates shrink the velocity variance while the IMU reports
    rest. Without IMU data it must return to the level of a filter that has no
    zero-velocity updates.
    """

    session = _circular_session("2d_cam_6dof_imu_orientation")
    t_imu = session.t_imu[COVERAGE["gap"](session.t_imu)]
    U_imu = np.zeros((t_imu.size, 6))
    U_imu[:, 5] = GRAVITY_MPS2
    mask = np.ones(session.t_cam.size, dtype=bool)
    half = np.tile([0.5 * LED_DISTANCE_M, 0.0], (session.t_cam.size, 1))
    layout = get_layout("2d_cam_6dof_imu_orientation")

    def velocity_variance(enable_zupt: bool) -> np.ndarray:
        config = EKFConfig(
            state_mode="2d_cam_6dof_imu_orientation",
            led_distance=LED_DISTANCE_M,
            process_noise_vel=1.0,
            use_mahalanobis_gating=False,
            enable_zupt=enable_zupt,
        )
        filtered = extended_kalman_filter(
            config, t_imu, U_imu, session.t_cam, -half, half, mask
        )
        vx = layout.vel_idx[0]
        return np.asarray(filtered.filtered_covariances)[:, vx, vx]

    ratio = velocity_variance(True) / velocity_variance(False)
    before_gap = np.searchsorted(session.t_cam, 4.9)
    late_in_gap = np.searchsorted(session.t_cam, 6.9)

    assert ratio[before_gap] < 0.5
    assert ratio[late_in_gap] > 0.95


FILTERS = [
    ("ekf", "2d_full"),
    ("ekf", "2d_cam_3d_imu"),
    ("ekf", "2d_cam_6dof_imu_orientation"),
    ("ekf", "3d_cam_6dof_imu"),
    ("ukf", "2d_full"),
]


class Estimate(NamedTuple):
    position: np.ndarray
    yaw: np.ndarray
    yaw_sd: np.ndarray
    gyro_z_bias: np.ndarray
    gyro_z_bias_variance: np.ndarray


def _estimate(
    filter_kind: str,
    state_mode: str,
    t_imu: np.ndarray,
    U_imu: np.ndarray,
    t_cam: np.ndarray,
    led1: np.ndarray,
    led2: np.ndarray,
    visible: np.ndarray,
    *,
    smooth: bool = False,
    **settings: object,
) -> Estimate:
    """Run a filter, and its smoother if asked, on six-channel IMU samples."""
    columns = {"2d_full": [2, 3, 4], "2d_cam_3d_imu": [2, 3, 4, 5]}
    U_imu = U_imu[:, columns.get(state_mode, slice(None))]
    make_config = {"ekf": EKFConfig, "ukf": UKFConfig}[filter_kind]
    config = make_config(state_mode=state_mode, led_distance=LED_DISTANCE_M, **settings)
    if state_mode == "3d_cam_6dof_imu":
        leds = np.stack([led1, led2], axis=1)
        leds = np.concatenate([leds, np.zeros((*leds.shape[:2], 1))], axis=2)
        half = 0.5 * LED_DISTANCE_M
        result = extended_kalman_filter_3d(
            config,
            t_imu,
            U_imu,
            t_cam,
            np.where(visible[:, None, None], leds, np.nan),
            np.array([[-half, 0.0, 0.0], [half, 0.0, 0.0]]),
        )
        run_smoother = rts_smoother
        mask = {}
    else:
        run, run_smoother = {
            "ekf": (extended_kalman_filter, rts_smoother),
            "ukf": (unscented_kalman_filter, sigma_point_smoother),
        }[filter_kind]
        result = run(config, t_imu, U_imu, t_cam, led1, led2, visible)
        mask = {"mask_cam": visible}
    means, covs = result.filtered_means, result.filtered_covariances
    if smooth:
        smoothed = run_smoother(result, config, t_imu, U_imu, t_cam, **mask)
        means, covs = smoothed.smoothed_means, smoothed.smoothed_covariances

    layout = get_layout(state_mode)
    yaw_gradient = jax.vmap(jax.grad(lambda mean: state_yaw(mean, layout)))(means)
    gradient, covs = np.asarray(yaw_gradient), np.asarray(covs)
    bias_idx = layout.bias_gyro_idx[-1]
    return Estimate(
        position=np.asarray(means)[:, :2],
        yaw=np.asarray(jax.vmap(lambda mean: state_yaw(mean, layout))(means)),
        yaw_sd=np.sqrt(np.einsum("ti,tij,tj->t", gradient, covs, gradient)),
        gyro_z_bias=np.asarray(means)[:, bias_idx],
        gyro_z_bias_variance=covs[:, bias_idx, bias_idx],
    )


def _turning_leds(
    heading: np.ndarray, noise_m: float = 0.001
) -> tuple[np.ndarray, np.ndarray]:
    """LEDs of an animal that turns around the origin."""
    half = 0.5 * LED_DISTANCE_M * np.column_stack([np.cos(heading), np.sin(heading)])
    noise = np.random.default_rng(0).normal(scale=noise_m, size=(2, *half.shape))
    return noise[0] - half, noise[1] + half


def _wrapped(angle: np.ndarray) -> np.ndarray:
    return np.abs(np.angle(np.exp(1j * angle)))


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("hidden_s", [0.0, 0.9])
@pytest.mark.parametrize(("filter_kind", "state_mode"), FILTERS)
def test_last_sample_before_a_gap_does_not_keep_turning_the_animal(
    filter_kind: str, state_mode: str, hidden_s: float, smooth: bool
) -> None:
    """The IMU stops during a fast turn; the LEDs then show the animal still."""
    t_cam = np.arange(0.0, 4.0, 1.0 / 30.0)
    t_imu = np.arange(0.004, 2.0, 1.0 / 104.0)
    heading = 3.0 * np.clip(t_cam - 1.0, 0.0, 1.0)
    U_imu = np.zeros((t_imu.size, 6))
    U_imu[:, 2] = np.where(t_imu > 1.0, 3.0, 0.0)
    U_imu[:, 5] = GRAVITY_MPS2
    visible = (t_cam < 2.0) | (t_cam > 2.0 + hidden_s)

    estimate = _estimate(
        filter_kind,
        state_mode,
        t_imu,
        U_imu,
        t_cam,
        *_turning_leds(heading),
        visible,
        smooth=smooth,
    )

    error = _wrapped(estimate.yaw - heading)
    assert np.max(error[t_cam > 2.0]) < np.deg2rad(12.0)
    assert np.max(np.abs(estimate.gyro_z_bias)) < 0.05


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize(("filter_kind", "state_mode"), FILTERS)
def test_a_turn_that_nothing_saw_leaves_the_heading_unsure(
    filter_kind: str, state_mode: str, smooth: bool
) -> None:
    """IMU and LEDs are both lost while the animal turns."""
    # The quaternion smoothers are linear in the quaternion, so they place only a
    # moderate unseen turn correctly.
    has_quaternion = get_layout(state_mode).has_quaternion_orientation
    turn = np.deg2rad(20.0 if smooth and has_quaternion else 90.0)
    t_cam = np.arange(0.0, 6.0, 1.0 / 30.0)
    t_imu = np.arange(0.004, 6.0, 1.0 / 104.0)
    t_imu = t_imu[(t_imu < 2.0) | (t_imu > 4.0)]
    visible = (t_cam <= 2.0) | (t_cam >= 4.0)
    heading = np.clip((t_cam - 2.0) / 2.0, 0.0, 1.0) * turn
    U_imu = np.zeros((t_imu.size, 6))
    U_imu[:, 5] = GRAVITY_MPS2

    estimate = _estimate(
        filter_kind,
        state_mode,
        t_imu,
        U_imu,
        t_cam,
        *_turning_leds(heading),
        visible,
        smooth=smooth,
    )

    error = _wrapped(estimate.yaw - heading)
    assert np.all(error[~visible] < 3.0 * estimate.yaw_sd[~visible])
    assert np.max(error[t_cam > 4.2]) < np.deg2rad(10.0)
    if smooth:
        # Knowing both ends, the best guess is a steady turn
        assert np.max(error[~visible]) < 0.2


@pytest.mark.parametrize(("filter_kind", "state_mode"), FILTERS)
def test_camera_teaches_no_gyro_bias_before_the_imu_starts(
    filter_kind: str, state_mode: str
) -> None:
    """Turns seen by the LEDs say nothing about a gyro that was not running."""
    t_cam = np.arange(0.0, 20.0, 1.0 / 30.0)
    t_imu = np.arange(19.0, 20.0, 1.0 / 104.0)
    heading = 2.0 * np.sin(1.3 * t_cam) + 0.05 * t_cam**2
    U_imu = np.zeros((t_imu.size, 6))
    U_imu[:, 5] = GRAVITY_MPS2

    estimate = _estimate(
        filter_kind,
        state_mode,
        t_imu,
        U_imu,
        t_cam,
        *_turning_leds(heading),
        np.ones(t_cam.size, dtype=bool),
    )

    before = t_cam < 18.5
    np.testing.assert_allclose(estimate.gyro_z_bias[before], 0.0, atol=1e-4)
    variance = estimate.gyro_z_bias_variance[before]
    assert np.all(np.diff(variance) > -1e-3 * variance[0])


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("pitch_deg", [0.0, 20.0])
@pytest.mark.parametrize(("filter_kind", "state_mode"), FILTERS)
def test_a_still_animal_stays_put_when_everything_is_lost(
    filter_kind: str, state_mode: str, pitch_deg: float, smooth: bool
) -> None:
    """Neither the learned sensor biases nor a tilted head may start a movement."""
    layout = get_layout(state_mode)
    if pitch_deg and not layout.has_quaternion_orientation:
        pytest.skip("this mode assumes a level sensor")
    t_cam = np.arange(0.0, 12.0, 1.0 / 30.0)
    t_imu = np.arange(0.004, 10.0, 1.0 / 104.0)
    pitch = np.deg2rad(pitch_deg)
    U_imu = np.tile(
        [
            *[0.0, 0.0, 0.1],
            *[0.3 - GRAVITY_MPS2 * np.sin(pitch), -0.2, GRAVITY_MPS2 * np.cos(pitch)],
        ],
        (t_imu.size, 1),
    )

    estimate = _estimate(
        filter_kind,
        state_mode,
        t_imu,
        U_imu,
        t_cam,
        *_turning_leds(np.zeros(t_cam.size)),
        t_cam < 10.0,
        smooth=smooth,
        enable_experimental_accel_translation=layout.has_quaternion_orientation,
    )

    last_seen = np.searchsorted(t_cam, 10.0) - 1
    drift = estimate.position[last_seen:] - estimate.position[last_seen]
    assert np.max(np.linalg.norm(drift, axis=1)) < 0.05
    turned = _wrapped(estimate.yaw[last_seen:] - estimate.yaw[last_seen])
    assert np.max(turned) < np.deg2rad(3.0)
