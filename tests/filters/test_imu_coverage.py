"""Filters and smoothers must advance time where the IMU stream has no samples."""

from __future__ import annotations

from typing import NamedTuple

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
from trodestrack.runtime.offline import rts_smoother, sigma_point_smoother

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


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize(
    ("filter_kind", "state_mode"),
    [
        ("ekf", "2d_full"),
        ("ekf", "2d_cam_3d_imu"),
        ("ekf", "2d_cam_6dof_imu_orientation"),
        ("ukf", "2d_full"),
    ],
)
def test_last_sample_before_a_gap_does_not_keep_turning_the_animal(
    filter_kind: str, state_mode: str, smooth: bool
) -> None:
    """The IMU stops during a fast turn; the LEDs then show the animal still."""
    t_cam = np.arange(0.0, 4.0, 1.0 / 30.0)
    t_imu = np.arange(0.004, 2.0, 1.0 / 104.0)
    heading = 3.0 * np.clip(t_cam - 1.0, 0.0, 1.0)
    half = 0.5 * LED_DISTANCE_M * np.column_stack([np.cos(heading), np.sin(heading)])
    noise = np.random.default_rng(0).normal(scale=0.001, size=(2, *half.shape))
    U_imu = np.zeros((t_imu.size, 6))
    U_imu[:, 2] = np.where(t_imu > 1.0, 3.0, 0.0)
    U_imu[:, 5] = GRAVITY_MPS2
    columns = {"2d_full": [2, 3, 4], "2d_cam_3d_imu": [2, 3, 4, 5]}
    U_imu = U_imu[:, columns.get(state_mode, slice(None))]

    run, make_config, run_smoother = {
        "ekf": (extended_kalman_filter, EKFConfig, rts_smoother),
        "ukf": (unscented_kalman_filter, UKFConfig, sigma_point_smoother),
    }[filter_kind]
    config = make_config(state_mode=state_mode, led_distance=LED_DISTANCE_M)
    mask = np.ones(t_cam.size, dtype=bool)
    result = run(config, t_imu, U_imu, t_cam, noise[0] - half, noise[1] + half, mask)
    means = result.filtered_means
    if smooth:
        means = run_smoother(
            result, config, t_imu, U_imu, t_cam, mask_cam=mask
        ).smoothed_means

    layout = get_layout(state_mode)
    yaw = np.array([float(state_yaw(mean, layout)) for mean in means])
    error = np.angle(np.exp(1j * (yaw - heading)))
    assert np.max(np.abs(error[t_cam > 2.0])) < np.deg2rad(12.0)
    gyro_z_bias = np.asarray(means)[:, layout.bias_gyro_idx[-1]]
    assert np.max(np.abs(gyro_z_bias)) < 0.05
