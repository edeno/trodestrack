"""Estimate how an IMU is mounted and scaled from the recording itself.

The accelerometer shows which way is down, turns seen by the LEDs show the gyro
scale and handedness, and accelerations seen by the LEDs show which horizontal
sensor axis points forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from trodestrack.qa.imu_calibration import (
    camera_body_acceleration,
    compute_led_heading,
    finite_dual_led_mask,
    interpolate_columns,
    smooth_time_series,
)

# Turns are compared over this window; long enough that a turn dwarfs LED jitter.
_TURN_WINDOW_S = 2.0
# Only the largest turns are compared.
_TURN_QUANTILE = 0.9
_MIN_TURNS = 20
# LED heading changes below this (rad) count as not turning; it is mostly LED jitter.
_STILL_HEADING_RAD = 0.15
# A scale is reported only when it explains the turns to within this fraction.
_MAX_TURN_RESIDUAL_FRACTION = 0.35
_SCALE_CANDIDATES = np.geomspace(0.1, 10.0, 185)
# Accelerations are compared between these two smoothing scales, which keeps
# steps and starts but removes LED jitter and head tilt.
_ACCEL_SMOOTHING_S = 0.1
_ACCEL_BASELINE_S = 1.0
# Rejects accelerations no rat produces (reflections, LED label errors).
_MAX_CAMERA_ACCEL_MPS2 = 10.0
_LED_SPACING_TOLERANCE = 0.3


@dataclass(frozen=True)
class ImuMountingEstimate:
    """Mounting and scale of the IMU, relative to the input it was given.

    Attributes
    ----------
    accel_magnitude_ratio : float
        Median accelerometer magnitude divided by gravity; 1 when scaled right.
    tilt_deg : float
        Angle between the median accelerometer reading and the expected one.
    gyro_scale_ratio : float
        Factor that makes gyro turns match LED turns; 1 when scaled right,
        negative when they turn in opposite directions, and NaN when the
        recording has too little turning to tell.
    forward_offset_deg : float
        Rotation about the vertical that aligns the levelled sensor with the
        LED1-to-LED2 direction.
    forward_correlation : float
        Correlation between camera and IMU horizontal acceleration at that
        offset, from 0 to 1.
    rotation : NDArray
        Rotation, shape ``(3, 3)``, taking input vectors to the body frame:
        gravity along the expected direction, x along LED1 to LED2.
    """

    accel_magnitude_ratio: float
    tilt_deg: float
    gyro_scale_ratio: float
    forward_offset_deg: float
    forward_correlation: float
    rotation: NDArray[np.float64]


def estimate_imu_mounting(
    *,
    t_imu: NDArray[np.floating],
    gyro_xyz: NDArray[np.floating],
    accel_xyz: NDArray[np.floating],
    t_cam: NDArray[np.floating],
    led1: NDArray[np.floating],
    led2: NDArray[np.floating],
    gravity_body: tuple[float, float, float],
) -> ImuMountingEstimate:
    """Estimate IMU mounting and scale by comparison with gravity and the LEDs.

    Parameters
    ----------
    t_imu : NDArray
        IMU timestamps, shape ``(n_imu,)``, in seconds.
    gyro_xyz, accel_xyz : NDArray
        Angular rate in rad/s and specific force in m/s², each ``(n_imu, 3)``.
    t_cam : NDArray
        Camera timestamps, shape ``(n_cam,)``, in seconds.
    led1, led2 : NDArray
        Rear and front LED positions, each ``(n_cam, 2)``, in meters.
    gravity_body : tuple[float, float, float]
        Reading of a level, resting accelerometer in m/s², along the z-axis of
        the camera frame: negative z for images with y pointing down.

    Returns
    -------
    ImuMountingEstimate
    """
    t_imu = np.asarray(t_imu, dtype=float)
    gyro = np.asarray(gyro_xyz, dtype=float)
    accel = np.asarray(accel_xyz, dtype=float)
    t_cam = np.asarray(t_cam, dtype=float)
    expected = np.asarray(gravity_body, dtype=float)

    magnitude = float(np.median(np.linalg.norm(accel, axis=1)))
    accel_ratio = magnitude / float(np.linalg.norm(expected))
    if magnitude == 0.0:
        return ImuMountingEstimate(
            accel_magnitude_ratio=0.0,
            tilt_deg=float("nan"),
            gyro_scale_ratio=float("nan"),
            forward_offset_deg=float("nan"),
            forward_correlation=0.0,
            rotation=np.eye(3),
        )

    up_reading = np.median(accel, axis=0)
    level = _rotation_between(up_reading, expected)
    good_led = _plausible_led_frames(led1, led2)

    gyro_ratio = _gyro_scale_ratio(
        t_imu, _vertical_rate(t_imu, gyro, accel, expected), t_cam, led1, led2, good_led
    )
    offset, correlation = _forward_offset(
        t_imu, np.einsum("ij,nj->ni", level, accel), t_cam, led1, led2, good_led
    )
    c, s = np.cos(offset), np.sin(offset)
    about_vertical = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return ImuMountingEstimate(
        accel_magnitude_ratio=accel_ratio,
        tilt_deg=float(np.rad2deg(_angle_between(up_reading, expected))),
        gyro_scale_ratio=gyro_ratio,
        forward_offset_deg=float(np.rad2deg(offset)),
        forward_correlation=correlation,
        rotation=about_vertical @ level,
    )


def format_imu_mounting_estimate(estimate: ImuMountingEstimate) -> str:
    """Format a mounting estimate for the calibration report."""

    scale = (
        "undetermined (too little turning)"
        if np.isnan(estimate.gyro_scale_ratio)
        else f"{estimate.gyro_scale_ratio:+.3f}"
    )
    return "\n".join(
        [
            "IMU mounting (1.0 and 0 degrees mean the configuration is right):",
            f"  accel_magnitude_ratio: {estimate.accel_magnitude_ratio:.3f}",
            f"  gyro_scale_ratio: {scale}",
            f"  tilt_deg: {estimate.tilt_deg:.1f}",
            f"  forward_offset_deg: {estimate.forward_offset_deg:+.1f} "
            f"(correlation {estimate.forward_correlation:.2f})",
        ]
    )


def _angle_between(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))


def _rotation_between(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the smallest rotation, ``(3, 3)``, taking source onto target."""

    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:
        if a @ b > 0:
            return np.eye(3)
        # Opposite vectors: half a turn about any perpendicular axis.
        axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + skew + skew @ skew / (1.0 + a @ b)


def _plausible_led_frames(
    led1: NDArray[np.floating], led2: NDArray[np.floating]
) -> NDArray[np.bool_]:
    """Frames, ``(n_cam,)``, whose LED spacing is near the session median."""

    valid = finite_dual_led_mask(led1, led2)
    if not valid.any():
        return valid
    spacing = np.linalg.norm(np.asarray(led2) - np.asarray(led1), axis=1)
    typical = np.median(spacing[valid])
    return valid & (np.abs(spacing - typical) <= _LED_SPACING_TOLERANCE * typical)


def _surrounded_by_good_frames(
    t: NDArray[np.float64], good: NDArray[np.bool_], half_width_s: float
) -> NDArray[np.bool_]:
    n_bad_before = np.concatenate([[0], np.cumsum(~good)])
    first, last = np.searchsorted(t, [t - half_width_s, t + half_width_s])
    return n_bad_before[last] == n_bad_before[first]


def _vertical_rate(
    t_imu: NDArray[np.float64],
    gyro: NDArray[np.float64],
    accel: NDArray[np.float64],
    expected: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotation rate about the camera z-axis, ``(n_imu,)``, for any mounting.

    The z-axis follows the smoothed accelerometer so head tilt does not leak
    into the turn. The gyro bias stays in.
    """
    up = smooth_time_series(t_imu, accel, _ACCEL_BASELINE_S)
    norm = np.linalg.norm(up, axis=1, keepdims=True)
    z_axis = np.sign(expected[2]) * up / np.maximum(norm, 1e-12)
    return np.sum(gyro * z_axis, axis=1)


def _gyro_scale_ratio(
    t_imu: NDArray[np.float64],
    rate: NDArray[np.float64],
    t_cam: NDArray[np.float64],
    led1: NDArray[np.floating],
    led2: NDArray[np.floating],
    good_led: NDArray[np.bool_],
) -> float:
    """Signed factor that best maps gyro turns onto LED turns, or NaN."""

    steps = 0.5 * (rate[1:] + rate[:-1]) * np.diff(t_imu)
    angle = np.concatenate([[0.0], np.cumsum(steps)])
    angle_cam = np.interp(t_cam, t_imu, angle, left=np.nan, right=np.nan)
    heading = compute_led_heading(led1, led2)

    end = np.searchsorted(t_cam, t_cam + _TURN_WINDOW_S)
    inside = end < t_cam.size
    end = np.minimum(end, t_cam.size - 1)
    clean = _surrounded_by_good_frames(t_cam, good_led, 0.05)
    use = inside & clean & clean[end]
    use &= np.abs(t_cam[end] - t_cam - _TURN_WINDOW_S) < 0.05
    gyro_turn = angle_cam[end] - angle_cam
    led_turn = heading[end] - heading
    use &= np.isfinite(gyro_turn) & np.isfinite(led_turn)
    if not use.any():
        return float("nan")

    # Where the LEDs do not turn, the gyro shows its bias, whatever its scale. The
    # median over all turns would not do: many animals mostly turn one way. The
    # halfway frame rules out a full circle.
    halfway = np.searchsorted(t_cam, t_cam + _TURN_WINDOW_S / 2.0)
    halfway = np.minimum(halfway, t_cam.size - 1)
    still = use & clean[halfway]
    for change in (led_turn, heading[halfway] - heading):
        still &= np.abs(np.angle(np.exp(1j * change))) < _STILL_HEADING_RAD
    if np.count_nonzero(still) >= _MIN_TURNS:
        gyro_turn = gyro_turn - np.median(gyro_turn[still])
    gyro_turn, led_turn = gyro_turn[use], led_turn[use]

    large = np.abs(gyro_turn) >= np.quantile(np.abs(gyro_turn), _TURN_QUANTILE)
    gyro_turn, led_turn = gyro_turn[large], led_turn[large]
    if gyro_turn.size < _MIN_TURNS:
        return float("nan")

    candidates = np.concatenate([-_SCALE_CANDIDATES, _SCALE_CANDIDATES])
    difference = led_turn[:, None] - gyro_turn[:, None] * candidates
    residual = np.median(np.abs(np.angle(np.exp(1j * difference))), axis=0)
    best = int(np.argmin(residual))
    typical_turn = np.abs(candidates[best]) * np.median(np.abs(gyro_turn))
    # Without any turning both sides are zero, and no scale fits better than another.
    if residual[best] >= _MAX_TURN_RESIDUAL_FRACTION * typical_turn:
        return float("nan")
    return float(candidates[best])


def _forward_offset(
    t_imu: NDArray[np.float64],
    accel_level: NDArray[np.float64],
    t_cam: NDArray[np.float64],
    led1: NDArray[np.floating],
    led2: NDArray[np.floating],
    good_led: NDArray[np.bool_],
) -> tuple[float, float]:
    """Return the rotation about z in radians, and the correlation it achieves."""

    camera = camera_body_acceleration(
        t_cam, led1, led2, smoothing_sigma_s=_ACCEL_SMOOTHING_S
    )
    imu = interpolate_columns(
        t_imu,
        smooth_time_series(t_imu, accel_level[:, :2], _ACCEL_SMOOTHING_S),
        t_cam,
    )
    camera = camera - smooth_time_series(t_cam, camera, _ACCEL_BASELINE_S)
    imu = imu - smooth_time_series(t_cam, imu, _ACCEL_BASELINE_S)
    use = (
        _surrounded_by_good_frames(t_cam, good_led, 3.0 * _ACCEL_SMOOTHING_S)
        & (t_cam >= t_imu[0])
        & (t_cam <= t_imu[-1])
        & (np.linalg.norm(camera, axis=1) < _MAX_CAMERA_ACCEL_MPS2)
    )
    # As complex numbers, a rotation about z is a multiplication by exp(i angle).
    camera_xy = camera[use, 0] + 1j * camera[use, 1]
    imu_xy = imu[use, 0] + 1j * imu[use, 1]
    power = np.sqrt(np.sum(np.abs(camera_xy) ** 2) * np.sum(np.abs(imu_xy) ** 2))
    if power == 0.0:
        return 0.0, 0.0
    cross = np.sum(camera_xy * np.conj(imu_xy))
    return float(np.angle(cross)), float(np.abs(cross) / power)
