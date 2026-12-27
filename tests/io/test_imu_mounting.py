"""Mounting, gravity, and scale of the IMU in SpikeGadgets/Trodes sessions.

The synthetic recordings follow the Trodes image convention: x right, y down,
and therefore z into the floor. A level, resting accelerometer in that frame
reads one g along -z.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
import yaml

from trodestrack.config import SessionConfig, load_session_config
from trodestrack.io.session import load_session, write_session_diagnostics
from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import state_yaw
from trodestrack.models.state_layout import get_layout
from trodestrack.qa.imu_mounting import estimate_imu_mounting

GRAVITY = 9.80665
GRAVITY_BODY = (0.0, 0.0, -GRAVITY)
GYRO_DPS_PER_LSB = 0.070
ACCEL_G_PER_LSB = 0.000061
METERS_PER_PIXEL = 0.002


def _rotation(axis: str, degrees: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return {
        "x": np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
        "y": np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
        "z": np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
    }[axis]


# Sensor-to-body rotations: sideways and tilted, and gravity on the sensor's -x.
MOUNTINGS = {
    "aligned": np.eye(3),
    "sideways_tilted": _rotation("z", -95.0) @ _rotation("x", 20.0),
    "on_its_side": _rotation("z", 170.0) @ _rotation("y", -90.0),
}


class Recording(NamedTuple):
    t_imu: np.ndarray
    gyro_body: np.ndarray
    accel_body: np.ndarray
    t_cam: np.ndarray
    led1: np.ndarray
    led2: np.ndarray
    heading: np.ndarray


def _recording(*, duration_s: float = 120.0, turning: float = 1.0) -> Recording:
    """Smooth walking with large turns, pauses, and small sensor noise."""

    t_imu = np.arange(0.0, duration_s, 0.01)
    t_cam = np.arange(0.5, duration_s - 0.5, 1.0 / 30.0)

    def heading(t: np.ndarray) -> np.ndarray:
        return turning * (2.5 * np.sin(0.9 * t) + 1.0 * np.sin(2.3 * t + 1.0))

    # The walking envelope reaches zero, which provides stationary samples.
    def position(t: np.ndarray) -> np.ndarray:
        envelope = np.clip(np.sin(2.0 * np.pi * t / 40.0), 0.0, None) ** 2
        return envelope[:, None] * np.column_stack(
            [0.3 * np.sin(1.9 * t), 0.3 * np.cos(2.6 * t)]
        )

    step = 1e-3
    yaw_rate = (heading(t_imu + step) - heading(t_imu - step)) / (2.0 * step)
    accel_world = (
        position(t_imu + step) - 2.0 * position(t_imu) + position(t_imu - step)
    ) / step**2
    c, s = np.cos(heading(t_imu)), np.sin(heading(t_imu))
    accel_body = np.column_stack(
        [
            c * accel_world[:, 0] + s * accel_world[:, 1],
            -s * accel_world[:, 0] + c * accel_world[:, 1],
            np.full(t_imu.size, -GRAVITY),
        ]
    )
    zeros = np.zeros(t_imu.size)
    gyro_body = np.column_stack([zeros, zeros, yaw_rate])

    rng = np.random.default_rng(0)
    half = 0.02 * np.column_stack([np.cos(heading(t_cam)), np.sin(heading(t_cam))])
    center = position(t_cam) + 0.5
    return Recording(
        t_imu=t_imu,
        gyro_body=gyro_body + rng.normal(0.0, 0.005, gyro_body.shape),
        accel_body=accel_body + rng.normal(0.0, 0.05, accel_body.shape),
        t_cam=t_cam,
        led1=center - half + rng.normal(0.0, 0.001, center.shape),
        led2=center + half + rng.normal(0.0, 0.001, center.shape),
        heading=heading(t_cam),
    )


def _to_sensor(body: np.ndarray, sensor_to_body: np.ndarray) -> np.ndarray:
    """Express body-frame vectors ``(n_time, 3)`` in the sensor's own axes."""

    return np.einsum("ji,nj->ni", sensor_to_body, body)


def _angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    cosine = 0.5 * (np.trace(a @ b.T) - 1.0)
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _estimate(recording: Recording, gyro: np.ndarray, accel: np.ndarray):
    return estimate_imu_mounting(
        t_imu=recording.t_imu,
        gyro_xyz=gyro,
        accel_xyz=accel,
        t_cam=recording.t_cam,
        led1=recording.led1,
        led2=recording.led2,
        gravity_body=GRAVITY_BODY,
    )


@pytest.mark.parametrize("name", MOUNTINGS)
def test_estimate_recovers_mounting(name: str) -> None:
    recording = _recording()
    sensor_to_body = MOUNTINGS[name]

    estimate = _estimate(
        recording,
        _to_sensor(recording.gyro_body, sensor_to_body),
        _to_sensor(recording.accel_body, sensor_to_body),
    )

    assert _angle_between_deg(estimate.rotation, sensor_to_body) < 4.0
    assert np.linalg.det(estimate.rotation) == pytest.approx(1.0)
    assert estimate.gyro_scale_ratio == pytest.approx(1.0, abs=0.05)
    assert estimate.accel_magnitude_ratio == pytest.approx(1.0, abs=0.05)
    assert estimate.forward_correlation > 0.8


@pytest.mark.parametrize("true_over_configured", [0.22, 0.5, 4.6])
def test_estimate_recovers_gyro_scale(true_over_configured: float) -> None:
    recording = _recording()

    estimate = _estimate(
        recording, recording.gyro_body / true_over_configured, recording.accel_body
    )

    assert estimate.gyro_scale_ratio == pytest.approx(true_over_configured, rel=0.05)


def test_mirrored_gyro_has_negative_scale() -> None:
    """A left-handed axis assignment turns the opposite way to the LEDs."""

    recording = _recording()

    estimate = _estimate(recording, -recording.gyro_body, recording.accel_body)

    assert estimate.gyro_scale_ratio == pytest.approx(-1.0, abs=0.05)


def test_scale_is_undetermined_without_turning() -> None:
    recording = _recording(turning=0.01)

    estimate = _estimate(recording, 3.0 * recording.gyro_body, recording.accel_body)

    assert np.isnan(estimate.gyro_scale_ratio)


def test_scale_is_undetermined_for_a_perfectly_still_recording() -> None:
    recording = _recording()
    still = recording._replace(
        led1=np.zeros_like(recording.led1),
        led2=np.zeros_like(recording.led2) + [0.04, 0.0],
    )

    estimate = _estimate(
        still,
        np.zeros_like(recording.gyro_body),
        np.zeros_like(recording.accel_body) + GRAVITY_BODY,
    )

    assert np.isnan(estimate.gyro_scale_ratio)


def test_scale_is_right_for_an_animal_that_keeps_circling_one_way() -> None:
    """Net turning is motion, not gyro bias."""
    recording = _recording()
    circling = 1.0 * recording.t_cam
    c, s = np.cos(circling), np.sin(circling)
    turn = np.array([[c, -s], [s, c]])
    recording.gyro_body[:, 2] += 1.0
    leds = [
        np.einsum("ijt,tj->ti", turn, led - 0.5) + 0.5
        for led in (recording.led1, recording.led2)
    ]

    # Accelerometer readings of this circling differ, but only gravity matters here
    estimate = _estimate(
        recording._replace(led1=leds[0], led2=leds[1]),
        recording.gyro_body,
        recording.accel_body,
    )

    assert estimate.gyro_scale_ratio == pytest.approx(1.0, abs=0.05)


def test_scale_is_right_for_an_animal_that_turns_one_way_and_pauses() -> None:
    """Only the pauses show the gyro's offset, not the typical turn."""
    recording = _recording()

    def turned(t: np.ndarray) -> np.ndarray:
        return 1.5 * (7.0 * (t // 10.0) + np.minimum(t % 10.0, 7.0))

    half = 0.02 * np.column_stack(
        [np.cos(turned(recording.t_cam)), np.sin(turned(recording.t_cam))]
    )
    gyro = np.zeros_like(recording.gyro_body)
    gyro[:, 2] = np.where(recording.t_imu % 10.0 < 7.0, 1.5, 0.0) + 0.05
    accel = np.tile([0.0, 0.0, -GRAVITY], (recording.t_imu.size, 1))

    estimate = _estimate(recording._replace(led1=-half, led2=half), gyro, accel)

    assert estimate.gyro_scale_ratio == pytest.approx(1.0, abs=0.05)


def test_scale_is_right_despite_a_large_gyro_offset() -> None:
    recording = _recording(turning=0.3)

    estimate = _estimate(
        recording, recording.gyro_body + [0.0, 0.0, 0.3], recording.accel_body
    )

    assert estimate.gyro_scale_ratio == pytest.approx(1.0, abs=0.05)


def test_led_dropouts_do_not_bias_the_estimate() -> None:
    recording = _recording()
    hidden = (recording.t_cam % 7.0) < 1.0
    recording.led1[hidden] = np.nan
    recording.led2[hidden] = [0.0, 0.0]
    sensor_to_body = MOUNTINGS["sideways_tilted"]

    estimate = _estimate(
        recording,
        _to_sensor(recording.gyro_body, sensor_to_body),
        _to_sensor(recording.accel_body, sensor_to_body),
    )

    assert _angle_between_deg(estimate.rotation, sensor_to_body) < 5.0
    assert estimate.gyro_scale_ratio == pytest.approx(1.0, abs=0.05)


def _write_session(
    directory: Path,
    recording: Recording,
    sensor_to_body: np.ndarray,
    *,
    gyro_dps_per_lsb: float = GYRO_DPS_PER_LSB,
    led_visible: np.ndarray | None = None,
    imu: dict[str, object] | None = None,
    state_mode: str = "2d_cam_6dof_imu_orientation",
    enable_accel_translation: bool = False,
    led_identity: dict[str, object] | None = None,
) -> SessionConfig:
    """Write raw-count parquets as a headstage with this mounting records them.

    ``imu`` overrides the configured IMU settings; ``None`` values are left out.
    """

    gyro = _to_sensor(recording.gyro_body, sensor_to_body)
    accel = _to_sensor(recording.accel_body, sensor_to_body)
    gyro_lsb = np.round(np.rad2deg(gyro) / gyro_dps_per_lsb)
    accel_lsb = np.round(accel / GRAVITY / ACCEL_G_PER_LSB)
    columns = {"time": recording.t_imu}
    for i, axis in enumerate("XYZ"):
        columns[f"Headstage_Gyro{axis}"] = gyro_lsb[:, i]
        columns[f"Headstage_Accel{axis}"] = accel_lsb[:, i]
    pd.DataFrame(columns).to_parquet(directory / "imu.parquet")

    leds = np.column_stack([recording.led1, recording.led2]) / METERS_PER_PIXEL
    if led_visible is not None:
        leds = np.where(led_visible[:, None], leds, np.nan)
    pd.DataFrame(leds, columns=["xloc", "yloc", "xloc2", "yloc2"]).assign(
        time=recording.t_cam
    ).to_parquet(directory / "position.parquet")

    imu_settings = {
        "sample_hold_strategy": "none",
        "gyro_scale_dps_per_lsb": GYRO_DPS_PER_LSB,
        **(imu or {}),
    }
    config = {
        "inputs": {
            "format": "spikegadgets_trodes",
            "imu_file": "imu.parquet",
            "position_file": "position.parquet",
        },
        "camera": {"meters_per_pixel": METERS_PER_PIXEL},
        "imu": {k: v for k, v in imu_settings.items() if v is not None},
        "led_identity": led_identity or {},
        "filter": {
            "state_mode": state_mode,
            "enable_experimental_accel_translation": enable_accel_translation,
            "use_mahalanobis_gating": False,
        },
    }
    path = directory / "session.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_session_config(path)


def _calibration_error(config: SessionConfig) -> str | None:
    error = load_session(config).diagnostics.get("imu_calibration_error")
    return None if error is None else str(error)


def _suggested_rotation(text: str) -> list[list[float]]:
    _, setting, value = text.partition("imu.sensor_to_body_rotation: ")
    assert setting, text
    return yaml.safe_load(value.splitlines()[0])


def test_rotation_is_applied_to_both_sensors(tmp_path: Path) -> None:
    recording = _recording(duration_s=60.0)
    sensor_to_body = MOUNTINGS["on_its_side"]
    config = _write_session(
        tmp_path,
        recording,
        sensor_to_body,
        imu={"sensor_to_body_rotation": sensor_to_body.tolist()},
    )

    session = load_session(config)

    np.testing.assert_allclose(session.U_imu[:, :3], recording.gyro_body, atol=2e-3)
    np.testing.assert_allclose(session.U_imu[:, 3:], recording.accel_body, atol=2e-3)


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([1.0, 1.0, -1.0]),
        np.diag([2.0, 1.0, 0.5]),
        np.full((3, 3), np.nan),
        np.eye(2),
    ],
    ids=["mirror", "stretch", "nan", "wrong_shape"],
)
def test_config_rejects_matrices_that_are_not_rotations(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError, match="sensor_to_body_rotation"):
        SessionConfig.model_validate(
            {
                "inputs": {
                    "format": "spikegadgets_trodes",
                    "imu_file": "imu.parquet",
                    "position_file": "position.parquet",
                },
                "imu": {"sensor_to_body_rotation": matrix.tolist()},
            }
        )


def test_correct_session_passes_calibration(tmp_path: Path) -> None:
    config = _write_session(tmp_path, _recording(), np.eye(3))

    assert _calibration_error(config) is None


@pytest.mark.parametrize("lag_s", [0.15, -0.15, 0.7, 1.1, -3.0])
def test_shifted_imu_clock_is_refused_with_the_right_offset(
    tmp_path: Path, lag_s: float
) -> None:
    recording = _recording()
    shifted = recording._replace(t_imu=recording.t_imu + lag_s)
    error = _calibration_error(_write_session(tmp_path, shifted, np.eye(3)))

    assert error is not None
    suggested = float(error.rpartition("imu.time_offset_s: ")[2])
    assert suggested == pytest.approx(-lag_s, abs=0.011)

    fixed = _write_session(
        tmp_path, shifted, np.eye(3), imu={"time_offset_s": suggested}
    )
    assert _calibration_error(fixed) is None


@pytest.mark.parametrize("turning", [0.005, 0.01, 0.02])
def test_uncertain_clock_lag_is_not_held_against_the_session(
    tmp_path: Path, turning: float
) -> None:
    """With little turning the best lag is mostly noise."""
    recording = _recording(turning=turning)
    error = _calibration_error(_write_session(tmp_path, recording, np.eye(3)))

    assert error is None or "time_offset_s:" not in error


def test_unchecked_clock_is_reported(tmp_path: Path) -> None:
    """A lag beyond the searched range must not look like a clock that was checked."""
    recording = _recording()
    rng = np.random.default_rng(0)
    noisy = recording.gyro_body + rng.normal(0.0, 8.0, recording.gyro_body.shape)
    checked, unchecked = (
        load_session(
            _write_session(tmp_path, recording._replace(gyro_body=gyro), np.eye(3))
        )
        for gyro in (recording.gyro_body, noisy)
    )

    assert "imu_clock_check" not in checked.diagnostics
    assert 0.1 < unchecked.diagnostics["imu_calibration"].yaw_rate_fit.correlation < 0.4
    assert "could not be checked" in unchecked.diagnostics["imu_clock_check"]
    write_session_diagnostics(unchecked, tmp_path / "out")
    report = (tmp_path / "out" / "imu_calibration_report.txt").read_text()
    assert unchecked.diagnostics["imu_clock_check"] in report


def test_small_clock_lag_is_accepted(tmp_path: Path) -> None:
    recording = _recording()
    shifted = recording._replace(t_imu=recording.t_imu + 0.05)

    assert _calibration_error(_write_session(tmp_path, shifted, np.eye(3))) is None


def test_each_gyro_update_becomes_one_sample(tmp_path: Path) -> None:
    """Rows repeat held values, and the accelerometer updates later than the gyro."""
    recording = _recording(duration_s=20.0)
    gyro = recording.gyro_body.copy()
    gyro[::2, 0] += 0.5  # never the same twice in a row
    gyro[:, 2] = 0.0  # as on a sideways headstage
    rows_per_sample = 10
    accel = np.repeat(recording.accel_body, rows_per_sample, axis=0)
    config = _write_session(
        tmp_path,
        recording._replace(
            t_imu=np.arange(gyro.shape[0] * rows_per_sample) * 0.001,
            gyro_body=np.repeat(gyro, rows_per_sample, axis=0),
            accel_body=np.concatenate([accel[:1], accel[:-1]]),
        ),
        np.eye(3),
        imu={"sample_hold_strategy": None, "run_calibration": False},
    )

    np.testing.assert_allclose(load_session(config).t_imu, recording.t_imu, atol=1e-6)


def test_wrong_headstage_gyro_scale_is_refused_with_the_right_value(
    tmp_path: Path,
) -> None:
    """Newer headstages record 0.0153 dps per count, not 0.070."""

    config = _write_session(tmp_path, _recording(), np.eye(3), gyro_dps_per_lsb=0.0153)

    error = _calibration_error(config)

    assert error is not None
    assert "0.0153 for newer modular stacking headstages" in error
    suggested = float(error.rpartition("imu.gyro_scale_dps_per_lsb: ")[2])
    assert suggested == pytest.approx(0.0153, rel=0.05)


@pytest.mark.parametrize("mode", ["2d", "3d"])
def test_gyro_undoes_label_swaps_after_hidden_leds(tmp_path: Path, mode: str) -> None:
    """The animal turns while the LEDs are hidden, so only the gyro shows a swap."""
    recording = _recording(duration_s=60.0)
    visible = recording.t_cam % 5.0 >= 0.5
    swapped = (recording.t_cam // 5.0) % 2 == 1
    led1 = np.where(swapped[:, None], recording.led2, recording.led1)
    led2 = np.where(swapped[:, None], recording.led1, recording.led2)
    sensor_to_body = MOUNTINGS["on_its_side"]
    config = _write_session(
        tmp_path,
        recording._replace(led1=led1, led2=led2),
        sensor_to_body,
        led_visible=visible,
        imu={
            "mode": mode,
            "run_calibration": False,
            "sensor_to_body_rotation": sensor_to_body.tolist(),
        },
        led_identity={"mode": "auto", "gyro_weight": 5.0},
        state_mode="2d_full",
    )

    session = load_session(config)

    np.testing.assert_allclose(
        np.asarray(session.Z_cam_led1)[visible], recording.led1[visible], atol=1e-6
    )


@pytest.mark.parametrize("headstage_scale", [0.070, 0.0153])
@pytest.mark.parametrize(
    "imu",
    [{}, {"run_calibration": False}, {"mode": "2d"}],
    ids=["calibrated", "uncalibrated", "2d"],
)
def test_missing_gyro_scale_is_refused_with_a_rough_estimate(
    tmp_path: Path, headstage_scale: float, imu: dict[str, object]
) -> None:
    config = _write_session(
        tmp_path,
        _recording(),
        MOUNTINGS["sideways_tilted"],
        gyro_dps_per_lsb=headstage_scale,
        imu={"gyro_scale_dps_per_lsb": None, **imu},
        state_mode="2d_full",
    )

    with pytest.raises(ValueError, match="gyro_scale_dps_per_lsb is not set") as error:
        load_session(config)

    message = str(error.value)
    assert "0.070" in message
    assert "0.0153" in message
    # The estimate picks the headstage; it is not precise enough to paste.
    assert "imu.gyro_scale_dps_per_lsb: " not in message
    estimate = float(message.partition("roughly ")[2].split()[0])
    assert estimate == pytest.approx(headstage_scale, rel=0.05)


@pytest.mark.parametrize("hide_leds", [False, True], ids=["no_turns", "no_led_pairs"])
def test_missing_gyro_scale_is_refused_when_it_cannot_be_estimated(
    tmp_path: Path, hide_leds: bool
) -> None:
    recording = _recording(turning=0.0)
    config = _write_session(
        tmp_path,
        recording,
        np.eye(3),
        imu={"gyro_scale_dps_per_lsb": None},
        led_visible=np.zeros(recording.t_cam.size, bool) if hide_leds else None,
    )
    config.filter.led_distance = 0.04

    with pytest.raises(ValueError, match="gyro_scale_dps_per_lsb is not set") as error:
        load_session(config)

    message = str(error.value)
    assert "0.070" in message
    assert "0.0153" in message
    assert "nan" not in message
    assert "too little turning" in message


def test_vision_only_does_not_need_the_gyro_scale(tmp_path: Path) -> None:
    config = _write_session(
        tmp_path,
        _recording(duration_s=60.0),
        np.eye(3),
        imu={"gyro_scale_dps_per_lsb": None},
        state_mode="vision_only",
        led_identity={"mode": "auto", "gyro_weight": 0.0},
    )

    session = load_session(config)

    assert np.all(session.U_imu == 0.0)
    assert "gyro_scale_dps_per_lsb" in session.diagnostics["imu_calibration_skipped"]


def test_gyro_weighted_led_identity_needs_the_gyro_scale(tmp_path: Path) -> None:
    config = _write_session(
        tmp_path,
        _recording(duration_s=60.0),
        np.eye(3),
        imu={"gyro_scale_dps_per_lsb": None},
        state_mode="vision_only",
        led_identity={"mode": "auto", "gyro_weight": 1.0},
    )

    with pytest.raises(ValueError, match="gyro_scale_dps_per_lsb is not set"):
        load_session(config)


def test_wrong_accel_scale_is_refused(tmp_path: Path) -> None:
    """Older firmware records 1/256 g per count, 64 times the default."""

    config = _write_session(
        tmp_path, _recording(), np.eye(3), imu={"accel_scale_g_per_lsb": 1.0 / 256.0}
    )

    error = _calibration_error(config)

    assert error is not None
    suggested = float(error.rpartition("imu.accel_scale_g_per_lsb: ")[2])
    assert suggested == pytest.approx(ACCEL_G_PER_LSB, rel=0.01)


def test_headstage_on_its_side_is_refused_until_the_suggested_rotation_is_set(
    tmp_path: Path,
) -> None:
    recording = _recording()
    sensor_to_body = MOUNTINGS["on_its_side"]

    error = _calibration_error(_write_session(tmp_path, recording, sensor_to_body))

    assert error is not None
    suggested = _suggested_rotation(error)
    assert _angle_between_deg(np.asarray(suggested), sensor_to_body) < 4.0
    corrected = _write_session(
        tmp_path,
        recording,
        sensor_to_body,
        imu={"sensor_to_body_rotation": suggested},
    )
    assert _calibration_error(corrected) is None


@pytest.mark.parametrize("state_mode", ["2d_full", "2d_cam_3d_imu"])
def test_modes_with_one_gyro_axis_refuse_a_tilted_sensor(
    tmp_path: Path, state_mode: str
) -> None:
    """A single gyro axis misses part of each turn if the sensor is tilted."""
    recording = _recording()

    def error(tilt_deg: float, mode: str = state_mode, **imu: object) -> str | None:
        config = _write_session(
            tmp_path, recording, _rotation("x", tilt_deg), imu=imu, state_mode=mode
        )
        return _calibration_error(config)

    refusal = error(20.0)
    assert refusal is not None
    assert "2d_cam_6dof_imu_orientation" in refusal

    corrected = error(20.0, sensor_to_body_rotation=_suggested_rotation(refusal))
    assert corrected is None
    assert error(20.0, calibration_max_tilt_deg=30.0) is None
    assert error(20.0, mode="2d_cam_6dof_imu_orientation") is None
    assert error(10.0) is None


def test_report_gives_the_rotation_even_when_the_run_is_accepted(
    tmp_path: Path,
) -> None:
    """A sideways sensor is accepted for orientation, but should be reported."""

    sideways = _rotation("z", -95.0)
    session = load_session(_write_session(tmp_path, _recording(), sideways))

    write_session_diagnostics(session, tmp_path / "run")

    report = (tmp_path / "run" / "imu_calibration_report.txt").read_text()
    suggested = np.asarray(_suggested_rotation(report))
    assert _angle_between_deg(suggested, sideways) < 4.0


def test_reversed_turn_direction_is_refused(tmp_path: Path) -> None:
    signs = dict.fromkeys(
        ("gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"), 1.0
    )
    config = _write_session(
        tmp_path,
        _recording(),
        np.eye(3),
        imu={"axis_signs": {**signs, "gyro_z": -1.0}},
    )

    error = _calibration_error(config)

    assert error is not None
    assert "opposite" in error


def test_accel_translation_requires_the_forward_axis(tmp_path: Path) -> None:
    """A level but sideways sensor points its acceleration the wrong way."""

    recording = _recording()
    sideways = _rotation("z", -95.0)

    def error(**kwargs: object) -> str | None:
        return _calibration_error(
            _write_session(tmp_path, recording, sideways, **kwargs)
        )

    assert error() is None
    refused = error(enable_accel_translation=True)
    assert refused is not None
    assert "imu.sensor_to_body_rotation" in refused
    assert (
        error(
            enable_accel_translation=True,
            imu={"sensor_to_body_rotation": sideways.tolist()},
        )
        is None
    )


def test_heading_survives_led_loss_with_default_gravity(tmp_path: Path) -> None:
    """The default gravity must agree with y-down images.

    With gravity reversed, the orientation update turns the head upside down
    and the gyro then drives the heading the wrong way while LEDs are hidden.
    """

    recording = _recording(duration_s=60.0)
    hidden = (recording.t_cam > 30.0) & (recording.t_cam < 33.0)
    config = _write_session(tmp_path, recording, np.eye(3), led_visible=~hidden)
    session = load_session(config)
    filter_config = EKFConfig(
        **config.filter.to_ekf_kwargs(led_distance=session.led_distance)
    )

    result = extended_kalman_filter(
        filter_config,
        session.t_imu,
        session.U_imu,
        session.t_cam,
        session.Z_cam_led1,
        session.Z_cam_led2,
        session.mask_cam,
    )

    layout = get_layout(filter_config.state_mode)
    means = np.asarray(result.filtered_means)
    yaw = np.array([float(state_yaw(m, layout)) for m in means[hidden]])
    error = np.angle(np.exp(1j * (yaw - recording.heading[hidden])))
    assert np.rad2deg(np.abs(error).max()) < 10.0


def test_explicit_gravity_is_kept(tmp_path: Path) -> None:
    config = SessionConfig.model_validate(
        {
            "inputs": {
                "format": "spikegadgets_trodes",
                "imu_file": "imu.parquet",
                "position_file": "position.parquet",
            },
            "filter": {"imu_gravity_body": [0.0, 0.0, 9.7]},
        }
    )

    assert config.filter.imu_gravity_body == (0.0, 0.0, 9.7)
