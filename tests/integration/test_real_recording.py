"""Heading through hidden LEDs on two minutes of a real SpikeGadgets recording."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
import yaml

from trodestrack.config import load_session_config
from trodestrack.io.session import PreparedSession, load_session
from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import state_yaw
from trodestrack.models.state_layout import get_layout
from trodestrack.runtime.offline import rts_smoother

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDING = REPO_ROOT / "data" / "arthur20220324_slice.npz"

pytestmark = pytest.mark.skipif(
    not RECORDING.exists(), reason=f"{RECORDING.name} is not available"
)


class HiddenLedSession(NamedTuple):
    directory: Path
    led_heading: np.ndarray
    is_scored: np.ndarray


@pytest.fixture(scope="module")
def hidden_led_session(tmp_path_factory) -> HiddenLedSession:
    """Write the recording as loader inputs, hiding both LEDs 5 s in every 10."""

    directory = tmp_path_factory.mktemp("real_recording")
    recording = np.load(RECORDING)
    t_imu = recording["t_imu_us"] * 1e-6
    t_cam = recording["t_cam_us"] * 1e-6
    leds = recording["leds_px"].astype(float)

    columns = {"time": t_imu}
    for i, axis in enumerate("XYZ"):
        columns[f"Headstage_Accel{axis}"] = recording["accel_lsb"][:, i]
        columns[f"Headstage_Gyro{axis}"] = recording["gyro_lsb"][:, i]
    pd.DataFrame(columns).to_parquet(directory / "imu.parquet")

    hidden = (t_cam % 10.0) >= 5.0
    visible_leds = np.where(hidden[:, None], np.nan, leds)
    pd.DataFrame(visible_leds, columns=["xloc", "yloc", "xloc2", "yloc2"]).assign(
        time=t_cam
    ).to_parquet(directory / "position.parquet")

    separation = leds[:, 2:] - leds[:, :2]
    spacing = np.linalg.norm(separation, axis=1)
    plausible = np.abs(spacing / np.median(spacing) - 1.0) < 0.3
    return HiddenLedSession(
        directory=directory,
        led_heading=np.arctan2(separation[:, 1], separation[:, 0]),
        is_scored=hidden & plausible,
    )


def _load(session: HiddenLedSession, **sections: dict[str, object]) -> PreparedSession:
    """Load with the shipped example's settings, overridden per section."""

    example = REPO_ROOT / "examples" / "session_spikegadgets_trodes.yaml"
    config = yaml.safe_load(example.read_text())
    config["inputs"].update(imu_file="imu.parquet", position_file="position.parquet")
    for section, values in sections.items():
        config[section] = {**config[section], **values}
    path = session.directory / "session.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_session(load_session_config(path))


def _smoothed_heading_error_deg(
    prepared: PreparedSession, session: HiddenLedSession
) -> float:
    config = EKFConfig(
        **prepared.config.filter.to_ekf_kwargs(led_distance=prepared.led_distance)
    )
    inputs = (config, prepared.t_imu, prepared.U_imu, prepared.t_cam)
    filtered = extended_kalman_filter(
        *inputs, prepared.Z_cam_led1, prepared.Z_cam_led2, prepared.mask_cam
    )
    smoothed = rts_smoother(filtered, *inputs, mask_cam=prepared.mask_cam)

    layout = get_layout(config.state_mode)
    yaw = np.array(
        [float(state_yaw(mean, layout)) for mean in np.asarray(smoothed.smoothed_means)]
    )
    error = np.angle(np.exp(1j * (yaw - session.led_heading)))[session.is_scored]
    return float(np.rad2deg(np.median(np.abs(error))))


def test_shipped_example_accepts_the_recording(hidden_led_session) -> None:
    prepared = _load(hidden_led_session)

    assert "imu_calibration_error" not in prepared.diagnostics
    assert prepared.diagnostics["imu_mounting"].gyro_scale_ratio == pytest.approx(
        1.0, abs=0.2
    )


def test_imu_carries_heading_better_than_the_camera_alone(hidden_led_session) -> None:
    fused = _load(hidden_led_session)
    vision = _load(
        hidden_led_session,
        filter={
            "state_mode": "vision_only",
            "enable_experimental_accel_translation": False,
        },
    )

    fused_error = _smoothed_heading_error_deg(fused, hidden_led_session)
    vision_error = _smoothed_heading_error_deg(vision, hidden_led_session)

    print(f"fused {fused_error:.2f} deg, vision only {vision_error:.2f} deg")
    assert fused_error < 10.0
    assert fused_error < 0.8 * vision_error


def test_auto_led_identity_keeps_the_recorded_labels(hidden_led_session) -> None:
    prepared = _load(hidden_led_session, led_identity={"mode": "auto"})

    assert prepared.diagnostics["led_identity"]["fraction_swapped"] < 0.02
