"""Pydantic schemas for YAML-driven trodestrack sessions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from trodestrack.models.state_layout import get_layout

# Modes that ``trodestrack filter`` and ``smooth`` can run
SessionStateMode = Literal[
    "vision_only",
    "2d_full",
    "2d_cam_3d_imu",
    "2d_cam_6dof_imu_orientation",
]
SESSION_STATE_MODES: tuple[str, ...] = get_args(SessionStateMode)


class InputsConfig(BaseModel):
    """Input file locations and format selection."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["prepared_arrays", "spikegadgets_trodes"] = "prepared_arrays"

    # Existing prepared-array workflow.
    imu_timestamps: Path | None = None
    imu_measurements: Path | None = None
    camera_timestamps: Path | None = None
    led1_positions: Path | None = None
    led2_positions: Path | None = None
    camera_mask: Path | None = None

    # Real-data parquet workflow.
    imu_file: Path | None = None
    position_file: Path | None = None

    @model_validator(mode="after")
    def _validate_required_paths(self) -> InputsConfig:
        if self.format == "prepared_arrays":
            missing = [
                name
                for name in (
                    "imu_timestamps",
                    "imu_measurements",
                    "camera_timestamps",
                    "led1_positions",
                )
                if getattr(self, name) is None
            ]
        else:
            missing = [
                name
                for name in ("imu_file", "position_file")
                if getattr(self, name) is None
            ]
        if missing:
            raise ValueError(
                f"inputs.format={self.format!r} is missing required path(s): "
                f"{', '.join(missing)}."
            )
        return self


_CANONICAL_IMU_AXES = (
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "accel_x",
    "accel_y",
    "accel_z",
)


class IMUConfig(BaseModel):
    """IMU preprocessing controls for real-data sessions."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["2d", "3d"] = "3d"
    # Which rows of the sample-and-held recording count as new samples: those where any
    # gyro axis changed, where any axis changed, where gyro z changed, or all of them.
    # Trodes headstages update the gyro and the accelerometer at different moments, so
    # any_axis_change yields two rows per sample. gyro_z_change misses samples whose
    # gyro z happens to repeat, above all on a sideways sensor.
    sample_hold_strategy: Literal[
        "any_gyro_change", "any_axis_change", "gyro_z_change", "none"
    ] = "any_gyro_change"
    time_offset_s: float = 0.0

    # Sensor scales must be strictly positive. Negative scale would
    # silently mirror the trajectory while ``axis_signs`` still
    # appears to read +1; the documented way to flip an axis is
    # ``axis_signs``.
    #
    # The gyro scale depends on the headstage: 0.070 on the older 128-channel,
    # HH256, and Neuropixels headstages, 0.0153 on the newer modular stacking
    # headstages. It has no default because a wrong value cannot always be
    # detected from the recording; sessions that use the gyro must set it.
    # Older firmware records acceleration at 1/256 g per count.
    gyro_scale_dps_per_lsb: float | None = Field(default=None, gt=0.0)
    accel_scale_g_per_lsb: float = Field(default=0.000061, gt=0.0)
    gravity_mps2: float = Field(default=9.80665, gt=0.0)

    axis_map: dict[str, str] = Field(
        default_factory=lambda: {
            "gyro_x": "Headstage_GyroX",
            "gyro_y": "Headstage_GyroY",
            "gyro_z": "Headstage_GyroZ",
            "accel_x": "Headstage_AccelX",
            "accel_y": "Headstage_AccelY",
            "accel_z": "Headstage_AccelZ",
        }
    )
    axis_signs: dict[str, float] = Field(
        default_factory=lambda: {
            "gyro_x": 1.0,
            "gyro_y": 1.0,
            "gyro_z": 1.0,
            "accel_x": 1.0,
            "accel_y": 1.0,
            "accel_z": 1.0,
        }
    )
    # Rows of the 3x3 rotation from sensor axes (after ``axis_map`` and
    # ``axis_signs``) to the body frame: x from LED1 to LED2, z into the floor
    # for Trodes images, whose y-axis points down. Applied to both sensors.
    sensor_to_body_rotation: (
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ]
        | None
    ) = None

    run_calibration: bool = True
    require_calibration_for_fusion: bool = True
    calibration_min_yaw_correlation: float = 0.1
    calibration_max_horizontal_gravity_mps2: float = 1.0
    calibration_min_accel_axis_correlation_for_translation: float = 0.3
    # Largest accepted factor between configured and estimated sensor scales.
    # Estimates vary by up to 1.2x between sessions; wrong headstage scales
    # differ by 4x or more.
    calibration_max_scale_factor: float = Field(default=1.5, gt=1.0)
    # Largest accepted delay between gyro and LED turns. Estimates for recorded
    # sessions vary by up to 0.05 s; at 0.1 s the heading error is several times larger.
    calibration_max_lag_s: float = Field(default=0.1, gt=0.0)
    # Largest accepted tilt of the sensor; ``SessionConfig`` fills in the default.
    calibration_max_tilt_deg: float | None = Field(default=None, gt=0.0, le=180.0)
    calibration_max_forward_offset_deg_for_translation: float = Field(
        default=20.0, gt=0.0, le=180.0
    )

    @field_validator("sensor_to_body_rotation")
    @classmethod
    def _validate_rotation(
        cls, value: tuple[tuple[float, ...], ...] | None
    ) -> tuple[tuple[float, ...], ...] | None:
        if value is None:
            return value
        matrix = np.asarray(value, dtype=float)
        is_orthonormal = np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-3)
        if not is_orthonormal or np.linalg.det(matrix) < 0.0:
            raise ValueError(
                "imu.sensor_to_body_rotation must be a rotation matrix: "
                "orthonormal rows and determinant +1 (a mirror image has -1)."
            )
        return value

    @model_validator(mode="after")
    def _validate_axis_keys(self) -> IMUConfig:
        # ``_convert_imu_to_si`` indexes ``axis_map`` with the
        # canonical six keys directly; a partial map (e.g. only
        # ``gyro_z``) used to fail deep in the loader with a raw
        # ``KeyError: 'gyro_x'`` and surface as ``Unexpected
        # error`` via the friendly_cli_errors decorator. Reject at
        # schema time so the user gets a clean Pydantic message.
        # ``axis_signs`` is queried with ``.get(name, 1.0)`` so a
        # partial map there silently defaults to +1 — also reject so
        # users are explicit about every axis.
        for field_name in ("axis_map", "axis_signs"):
            mapping = getattr(self, field_name)
            missing = [name for name in _CANONICAL_IMU_AXES if name not in mapping]
            extra = [name for name in mapping if name not in _CANONICAL_IMU_AXES]
            if missing or extra:
                detail = []
                if missing:
                    detail.append(f"missing keys: {', '.join(missing)}")
                if extra:
                    detail.append(f"unknown keys: {', '.join(extra)}")
                raise ValueError(
                    f"imu.{field_name} must contain exactly the six canonical "
                    f"axis names ({', '.join(_CANONICAL_IMU_AXES)}); "
                    f"got {' and '.join(detail)}."
                )

        # ``axis_signs`` values are multiplied directly into IMU
        # channels by ``_convert_imu_to_si``. The field name and
        # documented intent restrict it to a sign flip (-1 or +1);
        # arbitrary floats silently rescale or zero out a channel
        # (probe: ``gyro_z: 0.0`` deletes yaw rate, ``accel_z: 2.0``
        # doubles the apparent gravity). Use ``axis_map`` to point
        # at a different column or scale upstream — not ``axis_signs``.
        bad_signs = {
            name: value
            for name, value in self.axis_signs.items()
            if value not in (-1.0, 1.0)
        }
        if bad_signs:
            detail = ", ".join(f"{name}={value!r}" for name, value in bad_signs.items())
            raise ValueError(
                "imu.axis_signs values must be -1.0 or 1.0 (the field is a "
                "sign flip, not a scale factor); use imu.gyro_scale_dps_per_lsb "
                f"or imu.accel_scale_g_per_lsb for scale changes. Got {detail}."
            )

        return self


class CameraConfig(BaseModel):
    """Camera/LED preprocessing controls for real-data sessions."""

    model_config = ConfigDict(extra="forbid")

    # ``meters_per_pixel`` scales LED pixel coordinates into world
    # meters. Zero collapses every frame onto the origin and
    # negative values silently mirror the trajectory while
    # preserving positive LED spacing — both produce plausible-
    # looking but wrong fused output.
    meters_per_pixel: float = Field(default=0.0022, gt=0.0)
    time_offset_s: float = 0.0
    led1_x_column: str = "xloc"
    led1_y_column: str = "yloc"
    led2_x_column: str = "xloc2"
    led2_y_column: str = "yloc2"
    confidence_led1_column: str | None = Field(default=None, min_length=1)
    confidence_led2_column: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_confidence_columns(self) -> CameraConfig:
        # ``_load_leds`` only builds ``conf_cam`` when both LED
        # confidence columns are configured; setting just one used
        # to silently drop the column with no warning, so a user
        # who set ``confidence_led1_column: led1_likelihood`` got
        # ``session.conf_cam = None`` and the EKF ran without any
        # confidence weighting. Require both or neither so partial
        # config fails loudly at schema time.
        cols = (self.confidence_led1_column, self.confidence_led2_column)
        if any(c is not None for c in cols) and not all(c is not None for c in cols):
            raise ValueError(
                "camera.confidence_led1_column and confidence_led2_column "
                "must both be set or both be None; partial confidence "
                "configuration is silently ignored by the loader. Got "
                f"led1={self.confidence_led1_column!r}, "
                f"led2={self.confidence_led2_column!r}."
            )
        return self


class FilterConfig(BaseModel):
    """Subset of EKFConfig exposed in YAML."""

    model_config = ConfigDict(extra="forbid")

    state_mode: SessionStateMode = "2d_cam_6dof_imu_orientation"
    led_distance: float | None = None
    use_heading_measurement: bool | None = None
    process_noise_pos: float | None = None
    process_noise_vel: float | None = None
    process_noise_heading: float | None = None
    process_noise_gyro_bias: float | None = None
    process_noise_accel_bias: float | None = None
    measurement_noise_pos: float | None = None
    measurement_noise_heading: float | None = None
    imu_gyro_noise_density: float | None = None
    imu_accel_noise_density: float | None = None
    imu_gravity_body: tuple[float, float, float] | None = None
    damping_coeff: float | None = None
    use_mahalanobis_gating: bool | None = None
    enable_experimental_accel_translation: bool | None = None
    use_gravity_orientation_update: bool | None = None
    gravity_orientation_measurement_noise: float | None = None
    gravity_accel_magnitude_tolerance_m_s2: float | None = None
    gravity_gyro_norm_threshold_rad_s: float | None = None
    enable_zupt: bool | None = None
    zupt_velocity_threshold: float | None = None
    zupt_measurement_noise: float | None = None
    zupt_gyro_threshold_rad_s: float | None = None
    zupt_accel_threshold_m_s2: float | None = None
    zupt_camera_stationary_window_frames: int | None = None
    zupt_visual_context_hold_frames: int | None = None

    def to_ekf_kwargs(self, *, led_distance: float | None = None) -> dict[str, object]:
        """Return keyword arguments suitable for EKFConfig."""

        data = self.model_dump(exclude_none=True)
        if self.state_mode == "vision_only" and self.use_mahalanobis_gating is None:
            data["use_mahalanobis_gating"] = False
        # ``FilterCoreConfig`` raises on vision_only + enable_zupt=True
        # (ZUPT requires IMU stationarity detection that vision_only
        # does not consume). Auto-disable when the YAML caller left it
        # unset so the YAML interface stays usable, mirroring the
        # ``use_mahalanobis_gating`` auto-disable above. An explicit
        # ``enable_zupt: true`` under ``state_mode: vision_only`` still
        # surfaces the ValueError from FilterCoreConfig.
        if self.state_mode == "vision_only" and self.enable_zupt is None:
            data["enable_zupt"] = False
        data["led_distance"] = (
            self.led_distance if self.led_distance is not None else led_distance
        )
        return data


class OutputsConfig(BaseModel):
    """Output directory and config-run validation controls."""

    model_config = ConfigDict(extra="forbid")

    output_dir: Path = Path("trodestrack_run")
    write_diagnostics: bool = True
    run_safety_checks: bool = True
    # Safety thresholds gate physically implausible fused output.
    # Non-positive thresholds either accept anything (rendering the
    # check meaningless) or reject everything (blocking valid runs);
    # both indicate a config bug.
    safety_envelope_multiplier: float = Field(default=3.0, gt=0.0)
    safety_extra_range_m: float = Field(default=0.5, ge=0.0)
    safety_max_speed_mps: float = Field(default=3.0, gt=0.0)
    safety_max_position_deviation_m: float = Field(default=0.5, gt=0.0)
    safety_p95_position_deviation_m: float = Field(default=0.25, gt=0.0)
    # Minimum dual-LED frame count required to estimate the camera
    # midpoint envelope. Sessions with fewer dual-LED frames cannot
    # produce a meaningful camera-range bound for the
    # ``safety_envelope_multiplier`` gate; fail fast rather than
    # passing on a near-zero envelope.
    safety_min_dual_led_frames: int = Field(default=20, ge=1)


class LedIdentityConfig(BaseModel):
    """Persistent LED identity correction controls."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "auto"] = "none"
    initial_state: Literal["auto", "original", "swapped"] = "auto"
    transition_penalty: float = Field(default=2.0, ge=0.0)
    # Cost per second of labels departing from the session's convention (the
    # tracker's labels, or their reverse for ``initial_state: swapped``). At 0,
    # one wrong decision can relabel the rest of a session.
    swap_cost_per_s: float = Field(default=0.3, ge=0.0)
    gyro_weight: float = Field(default=0.0, ge=0.0)
    max_speed_mps: float = Field(default=3.0, gt=0.0)


SourceType = Literal["beam", "zone", "rfid"]
SOURCE_TYPES: tuple[str, ...] = get_args(SourceType)


@dataclass(frozen=True)
class EventLocationSource:
    """Resolved geometry the EKF event-update model consumes per source.

    Every TTL event source (beam break, zone trigger, RFID reader) collapses to
    a 2D point measurement at ``anchor`` with anisotropic 2x2 covariance.
    Per-source-type distinctions (geometry math, default edge) live in the
    spec classes; the model is unaware of the original source type.
    """

    source_id: int
    anchor: np.ndarray  # (2,) world meters
    covariance: np.ndarray  # (2, 2) world-frame measurement covariance, PSD
    label: str | None = None
    source_type: SourceType = "beam"

    def __post_init__(self) -> None:
        if self.source_type not in SOURCE_TYPES:
            raise ValueError(
                "EventLocationSource.source_type must be one of "
                f"{SOURCE_TYPES}; got {self.source_type!r}."
            )

        anchor = np.asarray(self.anchor, dtype=float)
        if anchor.shape != (2,):
            raise ValueError(
                f"EventLocationSource.anchor must have shape (2,); got {anchor.shape}."
            )
        if not np.all(np.isfinite(anchor)):
            raise ValueError(
                f"EventLocationSource.anchor must be finite; got {anchor.tolist()}."
            )
        object.__setattr__(self, "anchor", anchor)

        cov = np.asarray(self.covariance, dtype=float)
        if cov.shape != (2, 2):
            raise ValueError(
                f"EventLocationSource.covariance must have shape (2, 2); "
                f"got {cov.shape}."
            )
        if not np.all(np.isfinite(cov)):
            raise ValueError("EventLocationSource.covariance must be finite.")
        if not np.allclose(cov, cov.T, atol=1e-10):
            raise ValueError(
                "EventLocationSource.covariance must be symmetric; "
                f"max asymmetry={float(np.max(np.abs(cov - cov.T))):.2e}."
            )
        eigs = np.linalg.eigvalsh(cov)
        if eigs.min() < -1e-10:
            raise ValueError(
                f"EventLocationSource.covariance must be PSD; min eigenvalue="
                f"{float(eigs.min()):.2e}."
            )
        object.__setattr__(self, "covariance", cov)


def _isotropic_event_source(
    *,
    source_id: int,
    center: tuple[float, float],
    sigma: float,
    label: str | None,
    source_type: SourceType,
) -> EventLocationSource:
    return EventLocationSource(
        source_id=source_id,
        anchor=np.asarray(center, dtype=float),
        covariance=(sigma**2) * np.eye(2, dtype=float),
        label=label,
        source_type=source_type,
    )


class BeamSpec(BaseModel):
    """A beam-break source.

    Computes anchor (midpoint of emitter/receiver) and an anisotropic
    covariance aligned with the beam: ``σ_perp`` perpendicular to the beam
    (default the IR beam-width scale) and ``σ_along = max(σ_perp, L/√12)``
    along the beam, where ``L`` is the emitter-receiver distance. Short beams
    collapse to an isotropic point fix; long beams become weakly along-beam
    constraints.
    """

    model_config = ConfigDict(extra="forbid")

    id: int
    emitter: tuple[float, float]
    receiver: tuple[float, float]
    sigma_perp_m: float = Field(default=0.005, gt=0.0)
    active_edge: Literal["rise", "fall"] = "fall"
    label: str | None = None

    def to_event_source(self) -> EventLocationSource:
        emitter = np.asarray(self.emitter, dtype=float)
        receiver = np.asarray(self.receiver, dtype=float)
        anchor = 0.5 * (emitter + receiver)
        delta = receiver - emitter
        beam_length = float(np.linalg.norm(delta))

        sigma_along = max(self.sigma_perp_m, beam_length / np.sqrt(12.0))

        # Beam tangent (along) and normal (perp) unit vectors. Use a
        # safe default for the degenerate L=0 case (any orthonormal basis
        # is fine; the resulting R is isotropic).
        tangent = delta / beam_length if beam_length > 0.0 else np.array([1.0, 0.0])
        normal = np.array([-tangent[1], tangent[0]])

        # Rotation matrix mapping event-local axes (perp, along) to world.
        rot = np.column_stack([normal, tangent])
        diag = np.diag([self.sigma_perp_m**2, sigma_along**2])
        covariance = rot @ diag @ rot.T

        return EventLocationSource(
            source_id=self.id,
            anchor=anchor,
            covariance=covariance,
            label=self.label,
            source_type="beam",
        )


class ZoneTriggerSpec(BaseModel):
    """A point-trigger source (nose poke, lever press, gate)."""

    model_config = ConfigDict(extra="forbid")

    id: int
    center: tuple[float, float]
    sigma_m: float = Field(default=0.02, gt=0.0)
    active_edge: Literal["rise", "fall"] = "rise"
    label: str | None = None

    def to_event_source(self) -> EventLocationSource:
        return _isotropic_event_source(
            source_id=self.id,
            center=self.center,
            sigma=self.sigma_m,
            label=self.label,
            source_type="zone",
        )


class RFIDReaderSpec(BaseModel):
    """An RFID reader source.

    ``effective_radius_m`` is the detection range. The reader fires when the tag
    enters or leaves that range, so the tag is then on a ring of this radius. The
    position variance over such a ring is ``r²/2`` per axis, so ``σ = r/√2``.
    """

    model_config = ConfigDict(extra="forbid")

    id: int
    center: tuple[float, float]
    effective_radius_m: float = Field(default=0.05, gt=0.0)
    active_edge: Literal["rise", "fall"] = "rise"
    label: str | None = None

    def to_event_source(self) -> EventLocationSource:
        sigma = self.effective_radius_m / np.sqrt(2.0)
        return _isotropic_event_source(
            source_id=self.id,
            center=self.center,
            sigma=sigma,
            label=self.label,
            source_type="rfid",
        )


class TTLEventsConfig(BaseModel):
    """Configuration block for TTL event sensors (beam / zone / RFID).

    Sources of all three types share an events parquet whose rows are
    ``(time, source_id, edge)``. ``source_id`` must be unique across the
    configured beam, zone-trigger, and RFID-reader lists.
    """

    model_config = ConfigDict(extra="forbid")

    events_file: Path
    beams: list[BeamSpec] = Field(default_factory=list)
    zone_triggers: list[ZoneTriggerSpec] = Field(default_factory=list)
    rfid_readers: list[RFIDReaderSpec] = Field(default_factory=list)
    max_events_per_frame: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> TTLEventsConfig:
        seen: dict[int, str] = {}
        for kind, specs in (
            ("beams", self.beams),
            ("zone_triggers", self.zone_triggers),
            ("rfid_readers", self.rfid_readers),
        ):
            for spec in specs:
                if spec.id in seen:
                    raise ValueError(
                        "ttl_events source ids must be unique across beams, "
                        f"zone_triggers, and rfid_readers; id={spec.id} appears "
                        f"in both {seen[spec.id]} and {kind}."
                    )
                seen[spec.id] = kind
        return self


class SessionConfig(BaseModel):
    """Top-level YAML config for one trodestrack run."""

    model_config = ConfigDict(extra="forbid")

    inputs: InputsConfig
    imu: IMUConfig = Field(default_factory=IMUConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)
    led_identity: LedIdentityConfig = Field(default_factory=LedIdentityConfig)
    ttl_events: TTLEventsConfig | None = None

    @model_validator(mode="after")
    def _default_max_tilt(self) -> SessionConfig:
        # A mode with one gyro axis misses 1 - cos(tilt) of each turn, 3% at 15 degrees
        if self.imu.calibration_max_tilt_deg is None:
            knows_tilt = get_layout(self.filter.state_mode).has_quaternion_orientation
            self.imu = self.imu.model_copy(
                update={"calibration_max_tilt_deg": 60.0 if knows_tilt else 15.0}
            )
        return self

    @model_validator(mode="after")
    def _default_trodes_gravity(self) -> SessionConfig:
        # Trodes images have y pointing down, so a right-handed camera frame
        # has z pointing into the floor and a resting accelerometer reads -g.
        if (
            self.inputs.format == "spikegadgets_trodes"
            and self.filter.imu_gravity_body is None
        ):
            self.filter = self.filter.model_copy(
                update={"imu_gravity_body": (0.0, 0.0, -self.imu.gravity_mps2)}
            )
        return self


def load_session_config(path: str | Path) -> SessionConfig:
    """Load a YAML session config, resolving relative paths from the config file."""

    config_path = Path(path)
    with config_path.open("r") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping.")
    config = SessionConfig.model_validate(raw)
    return _resolve_paths(config, base_dir=config_path.parent)


def _resolve_paths(config: SessionConfig, *, base_dir: Path) -> SessionConfig:
    def resolve(path: Path | None) -> Path | None:
        if path is None or path.is_absolute():
            return path
        return base_dir / path

    inputs = config.inputs.model_copy(
        update={
            name: resolve(getattr(config.inputs, name))
            for name in (
                "imu_timestamps",
                "imu_measurements",
                "camera_timestamps",
                "led1_positions",
                "led2_positions",
                "camera_mask",
                "imu_file",
                "position_file",
            )
        }
    )
    outputs = config.outputs.model_copy(
        update={"output_dir": resolve(config.outputs.output_dir)}
    )
    update_fields: dict[str, object] = {"inputs": inputs, "outputs": outputs}
    if config.ttl_events is not None:
        update_fields["ttl_events"] = config.ttl_events.model_copy(
            update={"events_file": resolve(config.ttl_events.events_file)}
        )
    return config.model_copy(update=update_fields)
