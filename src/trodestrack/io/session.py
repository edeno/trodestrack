"""Config-driven session loading, diagnostics, and safety checks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from trodestrack.config.schemas import EventLocationSource, IMUConfig, SessionConfig
from trodestrack.io.led_identity import resolve_led_identity
from trodestrack.io.ttl_events import (
    EDGE_NAME_TO_INT,
    load_ttl_events,
    per_frame_event_indices,
)
from trodestrack.models.ekf import EKFConfig, EKFResult, extended_kalman_filter
from trodestrack.models.state_layout import get_layout
from trodestrack.qa.imu_calibration import (
    ImuCalibrationReport,
    finite_dual_led_mask,
    format_imu_calibration_report,
    run_imu_calibration_diagnostics,
)
from trodestrack.qa.imu_mounting import (
    ImuMountingEstimate,
    estimate_imu_mounting,
    format_imu_mounting_estimate,
)

DEG_TO_RAD = np.pi / 180.0
# Below this correlation of gyro and LED turns, the best lag is mostly noise.
_MIN_CORRELATION_FOR_LAG = 0.4
_KNOWN_GYRO_SCALES = (
    "0.070 for older 128-channel, HH256, and Neuropixels headstages, 0.0153 for "
    "newer modular stacking headstages"
)


@dataclass(frozen=True)
class EventChannel:
    """Resolved TTL-event channel data for a session.

    Either all fields are present (TTL events configured and loaded)
    or this object is None entirely. Replaces four parallel Optional
    fields on PreparedSession that had to move together.
    """

    sources: tuple[EventLocationSource, ...]
    anchors: np.ndarray  # (n_sources, 2)
    covariances: np.ndarray  # (n_sources, 2, 2)
    indices_per_frame: np.ndarray  # (n_cam, max_events_per_frame), int32, -1 padded
    delays_per_frame: np.ndarray  # (n_cam, max_events_per_frame), s from event to frame

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError(
                "EventChannel with empty sources should be represented as None instead."
            )
        n_sources = len(self.sources)
        if self.anchors.shape != (n_sources, 2):
            raise ValueError(
                f"anchors shape {self.anchors.shape} mismatched with "
                f"len(sources)={n_sources}; expected ({n_sources}, 2)."
            )
        if self.covariances.shape != (n_sources, 2, 2):
            raise ValueError(
                f"covariances shape {self.covariances.shape}; expected "
                f"({n_sources}, 2, 2)."
            )


@dataclass(frozen=True)
class PreparedSession:
    """Filter-ready session arrays and diagnostics."""

    t_imu: np.ndarray
    U_imu: np.ndarray
    t_cam: np.ndarray
    Z_cam_led1: np.ndarray
    Z_cam_led2: np.ndarray
    mask_cam: np.ndarray
    conf_cam: np.ndarray | None
    led_distance: float | None
    diagnostics: dict[str, object]
    config: SessionConfig
    gyro_z_for_led_identity: np.ndarray | None = None
    U_imu_for_calibration: np.ndarray | None = None
    events: EventChannel | None = None
    # Input-file time subtracted from ``t_imu`` and ``t_cam``, before the configured
    # ``time_offset_s`` is added
    time_origin_s: float = 0.0

    @property
    def source_format(self) -> str:
        """Configured input format for this prepared session."""

        return self.config.inputs.format


@dataclass(frozen=True)
class SafetyReport:
    """Real-data plausibility summary for fused vs vision-only outputs."""

    passed: bool
    message: str
    camera_range_m: tuple[float, float]
    fused_range_m: tuple[float, float]
    max_fused_speed_mps: float
    max_vision_position_deviation_m: float
    p95_vision_position_deviation_m: float
    vision_loglik: float
    fused_loglik: float
    dual_led_frame_count: int = 0
    deviation_frame_count: int = 0


def load_session(config: SessionConfig) -> PreparedSession:
    """Load a YAML-configured session into filter-ready arrays."""

    if config.inputs.format == "prepared_arrays":
        session = _load_prepared_arrays(config)
    else:
        session = _load_spikegadgets_trodes(config)

    session = _apply_led_identity_correction(session)
    session = _add_imu_calibration_diagnostics(session)
    return _attach_ttl_events(session)


def write_session_diagnostics(
    session: PreparedSession,
    output_dir: Path,
    safety_report: SafetyReport | None = None,
) -> None:
    """Write loader/calibration/LED-identity diagnostics to the run directory."""

    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_raw = dict(session.diagnostics)
    swapped = diagnostics_raw.pop("led_identity_swapped", None)
    if safety_report is not None:
        diagnostics_raw["safety_check"] = safety_report
    diagnostics = _json_ready(diagnostics_raw)
    with (output_dir / "session_diagnostics.json").open("w") as f:
        json.dump(diagnostics, f, indent=2, sort_keys=True)

    calibration = session.diagnostics.get("imu_calibration")
    if isinstance(calibration, ImuCalibrationReport):
        report_text = format_imu_calibration_report(calibration) + "\n"
        clock_check = session.diagnostics.get("imu_clock_check")
        if clock_check is not None:
            report_text += f"\n{clock_check}\n"
        mounting = session.diagnostics.get("imu_mounting")
        if isinstance(mounting, ImuMountingEstimate):
            report_text += (
                f"\n{format_imu_mounting_estimate(mounting)}\n"
                "To align the IMU with gravity and the LEDs:\n"
                f"{_rotation_advice(mounting, session.config)}\n"
            )
        (output_dir / "imu_calibration_report.txt").write_text(report_text)
        with (output_dir / "imu_calibration_report.json").open("w") as f:
            json.dump(_json_ready(calibration), f, indent=2, sort_keys=True)

    led_diag = session.diagnostics.get("led_identity")
    if isinstance(led_diag, dict):
        with (output_dir / "led_identity_diagnostics.json").open("w") as f:
            json.dump(_json_ready(led_diag), f, indent=2, sort_keys=True)
    if swapped is not None:
        np.save(
            output_dir / "led_identity_swapped.npy", np.asarray(swapped, dtype=bool)
        )


def run_real_data_safety_check(
    session: PreparedSession,
    ekf_config: EKFConfig,
    filter_result: EKFResult,
) -> SafetyReport:
    """Compare fused real-data output against the camera/vision-only envelope."""

    config = session.config.outputs
    if (
        session.source_format != "spikegadgets_trodes"
        or not config.run_safety_checks
        or ekf_config.state_mode == "vision_only"
    ):
        marginal_loglik = float(np.asarray(filter_result.marginal_loglik))
        return SafetyReport(
            passed=True,
            message="disabled",
            camera_range_m=(0.0, 0.0),
            fused_range_m=(0.0, 0.0),
            max_fused_speed_mps=0.0,
            max_vision_position_deviation_m=0.0,
            p95_vision_position_deviation_m=0.0,
            vision_loglik=float("nan"),
            fused_loglik=marginal_loglik,
        )

    layout = get_layout(ekf_config.state_mode)
    means = np.asarray(filter_result.filtered_means)
    pos = means[:, list(layout.pos_idx)]

    # Dual-LED frames are needed only to estimate the camera midpoint
    # envelope (LED midpoint requires both LEDs). The fused-vs-vision
    # deviation gate, by contrast, must consider every frame the EKF
    # actually consumed — both EKFs see single-LED frames via the
    # OR'd ``mask_cam``, so excluding them used to let "mostly
    # single-LED" sessions silently bypass the deviation check while
    # the fused trajectory drifted.
    cam_mid = 0.5 * (session.Z_cam_led1 + session.Z_cam_led2)
    dual_valid = session.mask_cam & np.isfinite(cam_mid).all(axis=1)
    dual_led_frame_count = int(dual_valid.sum())
    if dual_led_frame_count < config.safety_min_dual_led_frames:
        raise ValueError(
            "Safety check requires at least "
            f"{config.safety_min_dual_led_frames} finite dual-LED frame(s) "
            f"to estimate the camera envelope; got {dual_led_frame_count}. "
            "Lower outputs.safety_min_dual_led_frames or use "
            "state_mode: vision_only if dual-LED coverage is too sparse."
        )
    camera_range = tuple(float(x) for x in np.ptp(cam_mid[dual_valid], axis=0))
    fused_range = tuple(float(x) for x in np.ptp(pos, axis=0))

    vision_config = replace(
        ekf_config,
        state_mode="vision_only",
        use_mahalanobis_gating=False,
        enable_zupt=False,
    )
    dummy_imu = np.zeros((session.t_imu.shape[0], 3))
    vision = extended_kalman_filter(
        vision_config,
        session.t_imu,
        dummy_imu,
        session.t_cam,
        session.Z_cam_led1,
        session.Z_cam_led2,
        session.mask_cam,
        conf_cam=session.conf_cam,
    )
    vision_layout = get_layout(vision_config.state_mode)
    vision_pos = np.asarray(vision.filtered_means)[:, list(vision_layout.pos_idx)]
    finite_deviation = (
        session.mask_cam
        & np.isfinite(pos).all(axis=1)
        & np.isfinite(vision_pos).all(axis=1)
    )
    deviation_frame_count = int(finite_deviation.sum())
    if deviation_frame_count == 0:
        raise ValueError(
            "Safety check requires at least one finite fused/vision position pair."
        )
    position_deviation = np.linalg.norm(
        pos[finite_deviation] - vision_pos[finite_deviation], axis=1
    )
    max_position_deviation = float(np.nanmax(position_deviation))
    p95_position_deviation = float(np.nanpercentile(position_deviation, 95))

    dt = np.diff(session.t_cam)
    vel = np.diff(pos, axis=0) / np.maximum(dt[:, None], 1e-6)
    max_speed = float(np.nanmax(np.linalg.norm(vel, axis=1))) if vel.size else 0.0

    allowed = np.asarray(camera_range) * config.safety_envelope_multiplier
    allowed = allowed + config.safety_extra_range_m
    passed = bool(
        np.all(np.asarray(fused_range) <= allowed)
        and max_speed <= config.safety_max_speed_mps
        and max_position_deviation <= config.safety_max_position_deviation_m
        and p95_position_deviation <= config.safety_p95_position_deviation_m
    )
    message = "passed"
    if not passed:
        message = (
            "IMU-fused trajectory is physically implausible relative to the "
            "camera midpoint envelope or vision-only baseline. Use "
            "state_mode: vision_only or fix IMU scale/axis/time-offset "
            "calibration before trusting fused output."
        )
    return SafetyReport(
        passed=passed,
        message=message,
        camera_range_m=camera_range,
        fused_range_m=fused_range,
        max_fused_speed_mps=max_speed,
        max_vision_position_deviation_m=max_position_deviation,
        p95_vision_position_deviation_m=p95_position_deviation,
        vision_loglik=float(np.asarray(vision.marginal_loglik)),
        fused_loglik=float(np.asarray(filter_result.marginal_loglik)),
        dual_led_frame_count=dual_led_frame_count,
        deviation_frame_count=deviation_frame_count,
    )


def _load_prepared_arrays(config: SessionConfig) -> PreparedSession:
    inputs = config.inputs
    assert inputs.imu_timestamps is not None
    assert inputs.imu_measurements is not None
    assert inputs.camera_timestamps is not None
    assert inputs.led1_positions is not None
    t_imu = np.loadtxt(inputs.imu_timestamps) + config.imu.time_offset_s
    U_imu = np.loadtxt(inputs.imu_measurements)
    t_cam = np.loadtxt(inputs.camera_timestamps) + config.camera.time_offset_s
    led1 = np.loadtxt(inputs.led1_positions)
    led2 = (
        np.loadtxt(inputs.led2_positions)
        if inputs.led2_positions is not None
        else np.full((len(t_cam), 2), np.nan)
    )
    if inputs.camera_mask is not None:
        mask = np.loadtxt(inputs.camera_mask).astype(bool)
    else:
        # Match the SpikeGadgets path: a frame is usable when *either*
        # LED is finite, since the EKF supports single-LED updates.
        # Falling back to ``finite(led1)`` alone silently dropped
        # LED2-only frames whenever ``camera_mask`` was omitted, even
        # though ``led2_positions`` was provided. When LED2 isn't
        # configured at all, ``led2`` is all-NaN and the OR collapses
        # back to ``finite(led1)`` as before.
        mask = np.isfinite(led1).all(axis=1) | np.isfinite(led2).all(axis=1)
    led_distance = config.filter.led_distance or _median_led_distance(led1, led2, mask)
    _validate_time_vector(t_imu, "IMU timestamps")
    _validate_time_vector(t_cam, "camera timestamps")
    U_arr = np.asarray(U_imu, dtype=float)
    return PreparedSession(
        t_imu=np.asarray(t_imu, dtype=float),
        U_imu=U_arr,
        t_cam=np.asarray(t_cam, dtype=float),
        Z_cam_led1=np.asarray(led1, dtype=float),
        Z_cam_led2=np.asarray(led2, dtype=float),
        mask_cam=np.asarray(mask, dtype=bool),
        conf_cam=None,
        led_distance=led_distance,
        diagnostics={"loader": {"format": "prepared_arrays"}},
        config=config,
        gyro_z_for_led_identity=_gyro_z_for_led_identity(U_arr),
    )


def _load_spikegadgets_trodes(config: SessionConfig) -> PreparedSession:
    inputs = config.inputs
    assert inputs.imu_file is not None
    assert inputs.position_file is not None
    pos_df = pd.read_parquet(inputs.position_file)
    imu_df = pd.read_parquet(inputs.imu_file)
    _require_columns(imu_df, config.imu.axis_map.values(), source=str(inputs.imu_file))
    pos_columns: list[str] = [
        config.camera.led1_x_column,
        config.camera.led1_y_column,
        config.camera.led2_x_column,
        config.camera.led2_y_column,
    ]
    # Include configured confidence columns up-front so a missing
    # ``likelihood`` (or whatever the user named it) fails loudly via
    # the shared validator instead of surfacing as
    # ``Unexpected error: 'likelihood'`` from ``_load_leds`` later.
    if config.camera.confidence_led1_column is not None:
        pos_columns.append(config.camera.confidence_led1_column)
    if config.camera.confidence_led2_column is not None:
        pos_columns.append(config.camera.confidence_led2_column)
    _require_columns(pos_df, pos_columns, source=str(inputs.position_file))

    imu_unique = _remove_sample_hold(imu_df, config)
    t_imu_unix = _index_or_time_column(imu_unique, source="IMU dataframe")
    t_cam_unix = _index_or_time_column(pos_df, source="camera dataframe")
    t_start = min(float(t_imu_unix[0]), float(t_cam_unix[0]))
    t_imu = t_imu_unix - t_start + config.imu.time_offset_s
    t_cam = t_cam_unix - t_start + config.camera.time_offset_s
    _validate_time_vector(t_imu, "IMU timestamps after preprocessing")
    _validate_time_vector(t_cam, "camera timestamps")

    led1, led2, conf_cam = _load_leds(pos_df, config)
    U_full: np.ndarray | None = None
    if config.imu.gyro_scale_dps_per_lsb is not None:
        U_full = _convert_imu_to_si(config.imu, imu_unique)
        U_filter = _project_imu_for_filter(U_full, config.filter.state_mode)
    elif _uses_gyro(config):
        raise ValueError(
            _missing_gyro_scale_message(imu_unique, config, t_imu, t_cam, led1, led2)
        )
    else:
        U_filter = np.zeros((len(imu_unique), 3))
    # ``mask_cam`` advertises "frame is usable" to the EKF, which
    # supports partial single-LED updates (see
    # ``test_ekf_partial_observations.py``). Requiring *both* LEDs
    # here silently dropped frames the filter could have consumed —
    # a real-data session with one LED occluded for a long stretch
    # would skip the update entirely instead of running an LED1- or
    # LED2-only update. Use OR; downstream consumers that need
    # dual-LED validity (``resolve_led_identity``,
    # ``_median_led_distance``, the camera-midpoint safety check)
    # already gate independently with their own ``isfinite`` checks.
    mask = np.isfinite(led1).all(axis=1) | np.isfinite(led2).all(axis=1)
    led_distance = config.filter.led_distance or _median_led_distance(led1, led2, mask)

    diagnostics: dict[str, object] = {
        "loader": {
            "format": "spikegadgets_trodes",
            "imu_raw_samples": len(imu_df),
            "imu_unique_samples": len(imu_unique),
            "camera_frames": len(pos_df),
            "sample_hold_strategy": config.imu.sample_hold_strategy,
            "effective_imu_rate_hz": float(1.0 / np.median(np.diff(t_imu))),
            "camera_rate_hz": float(1.0 / np.median(np.diff(t_cam))),
            "led_distance_m": float(led_distance),
            "time_origin_s": t_start,
        }
    }
    if U_full is None and config.imu.run_calibration:
        diagnostics["imu_calibration_skipped"] = "imu.gyro_scale_dps_per_lsb is not set"

    return PreparedSession(
        t_imu=t_imu,
        U_imu=U_filter,
        t_cam=t_cam,
        Z_cam_led1=led1,
        Z_cam_led2=led2,
        mask_cam=mask,
        conf_cam=conf_cam,
        led_distance=led_distance,
        diagnostics=diagnostics,
        config=config,
        gyro_z_for_led_identity=None if U_full is None else U_full[:, 2],
        U_imu_for_calibration=U_full,
        time_origin_s=t_start,
    )


def _apply_led_identity_correction(session: PreparedSession) -> PreparedSession:
    config = session.config
    if config.led_identity.mode != "auto":
        return session

    gyro_z = session.gyro_z_for_led_identity
    if gyro_z is None and session.U_imu.ndim == 2 and session.U_imu.shape[1] >= 3:
        gyro_z = session.U_imu[:, 0]
    corrected = resolve_led_identity(
        session.t_cam,
        session.Z_cam_led1,
        session.Z_cam_led2,
        session.mask_cam,
        led_distance=session.led_distance,
        config=config.led_identity,
        t_imu=session.t_imu,
        gyro_z=gyro_z,
    )

    # When the identity correction swaps LED1 and LED2, the per-LED
    # confidence weights have to follow or the EKF ends up trusting
    # the wrong physical LED. ``conf_cam`` is laid out as
    # ``[c1, c1, c2, c2]`` (per-LED confidence replicated across the
    # x / y measurement components); for swapped frames, the two
    # halves must trade places. Without this swap a known global
    # swap left ``conf_cam[0] = [0.1, 0.1, 0.9, 0.9]`` even though
    # the physically-LED1 measurement was the high-confidence one.
    corrected_conf_cam = session.conf_cam
    if corrected_conf_cam is not None and np.any(corrected.swapped):
        corrected_conf_cam = corrected_conf_cam.copy()
        rows = corrected.swapped
        led1_block = corrected_conf_cam[rows, 0:2].copy()
        led2_block = corrected_conf_cam[rows, 2:4].copy()
        corrected_conf_cam[rows, 0:2] = led2_block
        corrected_conf_cam[rows, 2:4] = led1_block

    diagnostics = dict(session.diagnostics)
    diagnostics["led_identity"] = corrected.diagnostics
    diagnostics["led_identity_swapped"] = corrected.swapped
    return replace(
        session,
        Z_cam_led1=corrected.led1,
        Z_cam_led2=corrected.led2,
        conf_cam=corrected_conf_cam,
        diagnostics=diagnostics,
    )


def _attach_ttl_events(session: PreparedSession) -> PreparedSession:
    """Resolve ``ttl_events`` config into the session's dense event arrays."""

    cfg = session.config.ttl_events
    if cfg is None:
        return session

    sources: list[EventLocationSource] = []
    source_id_to_index: dict[int, int] = {}
    source_active_edges: dict[int, int] = {}
    for spec_list in (cfg.beams, cfg.zone_triggers, cfg.rfid_readers):
        for spec in spec_list:
            source_id_to_index[spec.id] = len(sources)
            source_active_edges[spec.id] = EDGE_NAME_TO_INT[spec.active_edge]
            sources.append(spec.to_event_source())

    if not sources:
        diagnostics = dict(session.diagnostics)
        diagnostics["ttl_events"] = {
            "n_sources": 0,
            "events_file": str(cfg.events_file),
        }
        return replace(session, diagnostics=diagnostics)

    anchors = np.stack([src.anchor for src in sources], axis=0)
    covariances = np.stack([src.covariance for src in sources], axis=0)

    t_evt, source_id, edge = load_ttl_events(cfg.events_file)
    indices, delays, ttl_diagnostics = per_frame_event_indices(
        t_evt - session.time_origin_s,
        source_id,
        edge,
        session.t_cam,
        source_active_edges=source_active_edges,
        source_id_to_index=source_id_to_index,
        max_events_per_frame=cfg.max_events_per_frame,
    )

    diagnostics = dict(session.diagnostics)
    diagnostics["ttl_events"] = {
        "n_sources": len(sources),
        "events_file": str(cfg.events_file),
        "max_events_per_frame": cfg.max_events_per_frame,
        "source_types": [src.source_type for src in sources],
        "source_ids": [src.source_id for src in sources],
        **ttl_diagnostics,
    }
    channel = EventChannel(
        sources=tuple(sources),
        anchors=anchors,
        covariances=covariances,
        indices_per_frame=indices,
        delays_per_frame=delays,
    )
    return replace(session, diagnostics=diagnostics, events=channel)


def _add_imu_calibration_diagnostics(session: PreparedSession) -> PreparedSession:
    config = session.config
    U_full = session.U_imu_for_calibration
    if (
        session.source_format != "spikegadgets_trodes"
        or not config.imu.run_calibration
        or U_full is None
        or U_full.shape[1] != 6
    ):
        return session

    diagnostics = dict(session.diagnostics)
    report = run_imu_calibration_diagnostics(
        t_imu=session.t_imu,
        gyro_z=U_full[:, 2],
        accel_xyz=U_full[:, 3:6],
        t_cam=session.t_cam,
        led1=session.Z_cam_led1,
        led2=session.Z_cam_led2,
    )
    diagnostics["imu_calibration"] = report
    assert config.filter.imu_gravity_body is not None  # set for Trodes sessions
    mounting = estimate_imu_mounting(
        t_imu=session.t_imu,
        gyro_xyz=U_full[:, :3],
        accel_xyz=U_full[:, 3:6],
        t_cam=session.t_cam,
        led1=session.Z_cam_led1,
        led2=session.Z_cam_led2,
        gravity_body=config.filter.imu_gravity_body,
    )
    diagnostics["imu_mounting"] = mounting
    diagnostics["imu_calibration_led_identity_applied"] = (
        config.led_identity.mode == "auto"
    )
    clock_check = _unchecked_clock_notice(report, config)
    if clock_check is not None:
        diagnostics["imu_clock_check"] = clock_check
    try:
        # A clock lag also distorts the estimates of scale and mounting
        _validate_clock_for_fusion(report, config)
        _validate_mounting_for_fusion(mounting, config)
        _validate_calibration_for_fusion(report, config)
    except ValueError as e:
        diagnostics["imu_calibration_error"] = str(e)
    return replace(session, diagnostics=diagnostics)


def _remove_sample_hold(imu_df: pd.DataFrame, config: SessionConfig) -> pd.DataFrame:
    strategy = config.imu.sample_hold_strategy
    if strategy == "none":
        return imu_df.copy()
    names = {
        "gyro_z_change": ("gyro_z",),
        "any_gyro_change": ("gyro_x", "gyro_y", "gyro_z"),
        "any_axis_change": _axis_names(),
    }[strategy]
    values = imu_df[[config.imu.axis_map[name] for name in names]].to_numpy()
    keep = np.concatenate([[True], np.any(np.diff(values, axis=0) != 0, axis=1)])
    return imu_df.loc[keep].copy()


def _require_columns(df: pd.DataFrame, columns: object, *, source: str) -> None:
    required = tuple(dict.fromkeys(str(col) for col in columns))
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{source} is missing required column(s): {', '.join(missing)}."
        )


def _validate_time_vector(t: np.ndarray, name: str) -> None:
    arr = np.asarray(t, dtype=float)
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be a 1D array; got shape {arr.shape}. "
            "Check that the file was read as a single column or that the "
            "DataFrame column is not nested."
        )
    if arr.size < 2:
        raise ValueError(
            f"{name} must contain at least two samples (got {arr.size}). "
            "The filter derives the sample period from np.diff(t)."
        )
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.sum(~np.isfinite(arr)))
        first_bad = int(np.argmax(~np.isfinite(arr)))
        raise ValueError(
            f"{name} contains {n_bad} non-finite value(s); first at index "
            f"{first_bad}. Drop or interpolate dropped frames before passing "
            "to the loader."
        )
    diffs = np.diff(arr)
    if not np.all(diffs > 0):
        first_bad = int(np.argmax(diffs <= 0))
        raise ValueError(
            f"{name} must be strictly increasing; first non-increasing step "
            f"at index {first_bad + 1} (t[{first_bad}]={arr[first_bad]!r}, "
            f"t[{first_bad + 1}]={arr[first_bad + 1]!r}, "
            f"dt={diffs[first_bad]!r}). Common causes: duplicate timestamps "
            "from sample-and-hold expansion, or out-of-order rows from a "
            "concatenation."
        )


def _convert_imu_to_si(imu: IMUConfig, imu_df: pd.DataFrame) -> np.ndarray:
    """Convert raw counts to rad/s and m/s² in the body frame.

    Returns ``(n_imu, 6)`` as gyro xyz then accel xyz, or ``(n_imu, 3)`` as
    gyro z, accel x, accel y for ``imu.mode: 2d``.
    """
    assert imu.gyro_scale_dps_per_lsb is not None  # checked by the loader
    gyro_scale = imu.gyro_scale_dps_per_lsb * DEG_TO_RAD
    accel_scale = imu.accel_scale_g_per_lsb * imu.gravity_mps2

    def sensor_axes(sensor: str, scale: float) -> np.ndarray:
        return np.column_stack(
            [
                imu.axis_signs[name] * imu_df[imu.axis_map[name]].to_numpy() * scale
                for name in (f"{sensor}_x", f"{sensor}_y", f"{sensor}_z")
            ]
        )

    gyro = sensor_axes("gyro", gyro_scale)
    accel = sensor_axes("accel", accel_scale)
    if imu.sensor_to_body_rotation is not None:
        rotation = np.asarray(imu.sensor_to_body_rotation, dtype=float)
        gyro = np.einsum("ij,nj->ni", rotation, gyro)
        accel = np.einsum("ij,nj->ni", rotation, accel)
    if imu.mode == "2d":
        return np.column_stack([gyro[:, 2], accel[:, :2]])
    return np.column_stack([gyro, accel])


def _missing_gyro_scale_message(
    imu_df: pd.DataFrame,
    config: SessionConfig,
    t_imu: np.ndarray,
    t_cam: np.ndarray,
    led1: np.ndarray,
    led2: np.ndarray,
) -> str:
    """Explain how to set the gyro scale, with this recording's own estimate."""

    # Between the known scales, so either is well inside the estimator's range.
    trial_scale = 0.035
    ratio = float("nan")
    if np.count_nonzero(finite_dual_led_mask(led1, led2)) >= 2:
        trial = config.imu.model_copy(
            update={"gyro_scale_dps_per_lsb": trial_scale, "mode": "3d"}
        )
        U_trial = _convert_imu_to_si(trial, imu_df)
        assert config.filter.imu_gravity_body is not None  # set for Trodes sessions
        ratio = estimate_imu_mounting(
            t_imu=t_imu,
            gyro_xyz=U_trial[:, :3],
            accel_xyz=U_trial[:, 3:6],
            t_cam=t_cam,
            led1=led1,
            led2=led2,
            gravity_body=config.filter.imu_gravity_body,
        ).gyro_scale_ratio
    message = (
        "imu.gyro_scale_dps_per_lsb is not set. It depends on the headstage: "
        f"{_KNOWN_GYRO_SCALES}. To run without the gyro, use "
        "filter.state_mode: vision_only and led_identity.gyro_weight: 0. "
    )
    if np.isnan(ratio):
        return message + (
            "The gyro and LED turns could not be matched, usually because there "
            "is too little turning with both LEDs visible, so the scale cannot "
            "be estimated from this recording."
        )
    return message + (
        "Comparing gyro and LED turns gives roughly "
        f"{trial_scale * abs(ratio):.2g} for this recording, which should tell "
        "you which headstage it is; set that headstage's value, not the estimate."
    )


def _project_imu_for_filter(U_full: np.ndarray, state_mode: str) -> np.ndarray:
    if state_mode == "vision_only":
        return np.zeros((U_full.shape[0], 3))
    if U_full.shape[1] == 3:
        if state_mode == "2d_cam_6dof_imu_orientation":
            raise ValueError(
                "state_mode='2d_cam_6dof_imu_orientation' requires 6-channel "
                "IMU input [gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z]; "
                "set imu.mode: 3d or provide prepared 6-channel arrays."
            )
        if state_mode == "2d_cam_3d_imu":
            return U_full
        return U_full
    if U_full.shape[1] != 6:
        raise ValueError(f"Unsupported IMU shape {U_full.shape}.")
    if state_mode == "2d_cam_6dof_imu_orientation":
        return U_full
    if state_mode == "2d_cam_3d_imu":
        return U_full[:, [2, 3, 4, 5]]
    return U_full[:, [2, 3, 4]]


def _gyro_z_for_led_identity(U_imu: np.ndarray) -> np.ndarray | None:
    if U_imu.ndim != 2:
        return None
    if U_imu.shape[1] == 6:
        return U_imu[:, 2]
    if U_imu.shape[1] >= 3:
        return U_imu[:, 0]
    return None


def _load_leds(
    pos_df: pd.DataFrame, config: SessionConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    cam = config.camera
    led1 = (
        pos_df[[cam.led1_x_column, cam.led1_y_column]].to_numpy(dtype=float)
        * cam.meters_per_pixel
    )
    led2 = (
        pos_df[[cam.led2_x_column, cam.led2_y_column]].to_numpy(dtype=float)
        * cam.meters_per_pixel
    )
    conf_cam = None
    if (
        cam.confidence_led1_column is not None
        and cam.confidence_led2_column is not None
    ):
        c1 = pos_df[cam.confidence_led1_column].to_numpy(dtype=float)
        c2 = pos_df[cam.confidence_led2_column].to_numpy(dtype=float)
        conf_cam = np.column_stack([c1, c1, c2, c2])
    return led1, led2, conf_cam


def _index_or_time_column(df: pd.DataFrame, *, source: str) -> np.ndarray:
    if "time" in df.columns or df.index.name == "time":
        time = df["time"] if "time" in df.columns else df.index
        if not pd.api.types.is_numeric_dtype(time.dtype):
            raise ValueError(
                f"{source} 'time' must be numbers in seconds; got {time.dtype}."
            )
        return time.to_numpy(dtype=float)
    raise ValueError(
        f"{source} is missing required 'time' column (or 'time'-named index). "
        "The previous fallback of using an unnamed df.index silently "
        "substituted sample numbers (0, 1, 2, ...) for seconds, producing dt "
        "values off by the sampling rate and wildly miscalibrated filter "
        "outputs."
    )


def _median_led_distance(led1: np.ndarray, led2: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(led1).all(axis=1) & np.isfinite(led2).all(axis=1)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        raise ValueError(
            "Cannot auto-detect LED spacing: zero dual-LED frames are valid "
            "(both LEDs present and finite). Set filter.led_distance "
            "explicitly in the SessionConfig YAML, or pass --led-distance on "
            "the CLI. The previous 0.04 m fallback was removed because it "
            "silently produced wrong-sized heading pseudo-measurements when "
            "no dual-LED frames were available."
        )
    return float(np.nanmedian(np.linalg.norm(led2[valid] - led1[valid], axis=1)))


def _unchecked_clock_notice(
    report: ImuCalibrationReport, config: SessionConfig
) -> str | None:
    """Explain why the IMU and camera clocks could not be compared, if so."""
    correlation = report.yaw_rate_fit.correlation
    if not _uses_imu(config.filter.state_mode) or (
        correlation >= _MIN_CORRELATION_FOR_LAG
    ):
        return None
    return (
        "The IMU and camera clocks could not be checked: gyro and LED turns are "
        f"too weakly related (correlation {correlation:.2f}, needs "
        f"{_MIN_CORRELATION_FOR_LAG}). Too little turning, noisy or swapped LEDs, or "
        "clocks more than 5 s apart can cause this."
    )


def _validate_clock_for_fusion(
    report: ImuCalibrationReport, config: SessionConfig
) -> None:
    if not _uses_imu(config.filter.state_mode):
        return
    lag = report.yaw_rate_fit.lag_s
    lag_is_known = report.yaw_rate_fit.correlation >= _MIN_CORRELATION_FOR_LAG
    if lag_is_known and abs(lag) > config.imu.calibration_max_lag_s:
        raise ValueError(
            f"the gyro turns {abs(lag):.2f} s {'after' if lag > 0 else 'before'} the "
            f"LEDs (limit {config.imu.calibration_max_lag_s} s), which turns the "
            "heading the wrong way whenever the animal starts or stops turning. "
            "Correct the clock with\n"
            f"  imu.time_offset_s: {config.imu.time_offset_s - lag:.2f}"
        )


def _validate_calibration_for_fusion(
    report: ImuCalibrationReport, config: SessionConfig
) -> None:
    if not _uses_imu(config.filter.state_mode):
        return
    if report.stationary_samples < 10:
        raise ValueError(
            "not enough stationary samples for IMU calibration diagnostics "
            f"({report.stationary_samples}); use state_mode: vision_only or "
            "provide a longer session with low-motion periods."
        )
    if report.yaw_rate_fit.correlation < config.imu.calibration_min_yaw_correlation:
        raise ValueError(
            "gyro_z does not correlate with LED-derived yaw rate "
            f"(correlation={report.yaw_rate_fit.correlation:.3f}, "
            f"min={config.imu.calibration_min_yaw_correlation}). Check that "
            "imu.axis_map['gyro_z'] points at the column carrying yaw rate "
            "(not pitch/roll), that imu.axis_signs['gyro_z'] matches the "
            "physical mounting, that imu.time_offset_s and "
            "camera.time_offset_s align IMU and camera clocks, or fall "
            "back to filter.state_mode: vision_only."
        )
    if not _uses_accel_translation(config):
        return

    horizontal_gravity = float(np.linalg.norm(report.accel_gravity_body[:2]))
    if horizontal_gravity > config.imu.calibration_max_horizontal_gravity_mps2:
        raise ValueError(
            "stationary accelerometer gravity has a large horizontal component "
            f"({horizontal_gravity:.3f} m/s^2); accelerometer-driven translation "
            "requires a calibrated headstage orientation. Set "
            "enable_experimental_accel_translation: false, use "
            "state_mode: vision_only, or set imu.sensor_to_body_rotation to the "
            "value in imu_calibration_report.txt. If that value is already set, "
            "the animal rests with its head tilted from its average posture."
        )


def _validate_mounting_for_fusion(
    mounting: ImuMountingEstimate, config: SessionConfig
) -> None:
    """Raise if the configured scale, gravity, or mounting contradicts the data."""

    if not _uses_imu(config.filter.state_mode):
        return
    imu = config.imu

    def scale_is_wrong(ratio: float) -> bool:
        limit = imu.calibration_max_scale_factor
        return not 1.0 / limit <= ratio <= limit

    if mounting.accel_magnitude_ratio == 0.0:
        raise ValueError(
            "the accelerometer reads zero throughout, so it was off or its "
            "columns are wrong. Check imu.axis_map, or use state_mode: vision_only."
        )
    if scale_is_wrong(mounting.accel_magnitude_ratio):
        suggested = imu.accel_scale_g_per_lsb / mounting.accel_magnitude_ratio
        raise ValueError(
            "the accelerometer reads "
            f"{mounting.accel_magnitude_ratio:.3g} times gravity. Its scale "
            "depends on the headstage; this recording needs about\n"
            f"  imu.accel_scale_g_per_lsb: {suggested:.3g}"
        )

    # NaN means the animal turned too little to tell; it is reported, not refused.
    gyro_ratio = mounting.gyro_scale_ratio
    if gyro_ratio < 0.0:
        raise ValueError(
            "the gyro turns in the opposite direction to the LEDs once gravity "
            "is taken along filter.imu_gravity_body. For images with y pointing "
            "down, filter.imu_gravity_body must have negative z (the default for "
            "this input format). Otherwise imu.axis_map and imu.axis_signs "
            "describe a mirrored sensor: use imu.sensor_to_body_rotation instead "
            "of flipping single axes."
        )
    if scale_is_wrong(gyro_ratio) and not np.isnan(gyro_ratio):
        assert imu.gyro_scale_dps_per_lsb is not None  # converted the gyro
        suggested = imu.gyro_scale_dps_per_lsb * gyro_ratio
        raise ValueError(
            "LED turns are "
            f"{gyro_ratio:.3g} times the gyro turns. The gyro scale depends on "
            f"the headstage: {_KNOWN_GYRO_SCALES}. Set the one closest to this "
            "recording's estimate, or the estimate itself if neither is close:\n"
            f"  imu.gyro_scale_dps_per_lsb: {suggested:.3g}"
        )

    knows_tilt = get_layout(config.filter.state_mode).has_quaternion_orientation
    max_tilt = imu.calibration_max_tilt_deg
    if max_tilt is None:
        max_tilt = 60.0 if knows_tilt else 15.0
    if mounting.tilt_deg > max_tilt:
        reason = (
            ""
            if knows_tilt
            else f" {config.filter.state_mode} uses one gyro axis, which then misses "
            "part of each turn. Use state_mode: 2d_cam_6dof_imu_orientation, or "
            "correct the mounting."
        )
        raise ValueError(
            f"the IMU is mounted {mounting.tilt_deg:.0f} degrees away from "
            f"upright.{reason}\n{_rotation_advice(mounting, config)}"
        )
    if not _uses_accel_translation(config):
        return

    min_correlation = imu.calibration_min_accel_axis_correlation_for_translation
    if mounting.forward_correlation < min_correlation:
        raise ValueError(
            "camera and IMU accelerations are weakly related "
            f"(correlation={mounting.forward_correlation:.3f}, "
            f"min={min_correlation}), so the sensor's forward axis cannot be "
            "checked. Set enable_experimental_accel_translation: false, or use "
            "state_mode: vision_only."
        )
    max_offset = imu.calibration_max_forward_offset_deg_for_translation
    if abs(mounting.forward_offset_deg) > max_offset:
        raise ValueError(
            "the IMU's forward axis is "
            f"{mounting.forward_offset_deg:+.0f} degrees from the LED1-to-LED2 "
            "direction, so accelerometer-driven translation would push the "
            f"wrong way.\n{_rotation_advice(mounting, config)}"
        )


def _rotation_advice(mounting: ImuMountingEstimate, config: SessionConfig) -> str:
    """Return the YAML setting that corrects the mounting, with its caveat."""

    current = config.imu.sensor_to_body_rotation
    rotation = mounting.rotation @ (np.eye(3) if current is None else current)
    rows = ", ".join(
        "[" + ", ".join(f"{value + 0.0:.4f}" for value in row) + "]" for row in rotation
    )
    advice = f"Set\n  imu.sensor_to_body_rotation: [{rows}]"
    if (
        mounting.forward_correlation
        < config.imu.calibration_min_accel_axis_correlation_for_translation
    ):
        advice += (
            "\nIts forward direction is uncertain (camera/IMU acceleration "
            f"correlation {mounting.forward_correlation:.2f}); keep "
            "accelerometer-driven translation off."
        )
    return advice


def _uses_imu(state_mode: str) -> bool:
    return state_mode in {
        "2d_full",
        "2d_cam_3d_imu",
        "2d_cam_6dof_imu_orientation",
    }


def _uses_gyro(config: SessionConfig) -> bool:
    """Return whether the filter or the LED identity correction reads the gyro."""

    led_identity = config.led_identity
    return _uses_imu(config.filter.state_mode) or (
        led_identity.mode == "auto" and led_identity.gyro_weight > 0.0
    )


def uses_imu_fusion(config: SessionConfig) -> bool:
    """Return whether a session config asks the filter to consume IMU data."""

    return _uses_imu(config.filter.state_mode)


def _uses_accel_translation(config: SessionConfig) -> bool:
    return (
        _uses_imu(config.filter.state_mode)
        and config.filter.enable_experimental_accel_translation is True
    )


def _axis_names() -> tuple[str, ...]:
    return ("gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z")


def _json_ready(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if hasattr(obj, "__dataclass_fields__"):
        return _json_ready(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(x) for x in obj]
    return obj
