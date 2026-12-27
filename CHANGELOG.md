# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

**Check headings from earlier SpikeGadgets/Trodes runs.** Two of the fixes below affect saved results, and the safety check does not look at heading. With `led_identity.mode: auto`, heading may be reversed by 180° for long stretches: look for `fraction_swapped` well above zero under `led_identity` in the run's `session_diagnostics.json`. IMU-fused runs may also have the wrong heading while LEDs were hidden, whatever that value says. Rerun either kind.

### Fixed

- **LED pairs are used once.** The 2D EKF and UKF used to update from both LED positions, which already contain the heading, and then from the heading again. The claimed heading uncertainty was too small, and changing `measurement_noise_heading` had less effect than it should. A pair now updates the state through its center and its heading. `measurement_noise_heading` is the only heading noise for a pair, so a value that was set too high now matters: for two LEDs `d` apart, each off by `s`, use about `2 * s**2 / d**2`. Low LED confidence now weakens the heading as well as the position. The default `measurement_noise_heading` of `0.05**2` stands for LED errors of only 1.4 mm at a spacing of 4 cm, so raise it if your tracking is noisier. `marginal_loglik` of runs with two LEDs is now that of the center and the heading and cannot be compared with earlier runs.
- **Outlier rejection covers the heading.** With `use_mahalanobis_gating`, a frame rejected as a reflection still updated the heading. Now a rejected center discards the whole frame. A heading that is implausible on its own, as after a label swap, is discarded without losing the position. A heading is only implausible if it is also further off than `measurement_noise_pos` and the LED spacing allow. This applies to the 2D filters.
- **A reflection of one LED no longer costs the other one.** With `use_mahalanobis_gating` and `use_heading_measurement`, both on by default, the 2D EKF and UKF now notice LEDs that are further apart than they can be. They ignore the LED that does not fit the estimate and use the other one. If neither fits, the frame counts as a rejected one, so a wrong estimate is still corrected. If both fit, the frame is skipped. On 17 recorded sessions with one LED moved away for 3 s at a time, the position was more than 5 cm off in 0.3% of those frames, against 42% if such frames are always skipped (medians). `led_rejected` on the filter result shows the ignored LED.
- **The outlier check lets the camera back in.** With `use_mahalanobis_gating`, the 2D EKF and UKF could reject every frame after an unexpected movement, for the rest of the session, while zero-velocity updates kept them certain of the old position. While positions are rejected, the filters now hold the estimate still, pause zero-velocity updates, and grow less certain ever faster, so a camera that keeps disagreeing is believed again: after about 0.5 s for a jump of 0.5 m, and 1.3 s for 2 m. One case remains: with `use_heading_measurement=False`, an EKF whose heading is nearly reversed keeps rejecting the camera.
- **`simulate_rat_imu` is self-consistent.** The simulated accelerometer now feels everything that changes the velocity. The speed limit and wall bounces used to be missing from it, so its readings contradicted the true motion and the default EKF could lose the simulated animal by meters. `speed_clip` now only acts above the limit; it used to slow the animal at every speed, more so at higher `fs_imu`, so default animals are now faster (median about 0.36 m/s instead of 0.21). `imu_tilt_roll_deg` and `imu_tilt_pitch_deg` tilt the sensor, so their gravity offset no longer turns with the heading. Results from earlier simulated runs change. The first sample is now the starting state `m0`/`P0` describe; it used to be one IMU step later.
- **`simulate_circular`** with a negative `angular_velocity` now faces the way it moves. It used to walk backward.
- **Small variances are no longer swamped.** The shared linear solver added at least 1e-6 to every diagonal, whatever the units. Smoothers therefore lost gyro-bias information within a few frames (claimed bias uncertainty at the start of a recording was about five times too large), and outlier checks and likelihoods were wrong for sub-millimeter noise. The added term is now relative to each entry.
- **`simulate_stationary` and `simulate_constant_velocity`** place LED1 behind the animal's center, as `simulate_circular` and the filters do. It used to sit on the center, so a correct filter appeared 2 cm off.
- **Starting state.** The 2D filters used to start from the velocity between the first two frames, claimed to 0.1 m/s although LED noise alone makes it about 0.3 m/s wrong, and counted the first frame's position twice. They now start at zero velocity ± 1 m/s and position ± 0.1 m, and learn both from the frames.
- **3D filter start.** `extended_kalman_filter_3d` always started facing +x, and an animal facing the other way could stay half a turn off for the whole recording. It now starts from the orientation of the first frame with two or more LEDs. Where the animal is not seen in the first frame, its starting position is now treated as unknown; it used to be claimed to 5 cm. Its starting velocity is now ± 1 m/s instead of ± 0.2 m/s, so outlier rejection no longer loses an animal that is already running.
- **Iterated updates near ±180°.** With `num_iter` above 1, a heading that crossed ±180° during an update ended up as much as 20° off.
- **Gyro bias from the camera** in `estimate_orientation` was learned more slowly the faster the IMU: after 400 s it had found 18% of the bias at 200 Hz. The correction now depends on the time between camera frames instead of the time between IMU samples. It also follows the orientation of the sensor, so a tilted or upside-down one no longer learns the bias on the wrong axis or with the wrong sign. Unless `initial_quaternion` is given, the first LED heading sets the yaw directly.
- **TTL event timing.** An event between two frames is now compared with where the animal was at the event, not at the next frame. At 1 m/s and 30 fps the old error was up to 3 cm.
- **UKF heading.** When the heading was uncertain by more than about 30°, as after a start or a gap without LEDs, the UKF could turn away from a measured heading and stay confused. Heading prediction and updates are now exact for any uncertainty.
- **Heading noise in the 6-DOF and 3D modes.** `process_noise_heading` is now the same angle noise as in the 2D modes; it used to act four times as strong. `imu_gyro_noise_density` now adds yaw noise in every direction; it used to add none for an animal facing −x. In the 6-DOF mode, a start with both LEDs visible is now uncertain by 45° in yaw and 20° in tilt instead of about 90° in everything. In the 3D filter, a start with two LEDs visible is uncertain by about 29° on each axis instead of 57°.
- **Default process noise.** `process_noise_vel` is 0.1 instead of 0.005, and `process_noise_heading` is 0.01 with a gyro and 0.3 in `vision_only` instead of 0.0005. The old values assumed an animal that hardly accelerates or turns. The track lagged behind, and the outlier gate, on by default, then rejected correct frames. On 17 recorded sessions with the 6-DOF mode and outlier rejection, the position is now more than 5 cm off the LEDs in 0.04% of frames (median). The typical error at the end of a 3 s gap without LEDs rose from 3.2 to 4.3 cm. The heading now follows the LEDs more closely; with outlier rejection off, that includes reflections. Results of runs that do not set these values change.
- **IMU gaps**: where the IMU was silent for more than 0.2 s (or two sample periods, if longer), the filters and smoothers no longer repeat the nearest sample. The animal then keeps its motion, apart from the usual velocity damping, with growing heading uncertainty, so a sample taken in a turn or a jump is not integrated for the whole gap. The camera does not change the sensor biases during a gap.
- **TTL events of Trodes sessions** are now shifted to session time together with the IMU and camera. Before, a recording whose clock did not start at zero had its events dropped or matched to the wrong frames. The shift is saved as `loader.time_origin_s` in the diagnostics.
- **LED identity with `imu.mode: 2d`** now reads the yaw rate. For Trodes sessions with `led_identity.mode: auto` and a nonzero `gyro_weight`, it used to read the sideways acceleration instead.
- **NEES and NIS histograms** in QA reports leave out frames without a value. One NaN used to turn the mean into NaN, and an infinite value stopped the report.
- **Prepared-array sessions** now apply `imu.time_offset_s` and `camera.time_offset_s`, which were ignored. Input tables whose `time` holds dates instead of seconds are refused; they were read as nanoseconds.
- **Orientation estimator**: gives the same result for Unix timestamps as for times that start at zero. Its time steps were computed in 32-bit, which cannot resolve them.
- **Gyro scale estimate**: the gyro's offset is now taken from moments when the LEDs do not turn. It used to be the median turn rate, which made the scale wrong for an animal that mostly circles one way. For a recording without any turning, the scale is now reported as unknown instead of −0.1.
- **Clock check**: calibration now refuses a session whose gyro lags or leads the LEDs by more than `imu.calibration_max_lag_s` (default 0.1 s) and prints the `imu.time_offset_s` to use. It searches lags of up to 5 s; before, it searched up to 0.5 s and only reported the result. If gyro and LED turns are too weakly related to tell, as with little turning, the session is not refused but the run prints a warning.
- **LEDs hidden at the start.** The 2D filters took the first visible pose as the starting pose, accurate to 10 cm, although the animal could have been meters away. Outlier rejection could then lose the camera. The start is now treated as unknown until the LEDs appear.
- **Smoothed headings** stay between −180° and 180°. The smoothers could return slightly larger angles near that boundary.
- **Gyro bias in accelerometer-driven translation.** In the 3D filter and the 6-DOF mode, a wrong gyro bias turns the measured acceleration the wrong way. The covariance now includes this effect on velocity and position, so the camera also corrects the bias through them. Only `enable_experimental_accel_translation` is affected.
- **Tilt from gravity.** An accelerometer sample held up to a camera frame no longer corrects the head's tilt a second time. The claimed tilt uncertainty was slightly too small, by about 2% at 104 Hz IMU and 30 Hz camera.
- **`compute_residual_autocorrelation`** now stays between −1 and 1. It divided each lag by its own number of samples, so long lags of short series could reach −2. Values shrink by about lag/N, which is negligible for short lags of long series.
- **LED identity correction** (`led_identity.mode: auto`) no longer reverses correctly labelled sessions. One wrong decision after a reflection or a short LED loss used to swap front and back for the rest of the session, and clean sessions could be reversed entirely by rounding error. Labels now depart from the tracker's own only when that is worth `led_identity.swap_cost_per_s` (new, default 0.3) for each second it lasts; frames with implausible LED spacing are ignored as evidence; larger turns are allowed across longer gaps; and `gyro_weight` compares against the gyro integrated over the gap rather than one sample at its midpoint. Swaps lasting more than about 20 seconds may now be left alone; lower `swap_cost_per_s` to correct them.
- **Missing IMU samples** no longer stop the clock. Frames without IMU samples used to be predicted with zero elapsed time, so a gap, a late start, or an early end in the IMU stream froze the estimate while its claimed uncertainty stayed at about 1 mm, even with the camera working and even in `vision_only` mode. The EKF (2D and 3D), UKF, and both smoothers now split time at IMU samples and camera frames, so each frame's steps always add up to the frame interval. Results with complete IMU data change by well under a millimetre in typical frames.
- **Unix timestamps** passed directly to the filters no longer produce NaN output. Sample and frame spacing are computed in float64.
- **IMU gravity direction** for SpikeGadgets/Trodes sessions. Trodes images have y pointing down, so a resting accelerometer reads −g along the camera frame's z-axis, but the default assumed +g. The orientation update then turned the head upside down, and the gyro drove the heading the wrong way whenever LEDs were lost. `filter.imu_gravity_body` now defaults to `(0, 0, -imu.gravity_mps2)` for this format; explicit values are kept.
- **IMU calibration** now refuses recordings whose accelerometer or gyro scale, mounting, or turn direction contradicts gravity and the LEDs, and prints the setting to use. It previously accepted a gyro scale 4.6 times too large, an accelerometer scale 64 times too large, and a sensor mounted on its side.

### Added

- `camera_rejected`, `heading_rejected`, and `led_rejected` on `EKFResult` and `UKFResult`: the frames, headings, and single LEDs that the outlier check rejected. Config runs save them, with `usable_vision_mask`, in `filter_outputs.npz`.
- The EKF and UKF warn if the LEDs are typically not `led_distance` apart. Such pairs give no heading.
- `imu.sensor_to_body_rotation`: one rotation applied to both the gyro and the accelerometer. Calibrated runs estimate it and write it to `imu_calibration_report.txt`.
- `imu.calibration_max_scale_factor`, `imu.calibration_max_tilt_deg` (60° in the 6-DOF mode, 15° in the 2D modes), and `imu.calibration_max_forward_offset_deg_for_translation` set the new limits.

### Changed

- **Breaking:** the default `state_mode` is now `2d_cam_6dof_imu_orientation` for `EKFConfig`, YAML sessions (`filter.state_mode`), and `trodestrack filter`/`smooth`. The old default, `2d_cam_3d_imu`, moved the animal by the accelerometer without knowing the head's tilt; on 17 recorded sessions it was off by meters after 3 s without LEDs, and with outlier rejection on it lost the animal in 2 of the 13 sessions it could run. The new default needs all six IMU channels, `[ω_x, ω_y, ω_z, f_x, f_y, f_z]`, and returns a 14D state with a quaternion instead of a heading angle. For 3-channel data, such as that of the simulators, set `state_mode="2d_full"`. To keep the old mode, set `state_mode="2d_cam_3d_imu"`; for its earlier results, see the next item. `UKFConfig` keeps `2d_cam_3d_imu`, because the UKF cannot run quaternion modes.
- **Breaking:** `2d_full` and `2d_cam_3d_imu`, the UKF default, no longer move the animal by the accelerometer unless `enable_experimental_accel_translation` is on. They do not know the head's tilt, so they took gravity for motion: on 17 recorded sessions the EKF in `2d_cam_3d_imu` was typically 3.8 m off after 3 s without LEDs. It is now 2.8 cm. Filtered velocity errors with the LEDs visible fell from about 26 to 4 cm/s, measured against a smoothed camera track. The animal keeps its velocity, slowed by `damping_coeff`, until the camera sees it again. If the head never tilts, as in the simulators, the accelerometer does make velocity and long gaps more accurate; turn the setting on there, or to get earlier results. Without it, `vz` and the accelerometer biases stay at their starting values, the accelerometer noise and gravity settings do not affect the track, and sessions are not refused because the accelerometer disagrees with the LEDs.
- **Breaking:** `imu_only` needs `enable_experimental_accel_translation=True`, because without a camera only the accelerometer moves the animal. `trodestrack filter` and `smooth` no longer offer it, nor the 3D modes, which they could never run.
- SpikeGadgets/Trodes sessions in `2d_full` and `2d_cam_3d_imu` are refused if the sensor is tilted by more than 15°, because their one gyro axis then misses part of each turn. The message gives the rotation to set. Arrays passed in Python, prepared-array sessions, `imu.mode: 2d`, and `imu.run_calibration: false` are not checked. Without the accelerometer setting, tilts from about 6° to 15° are now accepted.
- `trodestrack report --from-run` also reads runs of `2d_cam_6dof_imu_orientation`.
- **Breaking:** `imu.gyro_scale_dps_per_lsb` no longer has a default (it was 0.061) and must be set for SpikeGadgets/Trodes sessions that use the gyro: IMU-fused modes, and `led_identity.mode: auto` with a nonzero `gyro_weight`. Use 0.070 for older 128-channel, HH256, and Neuropixels headstages, and 0.0153 for newer modular stacking headstages. A session without it stops and prints a rough estimate from the recording that shows which value applies. `vision_only` sessions still load without it, but skip IMU calibration.
- Accelerometer-driven translation is now checked against the sensor's estimated forward direction instead of per-axis correlations that ignored sign and axis. `imu.calibration_min_accel_axis_correlation_for_translation` applies to that estimate and defaults to 0.3 instead of 0.5.
- **Breaking:** `ekf.update_step` and `ukf.update_step` return a third value, what the outlier check rejected. They take an optional `heading_model`.
- `models.filter_common.initialize_state` no longer takes `dt_cam`.
- `io.PreparedSession` no longer has `gyro_z_for_led_identity`. The LED identity correction takes the yaw rate from the session's IMU data.
- **Breaking:** `io.ttl_events.per_frame_event_indices` returns `(indices, delays, diagnostics)`. Pass the delays to the EKF or UKF as `event_delays_per_frame`; without them events count as simultaneous with their frame. `EventChannel` has a matching `delays_per_frame`.
- `UKFConfig` defaults to `alpha=0.5, kappa=0` instead of `alpha=1.732, kappa=1`. The old sigma points lay 5.7 standard deviations out, which wraps around for an unknown heading. `UKFConfig.aggressive()` still gives the old spread. With two LEDs results do not change measurably.
- `ukf.update_heading` is now the same function as `ekf.update_heading` and no longer takes `config`.
- `imu.sample_hold_strategy` has a new default, `any_gyro_change`, which keeps a row when any gyro axis changed. The old default, `gyro_z_change`, also dropped new samples whose gyro z happened to repeat, above all on a sideways sensor.
- `models.filter_common.compute_imu_index_arrays` is replaced by `compute_imu_steps`, which returns the sample, duration, measured/held flag, and whether the IMU was running, for every prediction step.
- The SpikeGadgets/Trodes example and the README and quickstart templates now use `led_identity.mode: none`, because Trodes' colour-tracked labels rarely swap.
- The TTL example now turns `use_mahalanobis_gating` off like the other templates, because the run's safety checks may refuse a run that uses it.

## [0.3.0] - 2026-05-22

Six-phase post-0.2.0 review pass: critical silent-failure fixes, comprehensive test coverage, scaffolding cleanup, type hardening, CLI UX overhaul, and filter polish. Net delta vs 0.2.0: ~+3000 src LOC, ~+3500 test LOC, test count 887 → 967.

### Changed (breaking)

- **CLI**: The `online` CLI subcommand has been renamed to `filter`. Update scripts: `trodestrack online ...` → `trodestrack filter ...`. The semantics are unchanged — the new name accurately reflects that the command runs a forward-only batch filter (not a streaming/real-time ingest loop). No alias.
- **`PreparedSession`** now exposes TTL events via a single optional `events: EventChannel | None` field, replacing the four parallel optional fields (`event_sources`, `event_source_anchors`, `event_source_covariances`, `event_indices_per_frame`). Update consumers to read from `session.events.sources` / `.anchors` / `.covariances` / `.indices_per_frame` when `session.events is not None`. The filter function kwargs (`event_source_anchors=`, etc. on `extended_kalman_filter`/`unscented_kalman_filter`) keep their names; only the `PreparedSession` attribute access changed.
- **`FilterCoreConfig.state_mode`** is now `Literal["2d_full", "vision_only", "imu_only", "2d_cam_3d_imu", "2d_cam_6dof_imu_orientation", "3d_euler", "3d_quat", "3d_cam_6dof_imu"]` with a runtime membership check. Typos now fail at construction with a clear error message instead of producing an opaque `KeyError` deep inside `get_layout`.
- **`FilterCoreConfig(state_mode="vision_only", enable_zupt=True)`** now raises `ValueError` instead of silently disabling ZUPT. Set `enable_zupt=False` explicitly when constructing the config directly. The YAML config loader and the CLI `--state-mode vision_only` path auto-disable ZUPT (mirroring the existing `use_mahalanobis_gating` shim) so YAML / CLI users are unaffected.
- **`EventLocationSource.source_type`** is now `Literal["beam", "zone", "rfid"]`. The default value changed from `"unknown"` to `"beam"`.
- **`StateLayout(...)`** now validates indices at construction: all indices must be in `[0, n)`, disjoint, and exhaust the state vector. `heading_idx` must be `int` (2D heading) or a tuple of length 3 (Euler) or 4 (quaternion). Custom layouts with out-of-range or overlapping indices now fail loudly.
- **`EventLocationSource`** now validates anchor/covariance shape, finiteness, symmetry, and PSD at construction.
- **QA plots & report**: public function parameters renamed `prd_threshold_m` → `target_threshold_m` (`qa.plots.plot_position_error` / `plot_velocity_error`) and `prd_threshold_deg` → `target_threshold_deg` (`plot_heading_error`). Module-level constants `qa.report.PRD_*` → `TARGET_*` (not exported in `__all__`). User-visible plot legend labels change from `"PRD: ±10 cm/s"` to `"target: ±10 cm/s"`.
- **`build_quaternion_transition_jacobian`** now requires `u_imu` (previously optional with a documented inconsistency warning); every real call site passed it.
- **`update_zupt`** now requires an explicit `layout: StateLayout` keyword parameter, removing the dimension-based `LAYOUT_REGISTRY` lookup. Two registered 16D layouts no longer collide silently; future layouts sharing a dimension can't miswire.

### Added

- **`trodestrack report --from-run <dir>`** accepts a `filter`/`smooth` output directory directly when paired with `--ground-truth-positions` and `--ground-truth-headings`. Previously, users had to manually construct a `qa_inputs/` directory before running `report`.
- **Progress messages** during long filter / smoother runs: total wall-clock time + frames/second on completion, with a note that the first run includes JIT compilation cost.
- **QA report summary page** now leads with a `RESULT: PASS` or `RESULT: FAIL (failing metrics)` verdict line based on project acceptance targets.
- **NEES/NIS histograms** now have descriptive titles.
- **`FilterState.create(mean, cov, layout=None)`** classmethod: validates shape, finiteness, symmetry, and PSD at construction. Prefer over raw `FilterState(mean, cov)` for new code. Raw construction is intentionally NOT removed — it is still used inside JIT-compiled scan bodies where the classmethod validation cannot trace.
- **`StateMode` Literal** alias and `STATE_MODES` tuple exported from `models.state_layout` for downstream consumers (CLI argparse `choices=`, schema validation, tests). Test invariant `set(STATE_MODES) == set(LAYOUT_REGISTRY.keys())` ensures the literal stays in sync with the registry.
- **`EventChannel`** dataclass in `io.session` grouping the TTL-event fields into a single nested type with self-validation.
- **`--state-mode`** argparse `choices=` now uses `STATE_MODES`; help text lists every registered mode automatically.
- **Test coverage** (+80 tests):
  - `cli.report` coverage 0% → 94% (5 behavioral + 15 parametrized validation tests + 2 `--from-run` bridge tests)
  - 5 new 3D EKF analytic tests (stationary pitch/roll, yaw-only bias convergence, 5s dropout drift, NEES, perfect-input idempotence)
  - 5 new UKF 3D rejection-contract tests (documenting the `NotImplementedError` contract for future analytic-bound conversion)
  - Gimbal-lock / pitch-singularity tests for `estimate_orientation`
  - 2 real-vision-EKF safety-check tests (no mocks)
  - CLI smoothed-output finiteness + PSD tests
  - Sensor unit tests for `heading_pseudo` and `camera_position` (Jacobian vs `jacfwd` parity, innovation wrap, gate behavior)
  - UKF 5s dropout drift parity (≤ 2× EKF)
  - `simulate_3d_session` deterministic 3D simulator in `tests/filters/conftest.py`
- **`pypdf`** added as a `[dev]` dependency so PDF-content tests can assert on text inside compressed page streams.

### Fixed

- `trodestrack --version` now reports the correct package version (was 0.1.0; pyproject.toml ships 0.2.0).
- `io.session._median_led_distance` now raises `ValueError` instead of silently returning a hardcoded 0.04 m fallback when no dual-LED frames are available. Set `filter.led_distance` explicitly in the YAML config or pass `--led-distance` on the CLI.
- `io.session._index_or_time_column` now raises `ValueError` when the input DataFrame is missing the `time` column. The previous fallback silently substituted sample numbers (df.index) for seconds, producing dt values off by the sampling rate. Accepts a `time`-named DataFrame index for compatibility with Trodes-style parquets.
- `io.session._add_imu_calibration_diagnostics` no longer swallows non-verdict `ValueError`s into a diagnostics string; only `_validate_calibration_for_fusion` exceptions are captured.
- `config.schemas.CameraConfig.confidence_led{1,2}_column` now rejects empty strings at validation time. Previously, an empty string would silently disable confidence weighting via the loader's truthy check.
- `io.ttl_events.per_frame_event_indices` now returns per-source kept/dropped diagnostics, raises when all events are dropped, and warns when a configured source contributes no events. Diagnostics are plumbed into `session.diagnostics["ttl_events"]`.
- `cli.utils.friendly_cli_errors` now re-raises with a full traceback when `TRODESTRACK_DEBUG=1` is set in the environment, and includes the exception class name in the "Unexpected error" message.
- QA report trajectory plot start/end markers use Okabe-Ito colorblind-safe colors (`#0072B2` / `#E69F00`) instead of green/red. Shape difference (circle vs square) retained.
- `cli.utils.load_data_file` error messages include the exception class name (e.g. `ValueError`, `IOError`).
- `io.session._validate_time_vector` error messages now include the offending index, the timestamp values at that step, and common-cause recovery hints.
- `cli.smooth`'s `--use-heading-measurement` is now in the filter argparse group (it applies to the forward EKF pass, not the RTS backward pass).

### Changed (internal — no behavior change, bit-exact verified)

- 3D IEKF (`extended_kalman_filter_3d`) now uses `lax.scan` for the iterated-update loop, matching the 2D path. JIT compilation no longer unrolls the Python `for` linearly with `config.num_iter`; 0.000e+00 max delta on the 3D analytic parity oracle.
- `Camera3DPositionModel.geometric_jacobian` is now an analytic Jacobian (closed-form `∂R(q)/∂q` for scalar-first quaternions, chained through `q/||q||` normalization) instead of `jacfwd(self.predict)`. Agrees with `jacfwd` to float32 XLA tolerance on 50 random unit-norm states.
- `process_noise.assemble_Q` per-component multipliers are now vectorized via outer-product scaling instead of 12+ per-index `.at[idx, idx].mul()` calls.
- `_outer_product_batch` in `models/ukf.py` simplified from `vmap(atleast_2d.T @ atleast_2d)` to `vmap(jnp.outer)`.
- Dead `add_more_jitter` fallback removed from `gaussian_log_likelihood`. The leading adaptive jitter plus upstream `symmetrize` is sufficient on healthy inputs; an indefinite matrix now surfaces via `slogdet`'s sign field rather than silently double-jittering.
- `extended_kalman_filter` and `unscented_kalman_filter` use a `_with_led_distance` helper that shallow-clones the config without re-running `FilterCoreConfig.__post_init__`.
- Removed scaffolding-doc references from source docstrings ("Arthur-specific", "PR2/PR3 JAX compatibility", "tilt/orientation implementation plan", "see around line N", "previously in filter_utils.py").
- Fixed stale shape annotations in `models/ukf.py` (`# (17, 8)` → `# (2n+1, n)`; `# (17, 4)` → `# (2n+1, meas_dim)`).
- Swept ~140 trivial WHAT-comments from `viz/components.py`, `models/ukf.py`, `models/ekf.py`, and `sim/rat_imu.py`.
- Renamed PRD-prefixed test files and internal test constants to `target_*`.

### Removed

- README "Project Status" section consolidated into the CHANGELOG. Benchmark numbers (~38× realtime / ~0.41 ms per frame on M-series Mac CPU) now live in one place; the README on-ramp links to the CHANGELOG.

### Documented

- `initialize_state` docstring now states it is host-only; do not call inside `jax.jit`.

## [0.2.0] - 2026-05-20

Sensor expansion, 3D orientation, YAML-driven CLI workflow, and a broad hardening pass across filters, smoothers, sim, QA, and CI.

### Added

#### Sensors

- TTL event-location sensors: `EventLocationModel` with unified 2D Gaussian likelihood, ingest schemas, parquet → per-frame indexer, compact source-index masking, EKF and UKF wiring (`update_event_location`), and synthetic Trodes DIO edge generator with reset pulses
- Configurable per-source TTL `covariance` (renamed from `R` for clarity); strict dtype/range validation on `source_id` and `event_indices_per_frame`

#### 3D / Quaternion Orientation

- Quaternion utilities and quaternion-aware RTS smoother with transition Jacobian builder
- Experimental 3D camera measurement model and EKF path (`3d_cam_6dof_imu` layout); 6-DOF IMU orientation mode wired through IO and CLI
- IMU calibration diagnostics; calibrated-gravity preservation in prediction
- World-frame `imu_gravity` convention with documented sign

#### CLI

- YAML session configs (`trodestrack online --config …`, same for `smooth`/`report`) with effective-config metadata recorded into outputs
- `--state-mode` flag; CLI defaults track `EKFConfig` rather than drifting
- `friendly_cli_errors` decorator: surfaces `ValueError`/`TypeError` from filter / sim / config layers as actionable CLI messages

#### LED identity

- LED identity initial-state prior; identity correction relabels single-LED frames inside swapped intervals using position evidence at swap boundaries
- Calibration alignment with corrected LED identity; confidence-row swap on identity correction

#### Performance

- JIT wrapper for 3D EKF; vectorized orientation estimator via `jax.lax.scan`
- 3D camera and RTS JAXPR benchmarks; throughput benchmarks now `block_until_ready` inside the timer
- 4×4 / 5s beam-grid TTL benchmark scenario

#### Numerical robustness

- Joseph-form EKF covariance update; square-root–style UKF update
- Adaptive diagonal boost for PSD solves
- IEKF double-counting fix; pos/vel-vs-quat block added to quaternion Jacobian; widened no-LED initial covariance
- Closed-form fold for arena overshoot; bias-corrected gyro gating

### Changed

- `compute_dropout_drift` now measures tracking error (not endpoint motion); examples 06 and 07 updated to the new signature
- `enable_zupt` defaults to `False` for vision-only configs; ZUPT gating now uses measured stationarity
- Initial-state covariance contract: strictly positive definite (was PSD)
- `make_default_config` routes through `__post_init__` so config-level validation runs on every path
- Throughput-benchmark wall-clock asserts demoted; CPU benchmarks gated
- Layout-aware diagnostic video (no hardcoded state indices); shared mask gate applied across `lagged_linear_fit`, axis-sign, `smooth_time_series`, and RMSE helpers
- Filter residuals computed from configured LED offsets (not `±0.5 * led_distance`)
- Bernoulli sampling for per-frame LED swap and reflection probabilities

### Fixed

- UKF heading-wrap bug; degenerate-weight diagnostic when `(n + κ) ≤ 0`; alpha floor
- Operator-precedence bug that silently disabled `confidence_dropout_decay`
- Quaternion transition Jacobian correctness; orientation convention aligned with filter
- LED dropout-marker origin phantom; `FilterArtist` clearing on non-PSD covariance; `TrailArtist` color respected
- Diagnostic video LED convention; `vision_only` crash; stale NEES line cleared when rolling window is all-NaN
- IMU truth overlay units; `P0` PSD enforcement; `simulate_circular` rejects non-positive radius
- Arena reflection loops on high-displacement steps; video event-detect walks every camera frame
- Single-sample-IMU `xlim` padding; first-frame `xlim` consistent across filter panels
- `simple_sim` short-duration / `SimpleSimConfig` paths in diagnostic video
- Numerous doc fixes: layout-aware indexing in snippets, corrected NEES guidance and inversions, fixed mkdocs strict-mode links, refreshed test counts and benchmark numbers

### Validation / Hardening

- Strict input validation at every public filter, smoother, sim, QA, and CLI entrypoint: shape, dtype, length (`len(t_imu) >= 2`), monotonicity, finiteness, strict-bool config toggles, non-empty timestamps, valid `num_iter`, valid chi-squared df, valid `measurement_dim` when reporting NIS, valid mask dtypes/values, valid frame alignment, valid sensor-model constructors, valid LED pair, finite `t`/`sigma` in calibration, finite `conf_cam`, finite NaN/Inf-tolerant residual panels
- Rejects: NaN heading metrics, NaN ZUPT/gravity config fields, NaN 3D `led_offsets`, NaN UKF scaling, NaN/non-positive `led_distance`, negative `cam_latency_s`/`cam_jitter_s`, non-1D `valid_mask`, complex-dtype event arrays, unsigned `source_id` above int64 range, `axis_signs` outside ±1, partial confidence config, `3d_cam_6dof_imu` in 2D EKF, smoother `filter_result` whose dim doesn't match `config.state_mode`

### Infrastructure / CI

- Publish workflow gates real-PyPI on tag matching `pyproject.toml` version; prerelease tags (PEP 440) route to TestPyPI; rejects malformed `vv`-prefixed tags
- Removed `fix = true` from ruff config (CI was silently autofixing and exiting 0 on dirty branches); release classification now runs after `uv sync` so `packaging` is importable
- sdist now ships `examples/` (README references them as PyPI long-description)

### Removed

- Scaffolding docs (`.claude/SCRATCHPAD.md`, `.claude/TASKS.md`); implementation plans moved into `.claude/docs/plans/`
- Real-time / latency framing from `trodestrack online` CLI docs (forward-pass-only, not real-time)
- Tilt/orientation 3D camera *plan* doc (work landed; plan no longer load-bearing)

## [0.1.0] - 2025-02-25

Initial public release of trodestrack: sensor-fused 2D rat tracking with JAX EKF/UKF for SpikeGadgets/Trodes.

### Added

#### Filtering

- Extended Kalman Filter (EKF) with IMU pre-integration and dual-LED camera measurements
- Unscented Kalman Filter (UKF) with sigma-point transforms for nonlinear tracking
- Iterated EKF (IEKF) support for improved linearization accuracy
- JIT-compiled filter and smoother cores via `jax.jit` for high-throughput execution
- Mahalanobis gating for outlier rejection on both position and heading measurements
- Confidence-adaptive measurement noise scaling from camera detection confidence
- Blackout-aware process noise adaptation during vision dropout periods

#### Sensor Models

- `MeasurementModel` protocol for pluggable sensor architecture
- `CameraPositionModel` for dual-LED overhead camera measurements with analytic Jacobians
- `HeadingPseudoModel` for heading estimation from LED geometry with angle wrapping
- `ZUPTModel` for zero-velocity updates with velocity-dependent gating

#### State Representation

- `StateLayout` abstraction replacing hardcoded dimension indices
- Pre-defined layouts: `vision_only`, `2d_full`, `2d_cam_3d_imu`, `3d_euler`, `3d_quat`
- 3D IMU support with gravity compensation (10D state: position, 3D velocity, heading, gyro bias, 3D accel bias)
- Layout-aware process noise assembly (`assemble_Q`, `build_G_matrix_generic`)

#### Offline Processing

- RTS smoother for EKF backward-pass refinement
- Sigma-point smoother for UKF backward-pass refinement
- JIT-compiled smoother implementations with buffer donation

#### Simulation

- Analytic simulation scenarios: stationary, constant velocity, circular motion
- Realistic rat IMU simulator with Ornstein-Uhlenbeck motion, arena boundary reflections, and configurable LED occlusions
- Anisotropic drag, persistent LED swaps, and wall reflection artifacts
- Property-based testing support via Hypothesis

#### Quality Assurance

- Position, velocity, and heading RMSE metrics with PRD thresholds
- NEES (Normalized Estimation Error Squared) for filter consistency checking
- NIS (Normalized Innovation Squared) for measurement noise validation
- Residual autocorrelation analysis for whiteness testing
- Multi-page PDF QA report generation with summary statistics and diagnostic plots
- Tufte/Gelman-styled plotting utilities (color-blind safe palette)

#### CLI

- `trodestrack smooth` — offline filtering + RTS/sigma-point smoothing
- `trodestrack online` — forward-pass-only filtering for real-time use
- `trodestrack report` — PDF QA report generation from filter outputs
- `--version` flag and comprehensive help text with usage examples

#### Visualization

- Diagnostic video generation with composable matplotlib artists
- Artist components: rat body, LED positions, filter uncertainty ellipses, IMU panels, error panels, NEES/residual panels, bias estimates, HUD overlay
- Frame interpolation for smooth video playback
- Parallel video writer support

#### Documentation

- MkDocs Material documentation site with dark/light mode
- Auto-generated API reference via mkdocstrings
- Getting Started guides: installation, quick start, Python API
- User Guide: state layouts, filter tuning, troubleshooting
- 8 worked examples covering simulation, filtering, smoothing, and QA reporting
- MathJax support for equations

#### Infrastructure

- GitHub Actions CI: multi-platform (Linux, macOS, Windows) x multi-Python (3.11, 3.12, 3.13) test matrix
- GitHub Actions PyPI publishing via OIDC trusted publishing (automatic on release)
- TestPyPI publishing for pre-releases
- GitHub Pages documentation deployment
- Pre-commit hooks: ruff linting/formatting, trailing whitespace, YAML validation, large file prevention
- Codecov integration for coverage tracking
- 531 tests with comprehensive coverage across all modules

### Development Sessions

Detailed session-by-session development notes are preserved in
[CHANGELOG.dev-sessions.md](CHANGELOG.dev-sessions.md) for historical reference.

[0.3.0]: https://github.com/edeno/trodestrack/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/edeno/trodestrack/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/edeno/trodestrack/releases/tag/v0.1.0
