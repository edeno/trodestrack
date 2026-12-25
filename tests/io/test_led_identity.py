"""Tests for persistent LED identity correction."""

from __future__ import annotations

import numpy as np

from trodestrack.config import LedIdentityConfig
from trodestrack.io.led_identity import resolve_led_identity


def test_auto_led_identity_corrects_persistent_swap():
    """The DP should recover a contiguous swapped segment."""

    n = 30
    t_cam = np.arange(n, dtype=float) / 30.0
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1_true = center - np.array([0.02, 0.0])
    led2_true = center + np.array([0.02, 0.0])
    led1_obs = led1_true.copy()
    led2_obs = led2_true.copy()
    led1_obs[10:20], led2_obs[10:20] = led2_true[10:20], led1_true[10:20]
    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1_obs,
        led2_obs,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto", transition_penalty=0.25),
    )

    assert np.array_equal(
        corrected.swapped, np.r_[np.zeros(10), np.ones(10), np.zeros(10)].astype(bool)
    )
    np.testing.assert_allclose(corrected.led1, led1_true)
    np.testing.assert_allclose(corrected.led2, led2_true)


def test_auto_led_identity_carries_dropout_frames_unchanged():
    """Missing dual-LED frames should not crash or invent finite positions."""

    n = 12
    t_cam = np.arange(n, dtype=float) / 30.0
    led1 = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led2 = led1 + np.array([0.04, 0.0])
    mask = np.ones(n, dtype=bool)
    mask[5] = False
    led1[5] = np.nan
    led2[5] = np.nan

    corrected = resolve_led_identity(
        t_cam,
        led1,
        led2,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto"),
    )

    assert not corrected.swapped[5]
    assert np.isnan(corrected.led1[5]).all()
    assert np.isnan(corrected.led2[5]).all()


def test_single_led_frames_inside_swapped_interval_are_relabeled():
    """Single-LED frames must inherit the surrounding swap state.

    Probe scenario: a global swap with ``initial_state='swapped'``,
    where frame 2 is single-LED only. The previous implementation
    only swapped frames where ``dual_valid`` was True, so the
    single-LED middle frame stayed in ``corrected.led1`` instead
    of moving to ``corrected.led2``. With state propagated to all
    frames, the single-LED frame is correctly relabeled.
    """

    n = 5
    t_cam = np.arange(n, dtype=float) / 30.0
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1_true = center - np.array([0.02, 0.0])
    led2_true = center + np.array([0.02, 0.0])

    # Whole session is swapped relative to physical truth.
    led1_obs = led2_true.copy()
    led2_obs = led1_true.copy()
    # Frame 2 has only LED1 visible (in swapped labels). Physically
    # this single observation belongs at LED2.
    led2_obs[2] = np.nan
    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1_obs,
        led2_obs,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto", initial_state="swapped"),
    )

    # Every frame should be flagged as swapped.
    assert corrected.swapped.all()
    # The single-LED frame's finite observation moves from led1 to led2.
    assert np.isnan(corrected.led1[2]).all()
    np.testing.assert_allclose(corrected.led2[2], led1_obs[2])
    # Diagnostic count includes only dual-LED frames, not single-LED.
    assert corrected.diagnostics["dual_led_frame_count"] == 4


def test_swap_boundary_during_single_led_dropout_uses_position_evidence():
    """A swap that starts during a single-LED dropout must be detected.

    Probe scenario: dual_valid=[T,T,F,F,T,T] with the swap actually
    starting at frame 2 (the first single-LED frame). The earlier
    pure-carry-forward extension always assigned the leading
    single-LED frames the previous dual-LED state, so the swap
    boundary moved silently to the next dual-LED anchor — feeding
    mislabeled single-LED partial observations into the EKF.

    Each gap frame's finite observation should now be compared to
    the interpolated physical-LED1 / physical-LED2 trajectories
    under the prev and next anchor states; the closer interpretation
    wins. With LED-spacing 0.04 m and the swap at frame 2, the
    observed LED1 in frames 2-3 is far from physical LED1's
    expected path under "state stays 0" but lies on physical LED2's
    path, so the corrector flips frames 2-3 to state 1.
    """

    n = 6
    t_cam = np.arange(n, dtype=float) / 30.0
    # Center moves linearly along x so each physical LED has a
    # smooth track. Spacing is 0.04 m along x.
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1_phys = center - np.array([0.02, 0.0])
    led2_phys = center + np.array([0.02, 0.0])

    # Build observed labels: swap starts at frame 2.
    led1_obs = led1_phys.copy()
    led2_obs = led2_phys.copy()
    led1_obs[2:], led2_obs[2:] = led2_phys[2:].copy(), led1_phys[2:].copy()
    # Frames 2-3 are single-LED only (only the observed-LED1 slot).
    led2_obs[2:4] = np.nan

    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1_obs,
        led2_obs,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(
            mode="auto",
            initial_state="original",
            transition_penalty=0.5,
        ),
    )

    expected = np.array([False, False, True, True, True, True])
    np.testing.assert_array_equal(corrected.swapped, expected)
    # Frames 2-3 should now have the observed (single-LED) value
    # routed to the LED2 slot (since state=1 swaps the labels);
    # corrected.led1[2:4] should be NaN.
    assert np.isnan(corrected.led1[2:4]).all()
    np.testing.assert_allclose(corrected.led2[2:4], led1_obs[2:4])


def test_swap_boundary_ending_during_single_led_dropout_uses_position_evidence():
    """A swap that *ends* during a single-LED dropout must also be detected.

    Mirror of ``test_swap_boundary_during_single_led_dropout_uses_position_evidence``.
    Probe scenario: ``dual_valid=[T,T,F,F,T,T]`` with the swap
    ending at frame 2 (the gap frames are no longer swapped). With
    ``initial_state='swapped'`` the prev anchor state is 1 and the
    next anchor state is 0, so the position-evidence branch must
    flip frames 2-3 from carry-forward state 1 down to state 0.
    """

    n = 6
    t_cam = np.arange(n, dtype=float) / 30.0
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1_phys = center - np.array([0.02, 0.0])
    led2_phys = center + np.array([0.02, 0.0])

    # Build observed labels: swap ends at frame 2 (frames 0-1 are
    # observed in swapped order, frames 2+ in physical order).
    led1_obs = led2_phys.copy()
    led2_obs = led1_phys.copy()
    led1_obs[2:], led2_obs[2:] = led1_phys[2:].copy(), led2_phys[2:].copy()
    # Frames 2-3 single-LED only (observed-LED1 slot finite).
    led2_obs[2:4] = np.nan

    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1_obs,
        led2_obs,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(
            mode="auto",
            initial_state="swapped",
            transition_penalty=0.5,
        ),
    )

    expected = np.array([True, True, False, False, False, False])
    np.testing.assert_array_equal(corrected.swapped, expected)
    # In frames 2-3 the observed-LED1 finite slot stays in led1
    # (state=0 = no swap), so corrected.led1 carries the
    # observation and corrected.led2 stays NaN.
    np.testing.assert_allclose(corrected.led1[2:4], led1_obs[2:4])
    assert np.isnan(corrected.led2[2:4]).all()


def test_single_dual_led_frame_runs_dp_and_carries_forward():
    """A session with exactly one dual-LED anchor still produces a result.

    The DP runs on just that one frame (no transitions) and the
    surrounding single-LED / dropout frames carry that anchor's
    state. Diagnostics should report ``dual_led_frame_count == 1``.
    Without an explicit ``initial_state`` the global identity is
    ambiguous and the diagnostics flag that.
    """

    n = 5
    t_cam = np.arange(n, dtype=float) / 30.0
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1 = center - np.array([0.02, 0.0])
    led2 = center + np.array([0.02, 0.0])
    # Only frame 2 is dual-LED. Frames 0, 1, 3, 4 are single-LED
    # (LED1-only) — meaning still some position evidence available.
    led2[[0, 1, 3, 4]] = np.nan
    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1,
        led2,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto"),
    )

    assert corrected.diagnostics["dual_led_frame_count"] == 1
    assert corrected.diagnostics["global_identity_ambiguous"] is True
    # Without an explicit prior the DP will pick state 0 by default
    # for the single anchor (no transition cost forces a flip), so
    # nothing should be re-labeled.
    assert not corrected.swapped.any()


def test_long_pure_dropout_gap_does_not_crash_and_keeps_state():
    """A long pure-dropout gap (no single-LED data either) must
    not crash and must leave gap frames with the carry-forward
    state so the EKF sees them as dropouts.

    Pure-dropout gaps have no position evidence, so the
    ``_propagate_swap_states`` helper falls back to carry-forward.
    """

    n_dropout = 50
    pre = np.array([0.0, 0.033])
    post = np.array([0.033 * (n_dropout + 2), 0.033 * (n_dropout + 3)])
    t_cam = np.concatenate(
        [pre, np.linspace(pre[-1] + 0.033, post[0] - 0.033, n_dropout), post]
    )
    n = t_cam.size
    led1 = np.full((n, 2), np.nan)
    led2 = np.full((n, 2), np.nan)
    # Two dual-LED anchors at the start and end with the *same*
    # state (both unswapped here), so carry-forward is unambiguous
    # and the gap frames inherit state 0.
    led1[[0, 1, n - 2, n - 1]] = np.array([[0.0, 0.0], [0.01, 0.0]] * 2)
    led2[[0, 1, n - 2, n - 1]] = np.array([[0.04, 0.0], [0.05, 0.0]] * 2)
    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1,
        led2,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto", initial_state="original"),
    )

    assert not corrected.swapped.any()
    # Dropout frames stay NaN.
    assert np.isnan(corrected.led1[2 : n - 2]).all()
    assert np.isnan(corrected.led2[2 : n - 2]).all()
    assert corrected.diagnostics["dual_led_frame_count"] == 4


def test_initial_state_auto_global_reversal_emits_ambiguous_warning():
    """``initial_state='auto'`` cannot resolve a whole-session swap.

    The DP picks state 0 by default, so a globally swapped session
    silently passes through with the original (wrong) labels. The
    diagnostics must flag ``global_identity_ambiguous: True`` and
    include a message naming the workaround
    (``initial_state: original`` / ``swapped``) so users can see
    why the correction did nothing.
    """

    n = 20
    t_cam = np.arange(n, dtype=float) / 30.0
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1_true = center - np.array([0.02, 0.0])
    led2_true = center + np.array([0.02, 0.0])
    # Whole session is observed in swapped order.
    led1_obs = led2_true
    led2_obs = led1_true
    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1_obs,
        led2_obs,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto"),
    )

    assert not corrected.swapped.any(), (
        "auto mode cannot detect a whole-session reversal from continuity alone"
    )
    diag = corrected.diagnostics
    assert diag["global_identity_ambiguous"] is True
    assert diag["initial_state"] == "auto"
    assert "initial_state" in str(diag["message"])
    assert "'original'" in str(diag["message"])
    assert "'swapped'" in str(diag["message"])


def test_no_dual_led_frames_emits_diagnostic_message():
    """No-dual-LED sessions should record a clear ambiguity diagnostic.

    The earlier early-return only emitted ``{'mode': 'auto',
    'n_swapped': 0}``. Add ``dual_led_frame_count``,
    ``global_identity_ambiguous``, and a message so callers can see
    why correction did nothing.
    """

    n = 4
    t_cam = np.arange(n, dtype=float) / 30.0
    led1 = np.full((n, 2), np.nan)
    led2 = np.full((n, 2), np.nan)
    mask = np.ones(n, dtype=bool)

    corrected = resolve_led_identity(
        t_cam,
        led1,
        led2,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto"),
    )

    diag = corrected.diagnostics
    assert diag["dual_led_frame_count"] == 0
    assert diag["global_identity_ambiguous"] is True
    assert "no dual-LED frames" in str(diag["message"])
    assert not corrected.swapped.any()


def test_initial_swapped_prior_resolves_global_swap():
    """A whole-session swap needs an explicit initial identity prior."""

    n = 20
    t_cam = np.arange(n, dtype=float) / 30.0
    center = np.column_stack([0.01 * np.arange(n), np.zeros(n)])
    led1_true = center - np.array([0.02, 0.0])
    led2_true = center + np.array([0.02, 0.0])
    mask = np.ones(n, dtype=bool)

    ambiguous = resolve_led_identity(
        t_cam,
        led2_true,
        led1_true,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto"),
    )
    assert not ambiguous.swapped.any()
    assert ambiguous.diagnostics["global_identity_ambiguous"] is True
    np.testing.assert_allclose(ambiguous.led1, led2_true)
    np.testing.assert_allclose(ambiguous.led2, led1_true)

    corrected = resolve_led_identity(
        t_cam,
        led2_true,
        led1_true,
        mask,
        led_distance=0.04,
        config=LedIdentityConfig(mode="auto", initial_state="swapped"),
    )

    assert corrected.swapped.all()
    assert corrected.diagnostics["initial_state"] == "swapped"
    assert corrected.diagnostics["global_identity_ambiguous"] is False
    np.testing.assert_allclose(corrected.led1, led1_true)
    np.testing.assert_allclose(corrected.led2, led2_true)


FPS = 30.0
LED_DISTANCE_M = 0.04


def _led_pair(
    heading: np.ndarray, midpoint: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return correctly labelled LEDs, each ``(n_time, 2)``, for a heading."""

    if midpoint is None:
        midpoint = np.zeros((heading.size, 2))
    half = 0.5 * LED_DISTANCE_M * np.column_stack([np.cos(heading), np.sin(heading)])
    return midpoint - half, midpoint + half


def _resolve(
    led1: np.ndarray,
    led2: np.ndarray,
    *,
    t_imu: np.ndarray | None = None,
    gyro_z: np.ndarray | None = None,
    **config: object,
) -> np.ndarray:
    corrected = resolve_led_identity(
        np.arange(len(led1)) / FPS,
        led1,
        led2,
        np.isfinite(led1).all(axis=1) | np.isfinite(led2).all(axis=1),
        led_distance=LED_DISTANCE_M,
        config=LedIdentityConfig(mode="auto", **config),
        t_imu=t_imu,
        gyro_z=gyro_z,
    )
    return corrected.swapped


def test_auto_keeps_tracker_labels_on_clean_sessions():
    """Rounding error must not choose between the two whole-session labelings.

    Continuity costs are unchanged when every label is flipped, so without a
    preference for the tracker's labels a clean session is reversed at random.
    """

    n = 900
    reversed_seeds = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        heading = np.cumsum(rng.normal(0.0, 0.05, n))
        midpoint = np.cumsum(rng.normal(0.0, 0.003, (n, 2)), axis=0)
        led1, led2 = _led_pair(heading, midpoint)
        led1 = led1 + rng.normal(0.0, 0.001, (n, 2))
        led2 = led2 + rng.normal(0.0, 0.001, (n, 2))
        if _resolve(led1, led2).any():
            reversed_seeds.append(seed)

    assert reversed_seeds == []


def test_turn_during_dropout_is_not_a_swap():
    """A rat can turn 150 degrees while both LEDs are hidden for one second."""

    n = 300
    heading = np.zeros(n)
    hidden = slice(100, 130)
    heading[hidden] = np.linspace(0.0, np.deg2rad(150.0), 30)
    heading[130:] = np.deg2rad(150.0)
    led1, led2 = _led_pair(heading)
    led1[hidden] = np.nan
    led2[hidden] = np.nan

    assert not _resolve(led1, led2, initial_state="original").any()


def test_reflection_does_not_reverse_later_frames():
    """Frames with implausible LED spacing carry no identity evidence.

    LED2 locks onto a reflection behind the rat and returns through its side,
    so the apparent heading jumps by 180 degrees once and never jumps back.
    """

    n = 90
    led1, led2 = _led_pair(np.zeros(n))
    led2[40] = [-0.14, 0.0]
    led2[41] = [-0.02, -0.12]

    assert not _resolve(led1, led2, initial_state="original").any()


def test_transient_swap_is_corrected():
    """A swap that begins and ends is repaired over exactly its own frames."""

    n = 1800
    led1, led2 = _led_pair(0.5 * np.sin(np.arange(n) / FPS))
    is_swapped = np.zeros(n, dtype=bool)
    is_swapped[600:1200] = True
    observed1 = np.where(is_swapped[:, None], led2, led1)
    observed2 = np.where(is_swapped[:, None], led1, led2)

    np.testing.assert_array_equal(_resolve(observed1, observed2), is_swapped)


def test_one_unreturned_reversal_does_not_relabel_the_rest_of_the_session():
    """One ambiguous jump must not overrule minutes of tracker labels."""

    n = int(150 * FPS)
    heading = np.zeros(n)
    heading[300:] = np.pi
    led1, led2 = _led_pair(heading)

    assert not _resolve(led1, led2)[300:].any()
    assert not _resolve(led1, led2, initial_state="original").any()
    assert _resolve(led1, led2, initial_state="swapped").all()


def test_gyro_identifies_swap_across_a_dropout():
    """The gyro must be integrated over the gap, not sampled at its midpoint.

    The rat is still at the middle of the gap but has turned 180 degrees by its
    end, so only the integral separates a real turn from swapped labels.
    """

    n = 300
    t_imu = np.arange(0.0, n / FPS, 0.01)
    turning = ((t_imu >= 3.5) & (t_imu < 4.0)) | ((t_imu >= 5.0) & (t_imu < 5.5))
    gyro_z = np.where(turning, np.pi, 0.0)
    heading = np.interp(
        np.arange(n) / FPS, [3.5, 4.0, 5.0, 5.5], [0.0, np.pi / 2, np.pi / 2, np.pi]
    )
    led1, led2 = _led_pair(heading)
    hidden = slice(100, 170)
    after = slice(170, 300)

    for is_swapped in (False, True):
        observed1, observed2 = led1.copy(), led2.copy()
        if is_swapped:
            observed1[after], observed2[after] = led2[after], led1[after]
        observed1[hidden] = np.nan
        observed2[hidden] = np.nan
        swapped = _resolve(
            observed1,
            observed2,
            t_imu=t_imu,
            gyro_z=gyro_z,
            gyro_weight=5.0,
            initial_state="original",
        )
        assert not swapped[:100].any()
        assert (swapped[after] == is_swapped).all()
