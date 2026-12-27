"""An LED pair informs the state once, as a center and a heading."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chi2, norm

from trodestrack.models.ekf import EKFConfig, extended_kalman_filter
from trodestrack.models.filter_common import (
    FilterState,
    chi2_threshold,
    state_yaw,
)
from trodestrack.models.sensors.heading_pseudo import HeadingPseudoModel
from trodestrack.models.state_layout import get_layout
from trodestrack.models.ukf import UKFConfig, unscented_kalman_filter

SPACING = 0.04
ORIENTATION = "2d_cam_6dof_imu_orientation"

all_filters = pytest.mark.parametrize(
    ("run_filter", "config_class", "state_mode"),
    [
        pytest.param(extended_kalman_filter, EKFConfig, "2d_full", id="ekf"),
        pytest.param(
            extended_kalman_filter, EKFConfig, ORIENTATION, id="ekf-orientation"
        ),
        pytest.param(unscented_kalman_filter, UKFConfig, "2d_full", id="ukf"),
    ],
)
either_led_is_bad = pytest.mark.parametrize("bad_led", [0, 1], ids=["rear", "front"])


def _leds(
    center: np.ndarray, heading: np.ndarray, spacing: float = SPACING
) -> tuple[np.ndarray, np.ndarray]:
    """Rear and front LED positions, each ``(n_cam, 2)``."""

    half = 0.5 * spacing * np.column_stack([np.cos(heading), np.sin(heading)])
    return center - half, center + half


def _prior(state_mode: str, *, position_var: float, yaw_var: float) -> FilterState:
    """A rat at the origin facing +x, uncertain in position and yaw only."""

    layout = get_layout(state_mode)
    mean = np.zeros(layout.n)
    cov = 1e-8 * np.eye(layout.n)
    cov[layout.pos_idx[0], layout.pos_idx[0]] = position_var
    cov[layout.pos_idx[1], layout.pos_idx[1]] = position_var
    if layout.has_heading_2d:
        cov[layout.heading_idx, layout.heading_idx] = yaw_var
    else:
        w_idx, z_idx = layout.heading_idx[0], layout.heading_idx[3]
        mean[w_idx] = 1.0
        cov[z_idx, z_idx] = yaw_var / 4.0
    return FilterState(jnp.asarray(mean), jnp.asarray(cov))


def _filter(
    run_filter: Callable[..., Any],
    config: Any,
    led1: np.ndarray,
    led2: np.ndarray,
    prior: FilterState,
    confidence: np.ndarray | None = None,
) -> Any:
    """Filter LED positions of a rat whose IMU reports rest."""

    n_cam = len(led1)
    t_cam = np.arange(n_cam) / 30.0
    t_imu = np.arange(4 * n_cam + 1) / 120.0
    n_channels = 6 if config.state_mode == ORIENTATION else 3
    imu = np.zeros((t_imu.size, n_channels))
    if n_channels == 6:
        imu[:, 5] = 9.81
    return run_filter(
        config,
        t_imu,
        imu,
        t_cam,
        led1,
        led2,
        np.ones(n_cam, dtype=bool),
        initial_state=prior,
        conf_cam=confidence,
    )


def _run(
    run_filter: Callable[..., Any],
    config: Any,
    led1: np.ndarray,
    led2: np.ndarray,
    prior: FilterState,
    confidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return position, position variance, yaw, and yaw variance per frame."""

    layout = get_layout(config.state_mode)
    result = _filter(run_filter, config, led1, led2, prior, confidence)
    means, covs = result.filtered_means, result.filtered_covariances

    def yaw(state: jnp.ndarray) -> jnp.ndarray:
        return state_yaw(state, layout)

    gradient = jax.vmap(jax.grad(yaw))(means)
    yaw_var = jnp.einsum("ni,nij,nj->n", gradient, covs, gradient)
    return (
        np.asarray(means[:, :2]),
        np.asarray(covs[:, 0, 0]),
        np.asarray(jax.vmap(yaw)(means)),
        np.asarray(yaw_var),
    )


@all_filters
def test_pair_informs_heading_and_position_once(
    run_filter, config_class, state_mode
) -> None:
    """One frame adds one heading and one center's worth of information."""

    config = config_class(
        state_mode=state_mode,
        led_distance=SPACING,
        measurement_noise_pos=0.005**2,
        measurement_noise_heading=0.05**2,
        enable_zupt=False,
    )
    prior = _prior(state_mode, position_var=0.02**2, yaw_var=0.2**2)

    _, position_var, _, yaw_var = _run(
        run_filter, config, *_leds(np.zeros((1, 2)), np.zeros(1)), prior
    )

    expected_yaw_var = 1.0 / (1.0 / 0.2**2 + 1.0 / 0.05**2)
    expected_position_var = 1.0 / (1.0 / 0.02**2 + 2.0 / 0.005**2)
    assert yaw_var[0] == pytest.approx(expected_yaw_var, rel=0.02)
    # The solver's fixed jitter adds up to 2e-6 m²; using the pair twice would
    # remove 6e-6 m².
    assert position_var[0] == pytest.approx(expected_position_var, abs=2.5e-6)


@all_filters
@pytest.mark.parametrize(
    ("shift_m", "turn_rad"),
    [(1.0, 0.8), (0.0, np.pi)],
    ids=["reflection", "swapped_labels"],
)
def test_rejected_pair_leaves_heading_alone(
    run_filter, config_class, state_mode, shift_m: float, turn_rad: float
) -> None:
    center, heading = np.zeros((40, 2)), np.zeros(40)
    outlier = np.arange(40) == 30
    center[outlier, 0] = shift_m
    heading[outlier] = turn_rad
    config = config_class(
        state_mode=state_mode, led_distance=SPACING, use_mahalanobis_gating=True
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    position, _, yaw, _ = _run(run_filter, config, *_leds(center, heading), prior)

    assert np.abs(yaw[30]) < np.deg2rad(1.0)
    assert np.linalg.norm(position[30]) < 1e-3


@all_filters
def test_low_confidence_weakens_the_heading(
    run_filter, config_class, state_mode
) -> None:
    """Position noise scales as 1 / confidence, so heading noise must as well."""

    config = config_class(state_mode=state_mode, led_distance=SPACING)
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)
    leds = _leds(np.zeros((1, 2)), np.zeros(1))

    _, _, _, yaw_var = _run(
        run_filter, config, *leds, prior, confidence=np.full((1, 4), 0.1)
    )

    expected = 1.0 / (1.0 / 0.1**2 + 0.1 / config.measurement_noise_heading)
    assert yaw_var[0] == pytest.approx(expected, rel=0.03)


@all_filters
def test_center_follows_the_more_confident_led(
    run_filter, config_class, state_mode
) -> None:
    led1, led2 = _leds(np.zeros((1, 2)), np.zeros(1))
    led2 = led2 + np.array([0.0, 0.004])  # displaced sideways, and not trusted
    config = config_class(state_mode=state_mode, led_distance=SPACING)
    prior = _prior(state_mode, position_var=0.05**2, yaw_var=0.02**2)

    position, _, _, _ = _run(
        run_filter,
        config,
        led1,
        led2,
        prior,
        confidence=np.array([[1.0, 1.0, 0.01, 0.01]]),
    )

    assert np.linalg.norm(position[0]) < 5e-4


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
def test_implausible_spacing_informs_position_only(
    run_filter, config_class, state_mode
) -> None:
    center, heading = np.array([[0.01, 0.0]]), np.array([0.5])
    config = config_class(state_mode=state_mode, led_distance=SPACING)
    prior = _prior(state_mode, position_var=0.05**2, yaw_var=0.3**2)

    position, _, yaw, yaw_var = _run(
        run_filter, config, *_leds(center, heading, spacing=2.0 * SPACING), prior
    )

    np.testing.assert_allclose(position[0], center[0], atol=5e-4)
    assert abs(yaw[0]) < 1e-4
    assert yaw_var[0] == pytest.approx(0.3**2, rel=0.01)


@all_filters
def test_implausible_heading_does_not_discard_the_position(
    run_filter, config_class, state_mode
) -> None:
    """Swapped labels reverse the heading but leave the center where it was."""

    center, heading = np.array([[0.02, 0.0]]), np.array([np.pi])
    config = config_class(
        state_mode=state_mode, led_distance=SPACING, use_mahalanobis_gating=True
    )
    prior = _prior(state_mode, position_var=0.05**2, yaw_var=0.05**2)

    position, _, yaw, _ = _run(run_filter, config, *_leds(center, heading), prior)

    np.testing.assert_allclose(position[0], center[0], atol=1e-3)
    assert abs(yaw[0]) < 1e-4


@all_filters
def test_heading_within_led_position_noise_is_not_an_outlier(
    run_filter, config_class, state_mode
) -> None:
    """LEDs 4 cm apart that are each off by 5 mm turn the heading by 0.18 rad.

    A smaller heading noise only says how much weight the heading gets.
    """
    heading = np.array([0.3])
    config = config_class(
        state_mode=state_mode,
        led_distance=SPACING,
        measurement_noise_pos=0.005**2,
        measurement_noise_heading=0.02**2,
        use_mahalanobis_gating=True,
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.02**2)

    _, _, yaw, _ = _run(run_filter, config, *_leds(np.zeros((1, 2)), heading), prior)

    assert yaw[0] == pytest.approx(0.5 * heading[0], rel=0.03)


@pytest.mark.parametrize("dof", [1, 2, 4])
@pytest.mark.parametrize("probability", [0.95, 0.975, 0.99, 0.997])
def test_gate_thresholds_match_the_chi2_distribution(
    dof: int, probability: float
) -> None:
    assert float(chi2_threshold(dof, probability)) == pytest.approx(
        chi2.ppf(probability, dof), rel=1e-3
    )


def _assert_same_estimates(result: Any, expected: Any) -> None:
    for name in ("filtered_means", "filtered_covariances", "marginal_loglik"):
        np.testing.assert_allclose(
            getattr(result, name), getattr(expected, name), rtol=1e-6, atol=1e-8
        )


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
@either_led_is_bad
@pytest.mark.parametrize("shift_m", [(0.06, 0.0), (0.0, 0.08), (0.15, 0.0)])
def test_reflection_of_one_led_equals_a_hidden_led(
    run_filter, config_class, state_mode, shift_m: tuple[float, float], bad_led: int
) -> None:
    """LEDs further apart than they can be mean that one of them is not an LED.

    The rat starts to walk while one LED is reflected, so only the other one shows
    where it goes.
    """
    n_cam = 90
    reflected = (np.arange(n_cam) >= 30) & (np.arange(n_cam) < 75)
    speed = np.clip((np.arange(n_cam) - 30) / 15.0, 0.0, 1.0) * 0.2
    center = np.column_stack([np.zeros(n_cam), np.cumsum(speed) / 30.0])
    leds = list(_leds(center, np.zeros(n_cam)))
    hidden, reflection = leds.copy(), leds.copy()
    hidden[bad_led] = np.where(reflected[:, None], np.nan, leds[bad_led])
    outward = np.array(shift_m) * (1.0 if bad_led == 1 else -1.0)
    reflection[bad_led] = leds[bad_led] + np.where(reflected[:, None], outward, 0.0)
    config = config_class(
        state_mode=state_mode, led_distance=SPACING, enable_zupt=False
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)
    confidence = np.tile([1.0, 1.0, 0.8, 0.8], (n_cam, 1))

    result = _filter(run_filter, config, *reflection, prior, confidence)

    rejected = np.asarray(result.led_rejected)
    np.testing.assert_array_equal(rejected[:, bad_led], reflected)
    assert not rejected[:, 1 - bad_led].any()
    assert not np.asarray(result.camera_rejected).any()
    _assert_same_estimates(
        result, _filter(run_filter, config, *hidden, prior, confidence)
    )


@either_led_is_bad
def test_iterated_update_never_returns_to_the_ignored_led(bad_led: int) -> None:
    leds = list(_leds(np.array([[0.0, 0.01]]), np.zeros(1)))
    hidden, reflection = leds.copy(), leds.copy()
    hidden[bad_led] = np.full((1, 2), np.nan)
    reflection[bad_led] = leds[bad_led] + np.array([0.0, 0.2])
    config = EKFConfig(state_mode="2d_full", led_distance=SPACING, num_iter=3)
    prior = _prior("2d_full", position_var=0.01**2, yaw_var=0.1**2)

    result, expected = (
        _filter(extended_kalman_filter, config, *seen, prior)
        for seen in (reflection, hidden)
    )

    assert result.led_rejected[0, bad_led]
    _assert_same_estimates(result, expected)


@all_filters
def test_mirrored_led_does_not_make_a_walking_rat_rest(
    run_filter, config_class, state_mode
) -> None:
    """The mean of an LED and its mirror image stands still when the rat walks."""

    n_cam = 120
    is_mirrored = np.arange(n_cam) >= 30
    center = np.zeros((n_cam, 2))
    center[:, 1] = 0.3 * np.maximum(np.arange(n_cam) - 15, 0) / 30.0
    led1, led2 = _leds(center, np.zeros(n_cam))
    mirrored = np.column_stack([np.full(n_cam, 0.25), 2 * center[30, 1] - center[:, 1]])
    led2 = np.where(is_mirrored[:, None], mirrored, led2)
    config = config_class(state_mode=state_mode, led_distance=SPACING, enable_zupt=True)
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    with pytest.warns(UserWarning, match="led_distance"):
        result = _filter(run_filter, config, led1, led2, prior)

    error = np.linalg.norm(np.asarray(result.filtered_means)[:, :2] - center, axis=1)
    assert error[is_mirrored].max() < 0.01


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
@pytest.mark.parametrize(
    ("center", "spacing", "position_sd"),
    [((0.05, 0.0), 0.15, 0.5), ((0.0, 1.0), 0.15, 0.01), ((0.0, 0.0), 0.3, 0.01)],
    ids=["fits_both", "fits_neither", "fits_only_their_center"],
)
def test_impossible_pair_is_skipped_unless_one_led_stands_out(
    run_filter,
    config_class,
    state_mode,
    center: tuple[float, float],
    spacing: float,
    position_sd: float,
) -> None:
    led1, led2 = _leds(np.array([center]), np.zeros(1), spacing=spacing)
    config = config_class(state_mode=state_mode, led_distance=SPACING)
    prior = _prior(state_mode, position_var=position_sd**2, yaw_var=0.1**2)

    result = _filter(run_filter, config, led1, led2, prior)

    assert np.asarray(result.camera_rejected).all()
    assert not np.asarray(result.led_rejected).any()
    np.testing.assert_allclose(result.filtered_means[0, :2], 0.0, atol=1e-6)


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
def test_rat_is_found_again_although_one_led_is_reflected(
    run_filter, config_class, state_mode
) -> None:
    """If neither LED fits, the estimate is wrong, not only the reflected LED."""

    n_cam = 120
    has_moved = np.arange(n_cam) >= 30
    center = np.where(has_moved[:, None], [0.0, 0.5], 0.0)
    led1, led2 = _leds(center, np.zeros(n_cam))
    led2 = led2 + np.where(has_moved[:, None], [0.0, 0.4], 0.0)
    config = config_class(state_mode=state_mode, led_distance=SPACING)
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    result = _filter(run_filter, config, led1, led2, prior)

    error = np.linalg.norm(np.asarray(result.filtered_means)[:, :2] - center, axis=1)
    assert error[60:].max() < 0.02
    assert np.asarray(result.led_rejected)[60:, 1].all()


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
@pytest.mark.parametrize("probability", [0.99, 0.999])
def test_single_led_is_judged_with_two_degrees_of_freedom(
    run_filter, config_class, state_mode, probability: float
) -> None:
    """LED2 is implausible at a level of 0.997, LED1 on the other side is not."""

    noise_var = position_var = 0.01**2
    distance = np.sqrt(chi2.ppf(probability, 2) * (noise_var + position_var))
    led1, led2 = np.array([[-0.015, -0.03]]), np.array([[0.015, distance]])
    config = config_class(
        state_mode=state_mode, led_distance=0.03, measurement_noise_pos=noise_var
    )
    prior = _prior(state_mode, position_var=position_var, yaw_var=1e-8)

    result = _filter(run_filter, config, led1, led2, prior)

    is_implausible = probability > config.mahalanobis_threshold_prob
    assert np.asarray(result.led_rejected).tolist() == [[False, is_implausible]]


@all_filters
def test_possible_pair_never_loses_an_led(run_filter, config_class, state_mode) -> None:
    """Only LED2 is far from its prediction, because the rat moved and turned."""

    leds = _leds(np.array([[0.0, 0.04]]), np.array([0.7]))
    config = config_class(state_mode=state_mode, led_distance=SPACING)
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    result = _filter(run_filter, config, *leds, prior)

    assert not np.asarray(result.led_rejected).any()
    assert not np.asarray(result.camera_rejected).any()


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
def test_no_led_is_ignored_without_the_outlier_check(
    run_filter, config_class, state_mode
) -> None:
    led1, led2 = _leds(np.zeros((1, 2)), np.zeros(1))
    led2 = led2 + np.array([0.0, 0.2])
    config = config_class(
        state_mode=state_mode, led_distance=SPACING, use_mahalanobis_gating=False
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    result = _filter(run_filter, config, led1, led2, prior)

    assert not np.asarray(result.led_rejected).any()
    # Drawn toward the center of the two at 0.1 m
    assert result.filtered_means[0, 1] > 0.05


@pytest.mark.filterwarnings("ignore:.*led_distance:UserWarning")
@all_filters
def test_foreshortened_pair_still_shows_the_position(
    run_filter, config_class, state_mode
) -> None:
    """A tilted head brings the LEDs closer together in the image."""

    center, heading = np.zeros((60, 2)), np.zeros(60)
    center[30:, 0] = 0.01
    led1, led2 = _leds(center, heading, spacing=0.3 * SPACING)
    config = config_class(
        state_mode=state_mode, led_distance=SPACING, use_mahalanobis_gating=True
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    result = _filter(run_filter, config, led1, led2, prior)

    assert not np.asarray(result.camera_rejected).any()
    assert np.asarray(result.filtered_means)[-1, 0] == pytest.approx(0.01, abs=2e-3)


@all_filters
def test_wrong_led_distance_is_reported(run_filter, config_class, state_mode) -> None:
    """Without a plausible spacing no pair shows a heading, which is easy to miss."""

    leds = _leds(np.zeros((30, 2)), np.zeros(30), spacing=0.06)
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    with pytest.warns(UserWarning, match=r"led_distance.*0\.060"):
        _filter(
            run_filter,
            config_class(state_mode=state_mode, led_distance=SPACING),
            *leds,
            prior,
        )


@all_filters
@pytest.mark.parametrize(
    "settings",
    [
        {"led_distance": 0.06},
        {"led_distance": None},
        {"led_distance": SPACING, "use_heading_measurement": False},
    ],
    ids=["right", "estimated", "heading_not_used"],
)
def test_harmless_led_distance_is_not_reported(
    run_filter, config_class, state_mode, settings: dict[str, Any]
) -> None:
    led1, led2 = _leds(np.zeros((30, 2)), np.zeros(30), spacing=0.06)
    led2[:10] *= 3.0  # some reflections are normal
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _filter(
            run_filter,
            config_class(state_mode=state_mode, **settings),
            led1,
            led2,
            prior,
        )


@pytest.mark.parametrize("shape", [(3, 4), (30, 2), (30,)])
def test_heading_model_refuses_misshapen_confidence(shape: tuple[int, ...]) -> None:
    """JAX would silently reuse the last row or broadcast."""

    leds = _leds(np.zeros((30, 2)), np.zeros(30))

    with pytest.raises(ValueError, match="conf_all"):
        HeadingPseudoModel(
            EKFConfig(led_distance=SPACING),
            get_layout("2d_full"),
            *leds,
            conf_all=np.ones(shape),
        )


@all_filters
def test_two_positions_still_correct_the_heading(
    run_filter, config_class, state_mode
) -> None:
    """Without the heading measurement a pair is used as two positions."""

    config = config_class(
        state_mode=state_mode,
        led_distance=SPACING,
        use_heading_measurement=False,
        enable_zupt=False,
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    _, _, yaw, _ = _run(
        run_filter, config, *_leds(np.zeros((60, 2)), np.full(60, 0.3)), prior
    )

    assert yaw[-1] == pytest.approx(0.3, abs=0.1)


@all_filters
@pytest.mark.parametrize("leds_seen", ["both", "led1", "led2"])
@pytest.mark.parametrize(("distance_sq", "is_rejected"), [(10.0, False), (13.5, True)])
def test_position_is_judged_with_two_degrees_of_freedom(
    run_filter,
    config_class,
    state_mode,
    leds_seen: str,
    distance_sq: float,
    is_rejected: bool,
) -> None:
    """The threshold is 11.6 for a center or one LED; for four it would be 16."""

    noise_pos, prior_var = 0.01**2, 0.02**2
    center_noise = noise_pos / 2.0 if leds_seen == "both" else noise_pos
    offset = np.sqrt(distance_sq * (prior_var + center_noise))
    led1, led2 = _leds(np.array([[offset, 0.0]]), np.zeros(1))
    if leds_seen == "led1":
        led2[:] = np.nan
    elif leds_seen == "led2":
        led1[:] = np.nan
    config = config_class(
        state_mode=state_mode,
        led_distance=SPACING,
        measurement_noise_pos=noise_pos,
        use_mahalanobis_gating=True,
    )
    prior = _prior(state_mode, position_var=prior_var, yaw_var=0.01**2)

    result = _filter(run_filter, config, led1, led2, prior)

    assert bool(result.camera_rejected[0]) is is_rejected


@all_filters
def test_likelihood_is_that_of_the_center_and_the_heading(
    run_filter, config_class, state_mode
) -> None:
    noise_pos, noise_heading = 0.005**2, 0.1**2
    position_var, yaw_var = 0.02**2, 0.1**2
    center, heading = np.array([[0.01, -0.02]]), np.array([0.15])
    config = config_class(
        state_mode=state_mode,
        led_distance=SPACING,
        measurement_noise_pos=noise_pos,
        measurement_noise_heading=noise_heading,
        enable_zupt=False,
    )
    prior = _prior(state_mode, position_var=position_var, yaw_var=yaw_var)

    result = _filter(run_filter, config, *_leds(center, heading), prior)

    expected = norm.logpdf(
        center[0], scale=np.sqrt(position_var + noise_pos / 2.0)
    ).sum() + norm.logpdf(heading[0], scale=np.sqrt(yaw_var + noise_heading))
    assert result.marginal_loglik == pytest.approx(expected, abs=0.05)


@all_filters
def test_rejected_frame_is_stored_as_predicted(
    run_filter, config_class, state_mode
) -> None:
    """The doubt after a rejection only shows in the next prediction."""

    center = np.zeros((40, 2))
    center[30] = [0.0, 1.0]
    config = config_class(
        state_mode=state_mode, led_distance=SPACING, use_mahalanobis_gating=True
    )
    prior = _prior(state_mode, position_var=0.01**2, yaw_var=0.1**2)

    result = _filter(run_filter, config, *_leds(center, np.zeros(40)), prior)

    assert bool(result.camera_rejected[30])
    np.testing.assert_array_equal(result.filtered_means[30], result.predicted_means[30])
    np.testing.assert_array_equal(
        result.filtered_covariances[30], result.predicted_covariances[30]
    )
    vx = get_layout(state_mode).vel_idx[0]
    assert (
        result.predicted_covariances[31, vx, vx]
        > 10.0 * result.filtered_covariances[30, vx, vx]
    )
