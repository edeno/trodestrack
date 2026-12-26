"""Generic projected update primitives for EKF and UKF.

This module implements reusable update functions for EKF and UKF implementations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import lax

from trodestrack.models.filter_common import (
    FilterCoreConfig,
    FilterState,
    FrameRejection,
    apply_lifted_inverse,
    chi2_threshold,
    compute_nis_and_loglik,
    joseph_update,
    make_led_selector,
    normalize_state_orientation,
    psd_solve,
    symmetrize,
)

if TYPE_CHECKING:
    from trodestrack.models.sensors.heading_pseudo import HeadingPseudoModel
    from trodestrack.models.state_layout import StateLayout


def ekf_projected_update(
    state_prior: FilterState,
    innovation: jnp.ndarray,
    jacobian_H: jnp.ndarray,
    R_diag: jnp.ndarray,
    both_leds: bool | jnp.ndarray,
    only_led1: bool | jnp.ndarray,
    only_led2: bool | jnp.ndarray,
) -> tuple[FilterState, jnp.ndarray, jnp.ndarray]:
    """EKF measurement update with 4D→2D projection for single-LED observations.

    Implements the Joseph-form covariance update with lifted inverse operator to
    handle partial observations (single LED) without inflating measurement noise.
    Uses exact 2D/4D mathematics based on LED validity flags.

    Parameters
    ----------
    state_prior : FilterState
        Prior state with mean (n,) and covariance (n, n).
    innovation : jnp.ndarray
        Innovation vector (4,) in full measurement space [x1, y1, x2, y2] (m).
        Invalid components should be zero-filled to avoid NaN propagation.
    jacobian_H : jnp.ndarray
        Measurement Jacobian (4, n) evaluated at prior mean.
    R_diag : jnp.ndarray
        Diagonal entries of measurement noise covariance (4,) in m^2.
        May be confidence-scaled per dimension.
    both_leds : bool | jnp.ndarray
        True if both LEDs valid (4D update path).
    only_led1 : bool | jnp.ndarray
        True if only LED1 valid (2D update via projection).
    only_led2 : bool | jnp.ndarray
        True if only LED2 valid (2D update via projection).

    Returns
    -------
    state_posterior : FilterState
        Posterior state with updated mean and covariance.
    nis : jnp.ndarray
        Normalized Innovation Squared (scalar) in active subspace.
    log_likelihood : jnp.ndarray
        Gaussian log-likelihood (scalar) for this measurement.

    Notes
    -----
    **Algorithm:**

    1. Compute innovation covariance: S = H P H^T + R
    2. Apply lifted inverse: v = S_eff^{-1} @ innovation
       - 4D path: v = S^{-1} @ innovation (both LEDs)
       - 2D path: v = M^T (M S M^T)^{-1} (M @ innovation) (single LED)
    3. Update mean: m⁺ = m⁻ + (P H^T) @ v
    4. Joseph-form covariance: P⁺ = (I - K H_eff) P⁻ (I - K H_eff)^T + K R_eff K^T
       where (K, H_eff, R_eff) live in the active measurement subspace (4D if
       both LEDs are valid, 2D subspace via selector M otherwise).
    5. Compute NIS and log-likelihood in active subspace (2D or 4D)

    **Numerical Stability:**

    - Joseph form: covariance update is the sum of two structurally PSD terms
      (congruence of PSD prior + Gram of gain @ chol(R)), so the posterior
      stays PSD even when the prior is ill-conditioned or the innovation
      covariance is nearly singular. The equivalent subtraction form
      ``P - K S K^T`` can produce a small negative eigenvalue under the same
      conditions because floating-point cancellation propagates unchecked.
    - Single-LED case projects H and R into the 2D active subspace before
      applying Joseph so the closed-loop ``I - K H_eff`` has the right rank.
    - Symmetrization after covariance update to absorb any remaining
      floating-point asymmetry.

    **Parity Targets:**

    - Mean difference ≤ 1e-7
    - Covariance diagonal difference ≤ 1e-6
    - NIS and log-likelihood match within floating-point precision

    Examples
    --------
    >>> from trodestrack.models.filter_common import FilterState
    >>> import jax.numpy as jnp
    >>> # Prior state (8D)
    >>> mean_prior = jnp.zeros(8)
    >>> cov_prior = jnp.eye(8) * 0.01**2
    >>> state_prior = FilterState(mean=mean_prior, cov=cov_prior)
    >>>
    >>> # Measurement (4D camera)
    >>> innovation = jnp.array([0.01, 0.02, -0.01, 0.01])
    >>> H = jnp.zeros((4, 8))
    >>> H = H.at[:2, :2].set(jnp.eye(2))  # LED1 observes position
    >>> H = H.at[2:, :2].set(jnp.eye(2))  # LED2 observes position
    >>> R_diag = jnp.full(4, 0.005**2)
    >>>
    >>> # Update with both LEDs
    >>> state_post, nis, log_lik = ekf_projected_update(
    ...     state_prior, innovation, H, R_diag, True, False, False
    ... )
    >>> state_post.mean.shape
    (8,)
    >>> state_post.cov.shape
    (8, 8)
    """
    m_prior, P_prior = state_prior.mean, state_prior.cov
    n = P_prior.shape[0]

    # Innovation covariance S (always 4×4)
    HP = jacobian_H @ P_prior  # (4, n)
    R4 = jnp.diag(R_diag)  # (4, 4)
    S4 = HP @ jacobian_H.T + R4  # (4, 4)

    # Lifted inverse: v = S_eff^{-1} @ innovation
    # Automatically handles 2D/4D based on LED validity. Used for mean update
    # only; the Joseph covariance update works directly with (K, H_eff, R_eff)
    # in the active subspace.
    v = apply_lifted_inverse(S4, innovation, both_leds, only_led1, only_led2)

    # Kalman update (mean): δx = (P H^T) @ v
    PH_t = P_prior @ jacobian_H.T  # (n, 4)
    m_posterior = m_prior + PH_t @ v

    # Joseph form of the covariance update. Two branches:
    #   - Both LEDs valid: work in the full 4-D measurement space.
    #   - Single LED valid: project through selector M into 2-D subspace so
    #     that (I - K H_sub) has the correct rank-2 deflation.
    identity = jnp.eye(n)

    def joseph_4d() -> jnp.ndarray:
        K4 = psd_solve(S4, PH_t.T).T  # (n, 4)
        closed_loop = identity - K4 @ jacobian_H
        return closed_loop @ P_prior @ closed_loop.T + K4 @ R4 @ K4.T

    def joseph_2d() -> jnp.ndarray:
        M = make_led_selector(only_led1, only_led2)  # (2, 4)
        H_sub = M @ jacobian_H  # (2, n)
        R_sub = M @ R4 @ M.T  # (2, 2)
        S_sub = M @ S4 @ M.T  # (2, 2)
        PH_sub = PH_t @ M.T  # (n, 2)
        K_sub = psd_solve(S_sub, PH_sub.T).T  # (n, 2)
        closed_loop = identity - K_sub @ H_sub
        return closed_loop @ P_prior @ closed_loop.T + K_sub @ R_sub @ K_sub.T

    P_posterior = lax.cond(both_leds, joseph_4d, joseph_2d)
    P_posterior = symmetrize(P_posterior)

    # Compute exact NIS and log-likelihood in active subspace
    nis, log_likelihood = compute_nis_and_loglik(
        innovation, S4, both_leds, only_led1, only_led2
    )

    return FilterState(mean=m_posterior, cov=P_posterior), nis, log_likelihood


def ukf_projected_update(
    state_prior: FilterState,
    innovation: jnp.ndarray,
    S: jnp.ndarray,
    P_cross: jnp.ndarray,
    both_leds: bool | jnp.ndarray,
    only_led1: bool | jnp.ndarray,
    only_led2: bool | jnp.ndarray,
) -> tuple[FilterState, jnp.ndarray, jnp.ndarray]:
    """UKF measurement update with 4D→2D projection for single-LED observations.

    Implements the unscented Kalman filter update using sigma-point covariance
    reconstruction. Handles partial observations (single LED) via subspace
    projection without inflating measurement noise.

    Parameters
    ----------
    state_prior : FilterState
        Prior state with mean (n,) and covariance (n, n).
    innovation : jnp.ndarray
        Innovation vector (4,) in full measurement space [x1, y1, x2, y2] (m).
        Invalid components should be zero-filled.
    S : jnp.ndarray
        Innovation covariance (4, 4) in m^2, reconstructed from sigma points.
    P_cross : jnp.ndarray
        Cross-covariance between state and measurements (n, 4).
        Computed as Σ w_cov[i] * (state_dev[i] ⊗ meas_dev[i]).
    both_leds : bool | jnp.ndarray
        True if both LEDs valid (4D update path).
    only_led1 : bool | jnp.ndarray
        True if only LED1 valid (2D update via projection).
    only_led2 : bool | jnp.ndarray
        True if only LED2 valid (2D update via projection).

    Returns
    -------
    state_posterior : FilterState
        Posterior state with updated mean and covariance.
    nis : jnp.ndarray
        Normalized Innovation Squared (scalar) in active subspace.
    log_likelihood : jnp.ndarray
        Gaussian log-likelihood (scalar) for this measurement.

    Notes
    -----
    **Algorithm:**

    1. **Kalman gain computation:**
       - 4D path: K = P_cross @ S^{-1}
       - 2D path: K_sub = P_cross_sub @ S_sub^{-1}, then lift to 4D via M^T
    2. **Mean update:** m⁺ = m⁻ + K @ innovation_active
    3. **Covariance update:** P⁺ = P⁻ - (K L)(K L)^T with L L^T = S_active
       (Cholesky of the active-subspace innovation covariance). This is the
       square-root style equivalent of ``P⁻ - K S K^T`` -- algebraically the
       same in exact arithmetic, but the subtrahend is structurally symmetric
       PSD by construction (it is a Gram matrix), so floating-point rounding
       cannot introduce asymmetry into the subtrahend itself.
    4. **NIS and log-likelihood:** Computed in active subspace (2D or 4D)

    **Projection details:**

    - Single LED: Project to 2D subspace using selector matrix M (2, 4)
      - S_sub = M @ S @ M^T (2, 2)
      - P_cross_sub = P_cross @ M^T (n, 2)
      - K_sub = P_cross_sub @ S_sub^{-1} (n, 2)
      - Lift back: K = K_sub @ M (n, 4)

    - Both LEDs: Direct 4D update (no projection)

    **Numerical Stability:**

    - Symmetrization after covariance update
    - All branches return identical shapes for JAX tracing
    - Uses Cholesky-based solves for inversion
    - Unlike the EKF projected update, full Joseph form ``(I − K C) P (I − K C)^T
      + K R K^T`` is not used here because the UKF has no explicit measurement
      Jacobian. The statistical linearization ``C = P_cross^T P^{-1}`` would
      reintroduce an explicit inverse of the prior covariance, partially
      defeating the numerical improvement. The sqrt-style subtraction keeps
      the subtrahend PSD without that cost.

    **Parity Targets:**

    - Mean difference ≤ 1e-7
    - Covariance diagonal difference ≤ 1e-6
    - NIS and log-likelihood match within floating-point precision

    Examples
    --------
    >>> from trodestrack.models.filter_common import FilterState
    >>> import jax.numpy as jnp
    >>> # Prior state (8D)
    >>> mean_prior = jnp.zeros(8)
    >>> cov_prior = jnp.eye(8) * 0.01**2
    >>> state_prior = FilterState(mean=mean_prior, cov=cov_prior)
    >>>
    >>> # Innovation and covariances from sigma-point transform
    >>> innovation = jnp.array([0.01, 0.02, -0.01, 0.01])
    >>> S = jnp.eye(4) * 0.005**2  # Simplified
    >>> P_cross = jnp.zeros((8, 4))
    >>> P_cross = P_cross.at[:2, :2].set(cov_prior[:2, :2])  # Position→LED1
    >>>
    >>> # Update with both LEDs
    >>> state_post, nis, log_lik = ukf_projected_update(
    ...     state_prior, innovation, S, P_cross, True, False, False
    ... )
    >>> state_post.mean.shape
    (8,)
    """
    m_prior, P_prior = state_prior.mean, state_prior.cov

    # Kalman gain and covariance update using lifted subspace operator.
    # Project to active measurement subspace (2D or 4D) to avoid spurious
    # covariance reduction from missing observations:
    #   - Both LEDs: standard 4D update
    #   - Single LED: compute in 2D subspace, lift back to 4D
    # Each branch returns:
    #   K_lifted   (n, 4)  — gain applied to a 4-D lifted innovation
    #   innov_lift (4,)    — lifted innovation (zeros outside active subspace)
    #   subtrahend (n, n)  — structurally PSD Gram matrix (K_active @ L)(K_active @ L)^T
    #                        where L L^T = S_active. Replaces the less stable
    #                        direct product K @ S_active @ K^T.
    M = make_led_selector(only_led1, only_led2)  # (2, 4)
    # Jitter used in both branches to harden Cholesky for near-singular S.
    jitter_4 = 1e-12 * jnp.eye(4)
    jitter_2 = 1e-12 * jnp.eye(2)

    def compute_in_full_space():
        """Both LEDs valid: standard 4D update."""
        K_full = psd_solve(S, P_cross.T).T  # (n, 4)
        L = jnp.linalg.cholesky(symmetrize(S) + jitter_4)  # (4, 4)
        KL = K_full @ L  # (n, 4)
        subtrahend = KL @ KL.T  # (n, n), PSD by construction
        return K_full, innovation, subtrahend

    def compute_in_subspace():
        """Single LED valid: compute in 2D subspace, lift to 4D."""
        S_sub = M @ S @ M.T  # (2, 2)
        P_cross_sub = P_cross @ M.T  # (n, 2)
        innov_sub = M @ innovation  # (2,)

        K_sub = psd_solve(S_sub, P_cross_sub.T).T  # (n, 2)
        L_sub = jnp.linalg.cholesky(symmetrize(S_sub) + jitter_2)  # (2, 2)
        KL_sub = K_sub @ L_sub  # (n, 2)
        subtrahend = KL_sub @ KL_sub.T  # (n, n), PSD by construction

        K_lifted = K_sub @ M  # (n, 4) — only affects active dims
        innov_lifted = M.T @ innov_sub  # (4,)
        return K_lifted, innov_lifted, subtrahend

    K, innov_active, ksk_subtrahend = lax.cond(
        both_leds,
        compute_in_full_space,
        compute_in_subspace,
    )

    # Apply update in full n-dimensional state space
    m_posterior = m_prior + K @ innov_active
    P_posterior = P_prior - ksk_subtrahend
    P_posterior = symmetrize(P_posterior)

    # Compute exact NIS and log-likelihood in active subspace
    nis, log_likelihood = compute_nis_and_loglik(
        innovation, S, both_leds, only_led1, only_led2
    )

    return FilterState(mean=m_posterior, cov=P_posterior), nis, log_likelihood


def update_heading(
    state: FilterState,
    heading_model: HeadingPseudoModel,
    frame_idx: int,
    observation_is_valid: bool | jnp.ndarray,
    *,
    layout: StateLayout,
) -> tuple[FilterState, jnp.ndarray]:
    """Apply 1D heading pseudo-measurement update using heading model.

    Parameters
    ----------
    state : FilterState
        Current state (after position update).
    heading_model : HeadingPseudoModel
        Heading measurement model with preallocated frame data.
    frame_idx : int
        Current frame index.
    observation_is_valid : bool | jnp.ndarray
        Camera validity flag (False skips update entirely).
    layout : StateLayout
        State index mapping.

    Returns
    -------
    state : FilterState
        Updated state.
    log_likelihood : jnp.ndarray
        Heading measurement log-likelihood (scalar), zero if not updated.

    Notes
    -----
    Invalid heading geometry is skipped exactly. Large-R gating alone is not a
    no-op when heading covariance is large.
    """
    observation_flag = jnp.asarray(observation_is_valid, dtype=bool)

    def no_update(state_in: FilterState) -> tuple[FilterState, jnp.ndarray]:
        return state_in, jnp.array(0.0, dtype=state_in.mean.dtype)

    def do_update(state_in: FilterState) -> tuple[FilterState, jnp.ndarray]:
        use_heading = heading_model.use_measurement(frame_idx)

        def apply_update(state_valid: FilterState) -> tuple[FilterState, jnp.ndarray]:
            m, P = state_valid.mean, state_valid.cov

            # Get heading prediction from model
            h_pred_vec = heading_model.predict(m)  # (1,)

            # Get innovation from model (already angle-wrapped)
            innovation_vec = heading_model.innovation(frame_idx, h_pred_vec)  # (1,)
            innov = innovation_vec[0]

            # Get measurement covariance from model
            R_mat = heading_model.meas_cov(frame_idx)  # (1, 1)

            # Get Jacobian from model
            H = heading_model.jacobian(m)  # (1, n)

            # Innovation covariance (1x1 matrix)
            S = H @ P @ H.T + R_mat

            # Kalman gain (n, 1)
            K = psd_solve(S, H @ P).T

            # Mean update
            m_upd = m + (K @ jnp.array([[innov]])).ravel()

            # Wrap scalar heading or normalize quaternion after update
            m_upd = normalize_state_orientation(m_upd, layout)

            # Covariance update using Joseph form
            P_upd = joseph_update(P, K, H, R_mat)

            # Log-likelihood
            S_scalar = S[0, 0]
            log_lik = -0.5 * (
                jnp.log(2 * jnp.pi) + jnp.log(S_scalar) + innov**2 / S_scalar
            )

            return FilterState(m_upd, P_upd), log_lik

        return lax.cond(use_heading, apply_update, no_update, state_in)

    return lax.cond(observation_flag, do_update, no_update, state)


def _is_outlier(
    distance: jnp.ndarray, dof: jnp.ndarray | int, config: FilterCoreConfig
) -> jnp.ndarray:
    """Return whether the outlier check is on and rejects a squared distance."""
    threshold = chi2_threshold(dof, config.mahalanobis_threshold_prob)
    # Written so that a NaN distance is an outlier.
    return config.use_mahalanobis_gating & ~(distance < threshold)


def find_implausible_leds(
    innovation: jnp.ndarray,
    S: jnp.ndarray,
    config: FilterCoreConfig,
    *,
    both_leds: jnp.ndarray,
    heading_model: HeadingPseudoModel | None,
    frame_idx: int,
) -> jnp.ndarray:
    """Find the LEDs that do not fit the estimate in a pair that is too far apart.

    At least one LED of such a pair is probably a reflection. If only one does not
    fit, it is that one. If neither fits, the estimate is wrong as well.

    Parameters
    ----------
    innovation : jnp.ndarray
        Measured minus predicted ``[x1, y1, x2, y2]``, shape ``(4,)`` (m).
    S : jnp.ndarray
        Covariance of the innovation ``(4, 4)`` (m²).
    config : FilterCoreConfig
        Filter configuration with the gate settings.
    both_leds : jnp.ndarray
        Whether both LEDs are visible (boolean scalar).
    heading_model : HeadingPseudoModel | None
        Heading measurement, which knows the LED spacing. Without it the spacing is
        not checked.
    frame_idx : int
        Frame index.

    Returns
    -------
    jnp.ndarray
        Boolean ``(2,)``, LED1 first. Both are False if the outlier check is off, an
        LED is missing, the spacing is possible, or both LEDs fit.
    """
    if heading_model is None:
        return jnp.zeros(2, dtype=bool)
    residuals = innovation.reshape(2, 2)
    covariances = jnp.stack([S[:2, :2], S[2:, 2:]])
    distances = jax.vmap(lambda r, cov: r @ psd_solve(cov, r))(residuals, covariances)
    return (
        _is_outlier(distances, 2, config)
        & both_leds
        & heading_model.leds_too_far_apart(frame_idx)
    )


def finish_camera_update(
    prior: FilterState,
    updated: FilterState,
    nis: jnp.ndarray,
    log_lik: jnp.ndarray,
    config: FilterCoreConfig,
    *,
    dof: jnp.ndarray,
    both_leds: jnp.ndarray,
    implausible_leds: jnp.ndarray,
    heading_model: HeadingPseudoModel | None,
    frame_idx: int,
) -> tuple[FilterState, jnp.ndarray, FrameRejection]:
    """Judge a position update, then judge and add the heading of the LED pair.

    The positions are judged first: if they are rejected, the heading is not used
    either. A heading rejected on its own, as after a label swap, leaves the
    position update in place.

    Parameters
    ----------
    prior : FilterState
        Predicted state, mean ``(n,)`` and covariance ``(n, n)``.
    updated : FilterState
        State after the position update.
    nis : jnp.ndarray
        Squared Mahalanobis distance of the positions (scalar).
    log_lik : jnp.ndarray
        Log-likelihood of the positions (scalar).
    config : FilterCoreConfig
        Filter configuration with the gate settings.
    dof : jnp.ndarray
        Degrees of freedom of ``nis`` (integer scalar).
    both_leds : jnp.ndarray
        Whether both LEDs are visible (boolean scalar).
    implausible_leds : jnp.ndarray
        Result of ``find_implausible_leds`` ``(2,)``. If one is True, the position
        update must have used the other LED only.
    heading_model : HeadingPseudoModel | None
        Heading measurement, None if the pair was used as two positions.
    frame_idx : int
        Frame index.

    Returns
    -------
    state : FilterState
        Updated state, or the predicted one if the frame was rejected.
    log_likelihood : jnp.ndarray
        Log-likelihood of what was used (scalar).
    rejection : FrameRejection
        What the Mahalanobis gate rejected.
    """
    spacing_rejected = jnp.asarray(False)
    if heading_model is not None:
        spacing_rejected = (
            config.use_mahalanobis_gating
            & both_leds
            & ~implausible_leds.any()
            & heading_model.leds_too_far_apart(frame_idx)
        )
    camera_rejected = implausible_leds.all() | (
        _is_outlier(nis, dof, config) & ~spacing_rejected
    )
    discards_frame = camera_rejected | spacing_rejected
    state = jax.tree.map(
        lambda old, new: jnp.where(discards_frame, old, new), prior, updated
    )
    log_lik = jnp.where(discards_frame, 0.0, log_lik)
    if heading_model is None:
        return (
            state,
            log_lik,
            FrameRejection.none()._replace(camera=camera_rejected),
        )

    has_heading = heading_model.use_measurement(frame_idx) & ~discards_frame
    heading_rejected = has_heading & _is_outlier(
        heading_model.squared_distance(state, frame_idx), 1, config
    )
    state, heading_log_lik = update_heading(
        state,
        heading_model,
        frame_idx,
        has_heading & ~heading_rejected,
        layout=heading_model.layout,
    )
    return (
        state,
        log_lik + heading_log_lik,
        FrameRejection.none()._replace(
            camera=camera_rejected,
            heading=heading_rejected,
            spacing=spacing_rejected,
            leds=implausible_leds & ~camera_rejected,
        ),
    )
