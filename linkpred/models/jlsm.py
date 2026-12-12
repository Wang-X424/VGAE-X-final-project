"""Transductive joint latent space model for cold-start link prediction.

The implementation follows the network-first pipeline assembled from:

1. Ma, Ma, and Yuan (2020), Algorithm 3 (USVT initialization) and
   Algorithm 1 (network-only projected gradient descent).
2. Zhang, Xu, and Zhu (2022), Algorithm 1 (joint fitting), extended to an
   observed warm-node network and features observed for all nodes.

Only warm-warm links enter either fitted objective. Cold-node features enter
the final joint objective, making the fit transductive. The final prediction is
the uncalibrated score alpha_i + z_i.T @ z_c; no sigmoid is applied.

Performance notes (differences from the earlier reference implementation, same
model and fixed points):
    * The q per-feature logistic regressions share the design [1, Z], so they
      are fit with a single batched IRLS sweep instead of a Python loop over
      columns; all gradients/Hessians are formed with matmuls/einsum.
    * Inside the joint loop, B and gamma are refit with one warm-started IRLS
      step per outer iteration rather than to convergence. Block coordinate
      descent only needs inexact block minimization, and B moves little between
      iterations, so the fixed point is unchanged while the per-iteration cost
      drops from O(q * L * r * k^2) Python-level work to a few C-level matmuls.
    * Cold positions are inferred for all cold nodes at once with a batched
      Newton solve rather than a per-node Python loop.
    * The joint and network loops record the loss of the current iterate,
      reusing the logits already computed for the residuals, so no second
      network-logit matmul is spent on the loss.

Shape notation used in docstrings:
    m: number of warm/in-network nodes.
    c: number of cold/feature-only nodes.
    q: number of binary node features.
    k: latent-space dimension.
    r: number of nodes whose features enter a particular regression.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import itertools
from typing import Dict, List

from ..base import ClassicalLinkPredModel

Array = np.ndarray


def sigmoid(x: Array) -> Array:
    """Compute the logistic sigmoid without overflow.

    Args:
        x: Array of any shape. The returned array has the same shape.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def bernoulli_nll(y: Array, logits: Array) -> float:
    """Return the unnormalized Bernoulli negative log-likelihood.

    Args:
        y: Binary array of any shape.
        logits: Linear predictors with exactly the same shape as ``y``.
    """
    return float(np.sum(np.logaddexp(0.0, logits) - y * logits))


def _operator_norm_squared(z: Array, floor: float = 1e-12) -> float:
    """Return max(||Z||_op^2, floor).

    Args:
        z: Latent-position matrix with shape ``(n, k)``.
    """
    if z.size == 0:
        return floor
    largest = np.linalg.svd(z, compute_uv=False)[0]
    return max(float(largest * largest), floor)


def _validate_binary_matrix(name: str, value: Array) -> Array:
    """Validate a generic two-dimensional binary array of shape ``(n, p)``."""
    value = np.asarray(value, dtype=float)
    if value.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix.")
    if not np.all((value == 0.0) | (value == 1.0)):
        raise ValueError(f"{name} must contain only zeros and ones.")
    return value


def _network_logits(z: Array, alpha: Array) -> Array:
    """Return network logits of shape ``(n, n)``.

    Args:
        z: Latent-position matrix with shape ``(n, k)``.
        alpha: Node degree effects with shape ``(n,)``.
    """
    return alpha[:, None] + alpha[None, :] + z @ z.T


def _network_terms(adjacency: Array, logits: Array, include_diagonal: bool) -> Array:
    """Return the elementwise network NLL terms, freshly allocated.

    Args:
        adjacency: Binary adjacency matrix with shape ``(n, n)``.
        logits: Network logits with shape ``(n, n)``.
    """
    terms = np.logaddexp(0.0, logits) - adjacency * logits
    if not include_diagonal:
        np.fill_diagonal(terms, 0.0)
    return terms


def _network_nll(
    adjacency: Array,
    z: Array,
    alpha: Array,
    include_diagonal: bool,
) -> float:
    """Return network negative log-likelihood.

    Args:
        adjacency: Binary adjacency matrix with shape ``(n, n)``.
        z: Latent-position matrix with shape ``(n, k)``.
        alpha: Node degree effects with shape ``(n,)``.
    """
    return float(np.sum(_network_terms(adjacency, _network_logits(z, alpha), include_diagonal)))


def _feature_logits(z: Array, b: Array, gamma: Array) -> Array:
    """Return binary-feature logits of shape ``(n, q)``.

    Args:
        z: Latent-position matrix with shape ``(n, k)``.
        b: Feature loading matrix with shape ``(k, q)``.
        gamma: Feature intercepts with shape ``(q,)``.
    """
    return gamma[None, :] + z @ b


@dataclass
class USVTConfig:
    """Configuration for the spectral initializer in Universal LSM Algorithm 3."""

    latent_dim: int
    threshold: float | None = None
    probability_bound: float = 4.0


@dataclass
class PGDConfig:
    """Configuration shared by the two projected-gradient stages."""

    eta: float = 0.1
    max_iter: int = 600
    tolerance: float = 1e-7
    include_diagonal: bool = True


@dataclass
class LogisticConfig:
    """Numerical controls for unpenalized logistic regressions."""

    max_iter: int = 50
    tolerance: float = 1e-8
    hessian_damping: float = 1e-7
    max_backtracking: int = 25


@dataclass
class JointConfig:
    """Configuration for the final transductive joint fit.

    ``feature_refit_steps`` is the number of warm-started IRLS steps taken on
    ``(B, gamma)`` per outer iteration. One step is enough because B is
    warm-started and moves little between iterations.
    """

    feature_weight: float = 1.0
    eta: float = 0.1
    max_iter: int = 1000
    tolerance: float = 1e-7
    include_diagonal: bool = True
    feature_refit_steps: int = 1
    logistic: LogisticConfig = field(
        default_factory=lambda: LogisticConfig(max_iter=15, tolerance=1e-7)
    )


@dataclass
class SpectralInitialization:
    z_warm: Array
    alpha_warm: Array
    threshold: float
    retained_singular_values: int


@dataclass
class NetworkFit:
    z_warm: Array
    alpha_warm: Array
    losses: list[float]


@dataclass
class CenteringDiagnostics:
    mean_shift: Array
    max_network_logit_error: float
    max_feature_logit_error: float


@dataclass
class JointFit:
    z_warm: Array
    z_cold: Array
    alpha_warm: Array
    b: Array
    gamma: Array
    scores: Array
    losses: list[float]
    centering: CenteringDiagnostics
    spectral: SpectralInitialization
    network: NetworkFit


def usvt_network_initialization(
    adjacency: Array,
    config: USVTConfig,
) -> SpectralInitialization:
    """Initialize warm latent positions using Universal LSM Algorithm 3.

    This is the no-edge-covariate specialization of the paper's singular value
    thresholding initializer.

    Args:
        adjacency: Observed warm-node adjacency with shape ``(m, m)``.

    Returns:
        ``z_warm`` has shape ``(m, k)`` and ``alpha_warm`` has shape ``(m,)``.
    """
    adjacency = _validate_binary_matrix("adjacency", adjacency)
    n, n_columns = adjacency.shape
    if n != n_columns:
        raise ValueError("adjacency must be square.")
    if config.latent_dim < 1 or config.latent_dim > n:
        raise ValueError("latent_dim must be between 1 and the number of warm nodes.")
    if config.probability_bound <= 0:
        raise ValueError("probability_bound must be positive.")

    # u, singular_values, vt = np.linalg.svd(adjacency, full_matrices=False)
    # density = float(np.mean(adjacency))
    # threshold = (
    #     float(config.threshold)
    #     if config.threshold is not None
    #     else float(np.sqrt(max(n * density, 0.0)))
    # )
    # keep = singular_values >= threshold
    # if np.any(keep):
    #     probability_raw = (u[:, keep] * singular_values[keep]) @ vt[keep, :]
    # else:
    #     probability_raw = np.zeros_like(adjacency)

    symmetric = 0.5 * (adjacency + adjacency.T)   
    eigenvalues_a, eigenvectors_a = np.linalg.eigh(symmetric)
    singular_values = np.abs(eigenvalues_a)

    density = float(np.mean(adjacency))
    threshold = (
        float(config.threshold)
        if config.threshold is not None
        else float(np.sqrt(max(n * density, 0.0)))
    )
    keep = singular_values >= threshold
    if np.any(keep):
        vk = eigenvectors_a[:, keep]
        probability_raw = (vk * eigenvalues_a[keep]) @ vk.T
    else:
        probability_raw = np.zeros_like(adjacency)

    lower = 0.5 * np.exp(-config.probability_bound)
    probability = np.clip(probability_raw, lower, 0.5)
    probability = 0.5 * (probability + probability.T)
    theta_hat = np.log(probability) - np.log1p(-probability)

    # Closed form for min_alpha ||Theta - alpha 1' - 1 alpha'||_F^2.
    row_sums = np.sum(theta_hat, axis=1)
    alpha_sum = float(np.sum(theta_hat)) / (2.0 * n)
    alpha = (row_sums - alpha_sum) / n

    residual = theta_hat - alpha[:, None] - alpha[None, :]
    centered_residual = residual - residual.mean(axis=0, keepdims=True)
    centered_residual -= centered_residual.mean(axis=1, keepdims=True)
    centered_residual += float(residual.mean())
    centered_residual = 0.5 * (centered_residual + centered_residual.T)

    eigenvalues, eigenvectors = np.linalg.eigh(centered_residual)
    positive = np.clip(eigenvalues, 0.0, None)
    order = np.argsort(positive)[::-1][: config.latent_dim]
    z = eigenvectors[:, order] * np.sqrt(positive[order])[None, :]
    z -= z.mean(axis=0, keepdims=True)

    return SpectralInitialization(
        z_warm=z,
        alpha_warm=alpha,
        threshold=threshold,
        retained_singular_values=int(np.sum(keep)),
    )


def fit_warm_network_pgd(
    adjacency: Array,
    z_initial: Array,
    alpha_initial: Array,
    config: PGDConfig,
) -> NetworkFit:
    """Fit the warm network using Universal LSM Algorithm 1.

    Args:
        adjacency: Observed warm-node adjacency with shape ``(m, m)``.
        z_initial: USVT latent initialization with shape ``(m, k)``.
        alpha_initial: Initial warm-node degree effects with shape ``(m,)``.

    Returns:
        Fitted ``z_warm`` has shape ``(m, k)`` and ``alpha_warm`` has
        shape ``(m,)``.
    """
    adjacency = _validate_binary_matrix("adjacency", adjacency)
    z = np.asarray(z_initial, dtype=float).copy()
    alpha = np.asarray(alpha_initial, dtype=float).copy()
    n = adjacency.shape[0]
    if adjacency.shape != (n, n) or z.shape[0] != n or alpha.shape != (n,):
        raise ValueError("Warm-network initialization has incompatible dimensions.")

    eta_z = config.eta / _operator_norm_squared(z)
    eta_alpha = config.eta / (2.0 * n)

    losses: list[float] = []
    previous_loss: float | None = None
    for _ in range(config.max_iter):
        logits = _network_logits(z, alpha)
        loss = float(np.sum(_network_terms(adjacency, logits, config.include_diagonal)))
        losses.append(loss)
        if (
            previous_loss is not None
            and abs(previous_loss - loss) / max(1.0, abs(previous_loss)) < config.tolerance
        ):
            break
        previous_loss = loss

        residual = adjacency - sigmoid(logits)
        if not config.include_diagonal:
            residual = residual.copy()
            np.fill_diagonal(residual, 0.0)

        z = z + 2.0 * eta_z * (residual @ z)
        alpha = alpha + 2.0 * eta_alpha * residual.sum(axis=1)
        z -= z.mean(axis=0, keepdims=True)

    return NetworkFit(z_warm=z, alpha_warm=alpha, losses=losses)


def _batched_irls(
    design: Array,
    responses: Array,
    coef: Array,
    config: LogisticConfig,
    n_steps: int,
) -> Array:
    """Run batched IRLS for several logistic regressions sharing one design.

    All ``p`` responses share the same design matrix, so logits, gradients and
    per-response Hessians are formed with matmuls/einsum and the small
    ``(k+1) x (k+1)`` systems are solved as one batched ``np.linalg.solve``. A
    single global step-halving on the summed loss keeps each sweep monotone.

    Args:
        design: Shared design matrix with shape ``(r, d)``.
        responses: Binary responses with shape ``(r, p)``.
        coef: Warm-start coefficients with shape ``(d, p)``; modified copy is
            returned.
        n_steps: Maximum number of IRLS sweeps.

    Returns:
        Fitted coefficients with shape ``(d, p)``.
    """
    coef = coef.copy()
    r, d = design.shape
    damping = config.hessian_damping * np.eye(d)
    for _ in range(n_steps):
        logits = design @ coef                       # (r, p)
        probabilities = sigmoid(logits)
        gradient = design.T @ (probabilities - responses)   # (d, p)
        if np.max(np.abs(gradient)) < config.tolerance:
            break
        weights = probabilities * (1.0 - probabilities)     # (r, p)
        # hessians[p] = design.T @ diag(weights[:, p]) @ design.
        hessians = np.einsum("rp,ri,rj->pij", weights, design, design, optimize=True)
        hessians += damping
        step = np.linalg.solve(hessians, gradient.T[:, :, None])[:, :, 0].T  # (d, p)

        old_loss = bernoulli_nll(responses, logits)
        scale = 1.0
        for _ in range(config.max_backtracking):
            candidate = coef - scale * step
            candidate_loss = bernoulli_nll(responses, design @ candidate)
            if np.isfinite(candidate_loss) and candidate_loss <= old_loss:
                coef = candidate
                break
            scale *= 0.5
        else:
            break
        if np.max(np.abs(scale * step)) < config.tolerance:
            break
    return coef


def fit_binary_feature_model(
    z: Array,
    features: Array,
    config: LogisticConfig,
    b_initial: Array | None = None,
    gamma_initial: Array | None = None,
    n_steps: int | None = None,
) -> tuple[Array, Array]:
    """Fit q logistic regressions Y_j on [1, Z] with a batched IRLS sweep.

    Args:
        z: Latent positions of nodes with observed features, shape ``(r, k)``.
        features: Observed binary feature matrix with shape ``(r, q)``.
        b_initial: Optional loading initialization with shape ``(k, q)``.
        gamma_initial: Optional feature-intercept initialization with shape ``(q,)``.
        n_steps: Number of IRLS sweeps; defaults to ``config.max_iter``. Pass a
            small value (e.g. 1) for a warm-started refit inside the joint loop.

    Returns:
        ``b`` has shape ``(k, q)`` and ``gamma`` has shape ``(q,)``.
    """
    features = _validate_binary_matrix("features", features)
    z = np.asarray(z, dtype=float)
    if z.shape[0] != features.shape[0]:
        raise ValueError("z and features must contain the same number of nodes.")
    n_features = features.shape[1]
    latent_dim = z.shape[1]

    coef = np.zeros((latent_dim + 1, n_features))
    if gamma_initial is not None:
        gamma_initial = np.asarray(gamma_initial, dtype=float)
        if gamma_initial.shape != (n_features,):
            raise ValueError("Feature-model initialization has incompatible dimensions.")
        coef[0] = gamma_initial
    if b_initial is not None:
        b_initial = np.asarray(b_initial, dtype=float)
        if b_initial.shape != (latent_dim, n_features):
            raise ValueError("Feature-model initialization has incompatible dimensions.")
        coef[1:] = b_initial

    design = np.column_stack((np.ones(z.shape[0]), z))
    coef = _batched_irls(
        design, features, coef, config, config.max_iter if n_steps is None else n_steps
    )
    return coef[1:].copy(), coef[0].copy()


def infer_cold_positions(
    features_cold: Array,
    b: Array,
    gamma: Array,
    config: LogisticConfig,
) -> Array:
    """Infer all cold positions from their binary features with fixed B, gamma.

    All cold nodes are solved together: each node has its own ``k x k`` Newton
    system, and the batch of systems is solved with one ``np.linalg.solve``.

    Args:
        features_cold: Observed cold-node binary features with shape ``(c, q)``.
        b: Fixed feature loading matrix with shape ``(k, q)``.
        gamma: Fixed feature intercepts with shape ``(q,)``.

    Returns:
        Cold-node latent positions with shape ``(c, k)``.
    """
    features_cold = _validate_binary_matrix("features_cold", features_cold)
    b = np.asarray(b, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if features_cold.shape[1] != b.shape[1] or gamma.shape != (b.shape[1],):
        raise ValueError("Cold features and fitted feature model are incompatible.")

    c = features_cold.shape[0]
    k = b.shape[0]
    z = np.zeros((c, k))
    damping = config.hessian_damping * np.eye(k)
    for _ in range(config.max_iter):
        logits = gamma[None, :] + z @ b               # (c, q)
        probabilities = sigmoid(logits)
        gradient = (probabilities - features_cold) @ b.T   # (c, k)
        if np.max(np.abs(gradient)) < config.tolerance:
            break
        weights = probabilities * (1.0 - probabilities)    # (c, q)
        # hessians[c] = b @ diag(weights[c]) @ b.T.
        hessians = np.einsum("iq,cq,jq->cij", b, weights, b, optimize=True)
        hessians += damping
        step = np.linalg.solve(hessians, gradient[:, :, None])[:, :, 0]   # (c, k)

        old_loss = bernoulli_nll(features_cold, logits)
        scale = 1.0
        for _ in range(config.max_backtracking):
            candidate = z - scale * step
            candidate_loss = bernoulli_nll(features_cold, gamma[None, :] + candidate @ b)
            if np.isfinite(candidate_loss) and candidate_loss <= old_loss:
                z = candidate
                break
            scale *= 0.5
        else:
            break
        if np.max(np.abs(scale * step)) < config.tolerance:
            break
    return z


def center_initialization_preserving_predictors(
    z_warm: Array,
    z_cold: Array,
    alpha_warm: Array,
    b: Array,
    gamma: Array,
) -> tuple[Array, Array, Array, Array, CenteringDiagnostics]:
    """Center all positions while preserving warm-network and feature logits.

    Args:
        z_warm: Warm-node positions with shape ``(m, k)``.
        z_cold: Cold-node positions with shape ``(c, k)``.
        alpha_warm: Warm-node degree effects with shape ``(m,)``.
        b: Feature loading matrix with shape ``(k, q)``.
        gamma: Feature intercepts with shape ``(q,)``.

    Returns:
        Centered warm and cold positions retain shapes ``(m, k)`` and ``(c, k)``;
        adjusted ``alpha_warm`` and ``gamma`` retain shapes ``(m,)`` and ``(q,)``.
    """
    z_warm = np.asarray(z_warm, dtype=float)
    z_cold = np.asarray(z_cold, dtype=float)
    alpha_warm = np.asarray(alpha_warm, dtype=float)
    b = np.asarray(b, dtype=float)
    gamma = np.asarray(gamma, dtype=float)

    z_all_before = np.vstack((z_warm, z_cold))
    network_before = _network_logits(z_warm, alpha_warm)
    feature_before = _feature_logits(z_all_before, b, gamma)

    mean_shift = z_all_before.mean(axis=0)
    z_all = z_all_before - mean_shift[None, :]
    z_warm_centered = z_all[: z_warm.shape[0]]
    z_cold_centered = z_all[z_warm.shape[0] :]
    gamma_centered = gamma + mean_shift @ b
    alpha_centered = (
        alpha_warm
        + z_warm_centered @ mean_shift
        + 0.5 * float(mean_shift @ mean_shift)
    )

    network_after = _network_logits(z_warm_centered, alpha_centered)
    feature_after = _feature_logits(z_all, b, gamma_centered)
    diagnostics = CenteringDiagnostics(
        mean_shift=mean_shift,
        max_network_logit_error=float(np.max(np.abs(network_after - network_before))),
        max_feature_logit_error=float(np.max(np.abs(feature_after - feature_before))),
    )
    return z_warm_centered, z_cold_centered, alpha_centered, gamma_centered, diagnostics


def _joint_nll(
    adjacency_warm: Array,
    features_all: Array,
    z_warm: Array,
    z_cold: Array,
    alpha_warm: Array,
    b: Array,
    gamma: Array,
    feature_weight: float,
    include_diagonal: bool,
    feature_observed: Array | None = None,
) -> float:
    """Return the masked transductive joint negative log-likelihood.

    Args:
        adjacency_warm: Binary warm adjacency with shape ``(m, m)``.
        features_all: Binary feature array with shape ``(m + c, q)``. Rows with
            missing features may contain binary placeholders and are excluded by
            ``feature_observed``.
        z_warm: Warm-node positions with shape ``(m, k)``.
        z_cold: Cold-node positions with shape ``(c, k)``.
        alpha_warm: Warm-node degree effects with shape ``(m,)``.
        b: Feature loading matrix with shape ``(k, q)``.
        gamma: Feature intercepts with shape ``(q,)``.
        feature_observed: Optional Boolean row mask with shape ``(m + c,)``.
    """
    network_loss = _network_nll(
        adjacency_warm, z_warm, alpha_warm, include_diagonal
    )
    z_all = np.vstack((z_warm, z_cold))
    feature_logits = _feature_logits(z_all, b, gamma)
    if feature_observed is None:
        feature_loss = bernoulli_nll(features_all, feature_logits)
    else:
        feature_loss = bernoulli_nll(
            features_all[feature_observed], feature_logits[feature_observed]
        )
    return network_loss + feature_weight * feature_loss


def fit_transductive_joint_model(
    adjacency_warm: Array,
    features_warm: Array,
    features_cold: Array,
    z_warm_initial: Array,
    z_cold_initial: Array,
    alpha_warm_initial: Array,
    b_initial: Array,
    gamma_initial: Array,
    config: JointConfig,
    warm_feature_observed: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, list[float]]:
    """Fit the transductive observed-data joint objective.

    Implements the masked Joint LSM Algorithm 1: warm-warm links enter the
    network likelihood, feature-observed rows (both-nodes and all cold nodes)
    enter the feature likelihood, and ``(B, gamma)`` are updated from ``Z^t``
    each iteration. The loss of each iterate is recorded from the same logits
    used for its residuals.

    Args:
        adjacency_warm: Binary warm adjacency with shape ``(m, m)``.
        features_warm: Binary feature array with shape ``(m, q)``. Missing
            warm-feature rows must contain binary placeholders and be marked False
            in ``warm_feature_observed``.
        features_cold: Observed cold-node binary features with shape ``(c, q)``.
        z_warm_initial: Centered warm positions with shape ``(m, k)``.
        z_cold_initial: Centered cold positions with shape ``(c, k)``.
        alpha_warm_initial: Adjusted warm degree effects with shape ``(m,)``.
        b_initial: Feature loading initialization with shape ``(k, q)``.
        gamma_initial: Feature-intercept initialization with shape ``(q,)``.
        warm_feature_observed: Optional Boolean row mask with shape ``(m,)``.

    Returns:
        Fitted arrays have shapes ``(m, k)``, ``(c, k)``, ``(m,)``, ``(k, q)``,
        and ``(q,)``, followed by the scalar loss history.
    """
    adjacency_warm = _validate_binary_matrix("adjacency_warm", adjacency_warm)
    features_warm = _validate_binary_matrix("features_warm", features_warm)
    features_cold = _validate_binary_matrix("features_cold", features_cold)
    features_all = np.vstack((features_warm, features_cold))
    z_warm = np.asarray(z_warm_initial, dtype=float).copy()
    z_cold = np.asarray(z_cold_initial, dtype=float).copy()
    alpha_warm = np.asarray(alpha_warm_initial, dtype=float).copy()
    b = np.asarray(b_initial, dtype=float).copy()
    gamma = np.asarray(gamma_initial, dtype=float).copy()
    n_warm = adjacency_warm.shape[0]
    if warm_feature_observed is None:
        warm_feature_observed = np.ones(n_warm, dtype=bool)
    else:
        warm_feature_observed = np.asarray(warm_feature_observed, dtype=bool)
    if warm_feature_observed.shape != (n_warm,):
        raise ValueError("warm_feature_observed must have one entry per warm node.")
    feature_observed = np.concatenate(
        (warm_feature_observed, np.ones(features_cold.shape[0], dtype=bool))
    )
    observed_responses = features_all[feature_observed]

    # The denominator intentionally uses the operator norm, as specified.
    z_initial_all = np.vstack((z_warm, z_cold))
    eta_z = config.eta / _operator_norm_squared(z_initial_all)
    eta_alpha = config.eta / (2.0 * n_warm)

    losses: list[float] = []
    previous_loss: float | None = None
    for _ in range(config.max_iter):
        z_all = np.vstack((z_warm, z_cold))

        network_logits = _network_logits(z_warm, alpha_warm)
        residual_a = adjacency_warm - sigmoid(network_logits)
        if not config.include_diagonal:
            residual_a = residual_a.copy()
            np.fill_diagonal(residual_a, 0.0)

        feature_logits = _feature_logits(z_all, b, gamma)
        residual_y = features_all - sigmoid(feature_logits)
        residual_y[~feature_observed] = 0.0

        # Loss of the current iterate, reusing the logits above.
        network_loss = float(
            np.sum(_network_terms(adjacency_warm, network_logits, config.include_diagonal))
        )
        feature_loss = bernoulli_nll(
            observed_responses, feature_logits[feature_observed]
        )
        loss = network_loss + config.feature_weight * feature_loss
        losses.append(loss)
        if (
            previous_loss is not None
            and abs(previous_loss - loss) / max(1.0, abs(previous_loss)) < config.tolerance
        ):
            break
        previous_loss = loss

        z_warm_new = (
            z_warm
            + 2.0 * eta_z * (residual_a @ z_warm)
            + config.feature_weight * eta_z * (residual_y[:n_warm] @ b.T)
        )
        z_cold_new = (
            z_cold
            + config.feature_weight * eta_z * (residual_y[n_warm:] @ b.T)
        )
        alpha_warm_new = alpha_warm + 2.0 * eta_alpha * residual_a.sum(axis=1)

        # Match Joint LSM Algorithm 1: update each feature model using Z^t,
        # taking a small number of warm-started IRLS steps.
        b_new, gamma_new = fit_binary_feature_model(
            z_all[feature_observed],
            observed_responses,
            config.logistic,
            b_initial=b,
            gamma_initial=gamma,
            n_steps=config.feature_refit_steps,
        )

        z_all_new = np.vstack((z_warm_new, z_cold_new))
        z_all_new -= z_all_new.mean(axis=0, keepdims=True)
        z_warm = z_all_new[:n_warm]
        z_cold = z_all_new[n_warm:]
        alpha_warm, b, gamma = alpha_warm_new, b_new, gamma_new

    return z_warm, z_cold, alpha_warm, b, gamma, losses


def fit_cold_start_jlsm(
    adjacency_warm: Array,
    features_warm: Array,
    features_cold: Array,
    usvt: USVTConfig,
    network_pgd: PGDConfig | None = None,
    logistic: LogisticConfig | None = None,
    joint: JointConfig | None = None,
    warm_feature_observed: Array | None = None,
) -> JointFit:
    """Run the complete network-first transductive JLSM pipeline.

    Args:
        adjacency_warm: Binary adjacency among warm nodes, shape ``(m, m)``.
        features_warm: Binary feature array for warm nodes, shape ``(m, q)``.
            A link-only row may be a binary placeholder only when its corresponding
            ``warm_feature_observed`` entry is False.
        features_cold: Observed binary features for cold nodes, shape ``(c, q)``.
        warm_feature_observed: Optional Boolean mask with shape ``(m,)``. True
            means the corresponding warm feature row enters the likelihood. If
            omitted, all ``m`` warm feature rows are treated as observed.

    Returns:
        A ``JointFit`` whose main arrays have shapes: ``z_warm (m, k)``,
        ``z_cold (c, k)``, ``alpha_warm (m,)``, ``b (k, q)``, ``gamma (q,)``,
        and raw cold-start ``scores (m, c)``.
    """
    network_pgd = network_pgd or PGDConfig()
    logistic = logistic or LogisticConfig()
    joint = joint or JointConfig()
    adjacency_warm = _validate_binary_matrix("adjacency_warm", adjacency_warm)
    features_warm = _validate_binary_matrix("features_warm", features_warm)
    features_cold = _validate_binary_matrix("features_cold", features_cold)
    if adjacency_warm.shape[0] != features_warm.shape[0]:
        raise ValueError("Warm adjacency and warm features have incompatible sizes.")
    if features_warm.shape[1] != features_cold.shape[1]:
        raise ValueError("Warm and cold nodes must use the same feature columns.")
    if warm_feature_observed is None:
        warm_feature_observed = np.ones(features_warm.shape[0], dtype=bool)
    else:
        warm_feature_observed = np.asarray(warm_feature_observed, dtype=bool)
    if warm_feature_observed.shape != (features_warm.shape[0],):
        raise ValueError("warm_feature_observed must have one entry per warm node.")
    if not np.any(warm_feature_observed):
        raise ValueError("At least one warm node must have observed features.")

    spectral = usvt_network_initialization(adjacency_warm, usvt)
    network = fit_warm_network_pgd(
        adjacency_warm,
        spectral.z_warm,
        spectral.alpha_warm,
        network_pgd,
    )
    b_initial, gamma_initial = fit_binary_feature_model(
        network.z_warm[warm_feature_observed],
        features_warm[warm_feature_observed],
        logistic,
    )
    z_cold_initial = infer_cold_positions(
        features_cold, b_initial, gamma_initial, logistic
    )
    (
        z_warm_initial,
        z_cold_initial,
        alpha_warm_initial,
        gamma_initial,
        centering,
    ) = center_initialization_preserving_predictors(
        network.z_warm,
        z_cold_initial,
        network.alpha_warm,
        b_initial,
        gamma_initial,
    )

    z_warm, z_cold, alpha_warm, b, gamma, losses = (
        fit_transductive_joint_model(
            adjacency_warm,
            features_warm,
            features_cold,
            z_warm_initial,
            z_cold_initial,
            alpha_warm_initial,
            b_initial,
            gamma_initial,
            joint,
            warm_feature_observed,
        )
    )
    scores = alpha_warm[:, None] + z_warm @ z_cold.T
    return JointFit(
        z_warm=z_warm,
        z_cold=z_cold,
        alpha_warm=alpha_warm,
        b=b,
        gamma=gamma,
        scores=scores,
        losses=losses,
        centering=centering,
        spectral=spectral,
        network=network,
    )


class JLSM(ClassicalLinkPredModel):
    """Network-first transductive JLSM fitted once per simulation setup."""

    NETWORK_ETA = 0.1
    NETWORK_MAX_ITER = 600
    JOINT_ETA = 0.1
    JOINT_MAX_ITER = 1000
    LOGISTIC_MAX_ITER = 50
    JOINT_LOGISTIC_MAX_ITER = 15
    JOINT_FEATURE_REFIT_STEPS = 1 ##
    TOLERANCE = 1e-7
    PROBABILITY_BOUND = 4.0
    INCLUDE_DIAGONAL = True

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            "z_dim": [4],
            "feature_weight": [0.2, 1, 5],
        }
        keys = list(grid)
        return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        self.result_ = None
        self.A_pred_ = None

    def fit(self) -> None:
        setup = self.setup
        n_total = setup.t_X_fill.shape[0]

        # Reconstruct the actually observed binary feature matrix. Features of
        # onlyA nodes are placeholders and are excluded from the likelihood.
        features = np.zeros((n_total, self.X_dim), dtype=float)
        features[setup.id_X] = setup.t_X_obs.detach().cpu().numpy()
        features_warm = features[setup.id_A]
        features_cold = features[setup.id_onlyX]
        warm_feature_observed = np.zeros(setup.n_A, dtype=bool)
        warm_feature_observed[setup.id_both] = True

        logistic = LogisticConfig(
            max_iter=self.LOGISTIC_MAX_ITER,
            tolerance=self.TOLERANCE,
        )
        joint_logistic = LogisticConfig(
            max_iter=self.JOINT_LOGISTIC_MAX_ITER,
            tolerance=self.TOLERANCE,
        )
        self.result_ = fit_cold_start_jlsm(
            adjacency_warm=setup.data_A_obs,
            features_warm=features_warm,
            features_cold=features_cold,
            usvt=USVTConfig(
                latent_dim=int(self.hparams_["z_dim"]),
                probability_bound=self.PROBABILITY_BOUND,
            ),
            network_pgd=PGDConfig(
                eta=self.NETWORK_ETA,
                max_iter=self.NETWORK_MAX_ITER,
                tolerance=self.TOLERANCE,
                include_diagonal=self.INCLUDE_DIAGONAL,
            ),
            logistic=logistic,
            joint=JointConfig(
                feature_weight=float(self.hparams_["feature_weight"]),
                eta=self.JOINT_ETA,
                max_iter=self.JOINT_MAX_ITER,
                tolerance=self.TOLERANCE,
                include_diagonal=self.INCLUDE_DIAGONAL,
                feature_refit_steps=self.JOINT_FEATURE_REFIT_STEPS,
                logistic=joint_logistic,
            ),
            warm_feature_observed=warm_feature_observed,
        )

        # The pipeline evaluates rows id_eval against columns id_A. JLSM
        # returns warm-by-cold scores, so place their transpose in that block.
        scores_cold_warm = self.result_.scores.T
        self.A_pred_ = np.zeros((n_total, n_total), dtype=float)
        self.A_pred_[np.ix_(setup.id_onlyX, setup.id_A)] = scores_cold_warm
        self.A_pred_[np.ix_(setup.id_A, setup.id_onlyX)] = scores_cold_warm.T

    def predict_A(self) -> np.ndarray:
        if self.A_pred_ is None:
            raise RuntimeError("fit() must be called before predict_A().")
        return self.A_pred_
