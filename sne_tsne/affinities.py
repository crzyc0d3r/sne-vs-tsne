"""High-dimensional affinities ``P`` shared by SNE and t-SNE.

Both algorithms model the neighbourhood of every point ``i`` in the original
high-dimensional space with a Gaussian whose width ``sigma_i`` -- equivalently
``beta_i = 1 / (2 * sigma_i**2)`` -- is chosen so that the *perplexity* of the
resulting conditional distribution matches a user-supplied target.

Perplexity is a smooth measure of the "effective number of neighbours"::

    perplexity(P_i) = 2 ** H(P_i),   H(P_i) = -sum_j p_{j|i} * log2 p_{j|i}

We solve for ``beta_i`` by binary search (:func:`_binary_search_beta`) so that
the row entropy in *nats* equals ``log(perplexity)``.
"""
import numpy as np


def pairwise_sq_dists(X):
    """Return the ``(n, n)`` matrix of squared Euclidean distances.

    Uses the identity ``||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j``.
    """
    X = np.asarray(X, dtype=np.float64)
    sq_norm = np.einsum("ij,ij->i", X, X)
    D = -2.0 * (X @ X.T)
    D += sq_norm[:, None]
    D += sq_norm[None, :]
    np.maximum(D, 0.0, out=D)          # kill tiny negative round-off
    np.fill_diagonal(D, 0.0)
    return D


def _entropy_and_probs(dist_row, beta):
    """Shannon entropy (nats) and conditional probabilities for one row.

    ``dist_row`` holds the squared distances from point ``i`` to every *other*
    point (its own entry excluded) and ``beta = 1 / (2 * sigma_i**2)``.
    """
    p = np.exp(-dist_row * beta)
    sum_p = p.sum()
    if sum_p <= 0.0:
        sum_p = 1e-12
    # H = log(Z) + beta * <d>_p, the entropy of a Gibbs distribution (in nats).
    entropy = np.log(sum_p) + beta * np.sum(dist_row * p) / sum_p
    return entropy, p / sum_p


def _binary_search_beta(dist_row, target_entropy, tol=1e-5, max_iter=50):
    """Find ``beta`` so the row entropy matches ``target_entropy``."""
    beta = 1.0
    beta_min, beta_max = -np.inf, np.inf
    entropy, probs = _entropy_and_probs(dist_row, beta)
    for _ in range(max_iter):
        diff = entropy - target_entropy
        if abs(diff) < tol:
            break
        if diff > 0.0:                 # entropy too high -> sharpen -> raise beta
            beta_min = beta
            beta = beta * 2.0 if beta_max == np.inf else 0.5 * (beta + beta_max)
        else:                          # entropy too low -> flatten -> lower beta
            beta_max = beta
            beta = beta * 0.5 if beta_min == -np.inf else 0.5 * (beta + beta_min)
        entropy, probs = _entropy_and_probs(dist_row, beta)
    return probs, beta


def conditional_probabilities(X, perplexity=30.0, tol=1e-5, max_iter=50):
    """Row-stochastic matrix of conditional neighbour probabilities ``p_{j|i}``."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if perplexity >= n:
        raise ValueError("perplexity must be smaller than the number of points")
    D = pairwise_sq_dists(X)
    P = np.zeros((n, n), dtype=np.float64)
    target_entropy = np.log(perplexity)
    for i in range(n):
        others = np.concatenate((np.arange(i), np.arange(i + 1, n)))
        probs, _ = _binary_search_beta(D[i, others], target_entropy, tol, max_iter)
        P[i, others] = probs
    return P


def joint_probabilities(X, perplexity=30.0):
    """Symmetric joint distribution ``P_ij = (p_{j|i} + p_{i|j}) / (2n)``.

    The result is symmetric, non-negative, sums to 1 and is floored at a tiny
    value for numerical stability (so ``log`` is always finite).
    """
    P = conditional_probabilities(X, perplexity)
    P = P + P.T
    P /= P.sum()                       # equals dividing by 2n since each row sums to 1
    np.maximum(P, 1e-12, out=P)
    return P
