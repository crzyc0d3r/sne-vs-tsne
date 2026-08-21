"""Gradient-descent embedding shared by SNE and t-SNE.

The *only* difference between the two algorithms lives in
:func:`_low_dim_affinities` (the kernel) and therefore in the gradient::

    kernel      low-dim similarity num_ij      KL gradient wrt y_i
    ---------   ------------------------------  --------------------------------
    gaussian    exp(-||y_i-y_j||^2)             4 sum_j (P-Q)_ij (y_i-y_j)
    student_t   1 / (1+||y_i-y_j||^2)           4 sum_j (P-Q)_ij num_ij (y_i-y_j)

Everything else -- perplexity-based ``P``, early exaggeration, momentum and
adaptive per-element gains -- is identical, which is what makes the
Gaussian-vs-Student-t comparison an apples-to-apples one.

Both gradients are derived by differentiating the Kullback-Leibler cost
``C = sum_ij P_ij log(P_ij / Q_ij)`` and are unit-tested against finite
differences in ``tests/test_embeddings.py``.
"""
import numpy as np

from .affinities import joint_probabilities, pairwise_sq_dists

_KERNELS = {"sne": "gaussian", "tsne": "student_t"}


def _pca_init(X, n_components):
    """Deterministic PCA initialisation, scaled to a small standard deviation.

    Starting small keeps the early-exaggeration phase well behaved (this mirrors
    the initialisation used by scikit-learn's t-SNE).
    """
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Y = Xc @ Vt[:n_components].T
    std = Y[:, 0].std()
    if std > 0.0:
        Y = Y / std * 1e-4
    return Y


def _low_dim_affinities(Y, kernel):
    """Return the low-dimensional joint distribution ``Q`` and the raw numerators."""
    D = pairwise_sq_dists(Y)
    if kernel == "student_t":
        num = 1.0 / (1.0 + D)
    elif kernel == "gaussian":
        # Q is a softmax over the off-diagonal distances, so subtracting the
        # smallest off-diagonal distance is a no-op for Q but prevents exp(-d^2)
        # from underflowing to all-zeros once the map spreads out (which is
        # exactly what a Gaussian low-dim kernel tends to do -- the crowding
        # problem).  The Gaussian gradient uses only Q, never `num`, so this
        # rescaling is safe.
        shifted = D - D[~np.eye(D.shape[0], dtype=bool)].min()
        num = np.exp(-shifted)
    else:
        raise ValueError("unknown kernel %r" % (kernel,))
    np.fill_diagonal(num, 0.0)
    Q = num / num.sum()
    np.maximum(Q, 1e-12, out=Q)
    return Q, num


def kl_cost(P, Y, kernel):
    """Kullback-Leibler cost ``sum P log(P/Q)`` for the given low-dim kernel."""
    Q, _ = _low_dim_affinities(Y, kernel)
    return float(np.sum(P * np.log(P / Q)))


def kl_grad(P, Y, kernel):
    """Analytic KL gradient (and cost) wrt the embedding ``Y``.

    ``grad_i = 4 * sum_j (P-Q)_ij * w_ij * (y_i - y_j)`` where ``w_ij`` is 1 for
    the Gaussian kernel and ``num_ij`` for the Student-t kernel.  The sum is
    evaluated in vectorised form as ``4 * (rowsum[:,None]*Y - W @ Y)``.
    """
    Q, num = _low_dim_affinities(Y, kernel)
    W = P - Q
    if kernel == "student_t":
        W = W * num
    grad = 4.0 * (W.sum(axis=1)[:, None] * Y - W @ Y)
    cost = float(np.sum(P * np.log(P / Q)))
    return grad, cost


def embed(X, method="tsne", n_components=2, perplexity=30.0, n_iter=1000,
          learning_rate=200.0, early_exaggeration=12.0, exaggeration_iter=250,
          init="pca", momentum=0.5, final_momentum=0.8,
          momentum_switch_iter=250, min_gain=0.01, max_grad_norm=5.0,
          random_state=None, verbose=False, return_history=False):
    """Embed ``X`` into ``n_components`` dims with SNE (``"sne"``) or t-SNE.

    Parameters mirror the classic t-SNE optimiser: an early-exaggeration phase
    that first pulls true neighbours together, a momentum schedule and adaptive
    gains.  ``method`` selects the low-dimensional kernel and gradient.

    ``max_grad_norm`` clips each point's gradient to that L2 norm.  This is a
    no-op for t-SNE (whose Student-t gradient stays small) but keeps the much
    stiffer Gaussian SNE gradient from diverging at the shared learning rate --
    so both methods can run through the exact same optimiser.
    """
    if method not in _KERNELS:
        raise ValueError("method must be 'sne' or 'tsne', got %r" % (method,))
    kernel = _KERNELS[method]
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    rng = np.random.default_rng(random_state)

    P = joint_probabilities(X, perplexity)

    if init == "pca":
        Y = _pca_init(X, n_components)
    elif init == "random":
        Y = 1e-4 * rng.standard_normal((n, n_components))
    else:
        raise ValueError("init must be 'pca' or 'random', got %r" % (init,))

    velocity = np.zeros_like(Y)
    gains = np.ones_like(Y)

    P = P * early_exaggeration
    history = []
    for it in range(n_iter):
        if it == exaggeration_iter:
            P = P / early_exaggeration
        mom = momentum if it < momentum_switch_iter else final_momentum

        grad, cost = kl_grad(P, Y, kernel)

        if max_grad_norm is not None:
            row_norms = np.linalg.norm(grad, axis=1, keepdims=True)
            grad = grad / np.maximum(row_norms / max_grad_norm, 1.0)

        # Adaptive gains: grow where the gradient keeps its sign, shrink on flips.
        flipped = (grad > 0.0) != (velocity > 0.0)
        gains = (gains + 0.2) * flipped + (gains * 0.8) * (~flipped)
        np.maximum(gains, min_gain, out=gains)

        velocity = mom * velocity - learning_rate * gains * grad
        Y = Y + velocity
        Y -= Y.mean(axis=0)            # keep the map centred

        if return_history and (it % 25 == 0 or it == n_iter - 1):
            history.append(Y.copy())
        if verbose and (it % 100 == 0 or it == n_iter - 1):
            print("[%s] iter %4d  KL=%.4f" % (method, it, cost))

    return (Y, history) if return_history else Y


def sne(X, **kwargs):
    """Convenience wrapper: :func:`embed` with the Gaussian (SNE) kernel."""
    return embed(X, method="sne", **kwargs)


def tsne(X, **kwargs):
    """Convenience wrapper: :func:`embed` with the Student-t (t-SNE) kernel."""
    return embed(X, method="tsne", **kwargs)
