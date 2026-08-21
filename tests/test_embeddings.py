"""Correctness tests for the from-scratch SNE / t-SNE implementation.

Covered:
    * pairwise distances match scikit-learn,
    * conditional-probability perplexity matches the requested target,
    * the joint distribution P is symmetric, normalised and non-negative,
    * the analytic KL gradients match finite differences (both kernels),
    * t-SNE preserves neighbourhoods (trustworthiness / kNN label agreement),
    * a cross-check against scikit-learn's own t-SNE,
    * t-SNE separates clusters at least as well as SNE (the crowding fix).
"""
import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import euclidean_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors

from sne_tsne import conditional_probabilities, joint_probabilities, sne, tsne
from sne_tsne.affinities import pairwise_sq_dists
from sne_tsne.embedding import kl_cost, kl_grad


def _knn_agreement(Y, y, k=5):
    """Mean fraction of a point's k nearest map-neighbours sharing its label."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Y)
    _, idx = nn.kneighbors(Y)
    idx = idx[:, 1:]                    # drop self
    return float(np.mean((y[idx] == y[:, None]).mean(axis=1)))


def test_pairwise_sq_dists_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 8))
    D = pairwise_sq_dists(X)
    assert np.allclose(D, euclidean_distances(X, squared=True), atol=1e-8)
    assert np.allclose(np.diag(D), 0.0)
    assert np.all(D >= 0.0)


def test_conditional_perplexity_matches_target():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 10))
    target = 15.0
    P = conditional_probabilities(X, perplexity=target)
    perps = []
    for row in P:
        row = row[row > 0]
        entropy2 = -np.sum(row * np.log2(row))
        perps.append(2 ** entropy2)
    assert np.mean(perps) == pytest.approx(target, rel=0.05)


def test_joint_probabilities_properties():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((40, 6))
    P = joint_probabilities(X, perplexity=10.0)
    assert np.allclose(P, P.T, atol=1e-12)          # symmetric
    assert P.sum() == pytest.approx(1.0, abs=1e-6)  # normalised
    assert np.all(P >= 0.0)


@pytest.mark.parametrize("kernel", ["gaussian", "student_t"])
def test_gradient_matches_finite_difference(kernel):
    rng = np.random.default_rng(3)
    n = 12
    A = rng.random((n, n))
    A = A + A.T
    np.fill_diagonal(A, 0.0)
    P = A / A.sum()
    np.maximum(P, 1e-12, out=P)
    Y = rng.standard_normal((n, 2))

    grad, _ = kl_grad(P, Y, kernel)
    eps = 1e-5
    numeric = np.zeros_like(Y)
    for i in range(n):
        for k in range(2):
            up, dn = Y.copy(), Y.copy()
            up[i, k] += eps
            dn[i, k] -= eps
            numeric[i, k] = (kl_cost(P, up, kernel) - kl_cost(P, dn, kernel)) / (2 * eps)
    assert np.allclose(grad, numeric, atol=1e-4, rtol=1e-3)


def test_tsne_preserves_neighbourhoods():
    X, y = make_blobs(n_samples=200, n_features=30, centers=5,
                      cluster_std=1.0, random_state=0)
    Y = tsne(X, perplexity=25.0, n_iter=400, random_state=0)
    assert trustworthiness(X, Y, n_neighbors=10) > 0.9
    assert _knn_agreement(Y, y, k=5) > 0.9


def test_crosscheck_against_sklearn_tsne():
    X, y = make_blobs(n_samples=200, n_features=30, centers=5,
                      cluster_std=1.0, random_state=0)
    ours = tsne(X, perplexity=25.0, n_iter=500, random_state=0)
    ref = TSNE(n_components=2, perplexity=25.0, init="pca",
               random_state=0).fit_transform(X)
    # Both should recover the cluster structure about equally well.
    assert _knn_agreement(ours, y) > 0.9
    assert _knn_agreement(ref, y) > 0.9
    tw_ours = trustworthiness(X, ours, n_neighbors=10)
    tw_ref = trustworthiness(X, ref, n_neighbors=10)
    assert tw_ours > tw_ref - 0.05


def test_tsne_separates_at_least_as_well_as_sne():
    # The crowding problem: with many clusters squeezed into 2-D, the Gaussian
    # SNE kernel packs them together while the heavy-tailed t-SNE kernel keeps
    # them apart.  t-SNE must separate cleanly and never do worse than SNE.
    X, y = make_blobs(n_samples=240, n_features=50, centers=8,
                      cluster_std=1.6, random_state=0)
    y_sne = sne(X, perplexity=30.0, n_iter=500, random_state=0)
    y_tsne = tsne(X, perplexity=30.0, n_iter=500, random_state=0)
    assert np.isfinite(y_sne).all() and np.isfinite(y_tsne).all()
    sil_sne = silhouette_score(y_sne, y)
    sil_tsne = silhouette_score(y_tsne, y)
    assert sil_tsne > 0.7                 # t-SNE cleanly separates the blobs
    assert sil_tsne >= sil_sne - 0.05     # and is never worse than SNE
