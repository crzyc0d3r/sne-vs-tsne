"""Small, offline toy datasets used by the demo and the tests.

Everything here is generated locally with scikit-learn -- no downloads.
"""
import numpy as np
from sklearn.datasets import load_digits as _load_digits
from sklearn.datasets import make_blobs


def digits(n_per_class=60, classes=None, random_state=0):
    """A subsample of the 8x8 handwritten-digits dataset (64-D, pixels in [0, 1]).

    This is the canonical dataset for showing that SNE crowds the ten digit
    clusters together while t-SNE pulls them apart.
    """
    data = _load_digits()
    X, y = data.data.astype(np.float64), data.target
    if classes is not None:
        mask = np.isin(y, classes)
        X, y = X[mask], y[mask]
    if n_per_class is not None:
        rng = np.random.default_rng(random_state)
        keep = []
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            take = min(n_per_class, idx.size)
            keep.extend(rng.choice(idx, size=take, replace=False))
        keep = np.array(sorted(keep))
        X, y = X[keep], y[keep]
    X = X / 16.0                       # pixel intensities 0..16 -> 0..1
    return X, y


def high_dim_blobs(n_samples=400, n_features=50, centers=8, cluster_std=1.6,
                   random_state=0):
    """Isotropic Gaussian blobs in high dimensions.

    With many centres squeezed from ``n_features`` dims into 2-D, the crowding
    problem of Gaussian-kernel SNE becomes very visible.
    """
    X, y = make_blobs(n_samples=n_samples, n_features=n_features, centers=centers,
                      cluster_std=cluster_std, random_state=random_state)
    return X.astype(np.float64), y
