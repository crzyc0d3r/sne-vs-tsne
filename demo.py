"""End-to-end demo: reproduce the SNE-vs-t-SNE comparison as PNG figures.

Run::

    python demo.py

Three figures are written to ``./figures/``:

    kernel_tails.png          Gaussian vs Student-t similarity kernels.
    digits_sne_vs_tsne.png    64-D handwritten digits projected to 2-D.
    blobs_sne_vs_tsne.png     8 Gaussian blobs in 50-D projected to 2-D.

The digit / blob figures show the paper's headline result: SNE crowds the
clusters together, t-SNE separates them.  The printed silhouette scores put a
number on that difference.
"""
import os
import time

from sklearn.metrics import silhouette_score

from sne_tsne import sne, tsne
from sne_tsne.datasets import digits, high_dim_blobs
from sne_tsne.plotting import plot_embeddings, plot_kernel_tails

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")


def _run_pair(X, name, perplexity, n_iter, seed=0):
    t0 = time.time()
    y_sne = sne(X, perplexity=perplexity, n_iter=n_iter, random_state=seed)
    y_tsne = tsne(X, perplexity=perplexity, n_iter=n_iter, random_state=seed)
    print("  %-7s computed SNE + t-SNE in %.1fs" % (name, time.time() - t0))
    return y_sne, y_tsne


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    print("1/3  kernel-tail illustration ...")
    plot_kernel_tails(os.path.join(FIG_DIR, "kernel_tails.png"))

    print("2/3  handwritten digits (64-D -> 2-D) ...")
    x_digits, y_digits = digits(n_per_class=60, random_state=0)
    ys, yt = _run_pair(x_digits, "digits", perplexity=30.0, n_iter=600)
    plot_embeddings(
        {"SNE  (Gaussian low-dim)": ys, "t-SNE  (Student-t low-dim)": yt},
        y_digits,
        "Handwritten digits (64-D -> 2-D): SNE crowds, t-SNE separates",
        os.path.join(FIG_DIR, "digits_sne_vs_tsne.png"),
    )
    print("       silhouette  SNE=%.3f  t-SNE=%.3f"
          % (silhouette_score(ys, y_digits), silhouette_score(yt, y_digits)))

    print("3/3  high-dimensional blobs (50-D -> 2-D) ...")
    x_blobs, y_blobs = high_dim_blobs(n_samples=240, n_features=50, centers=8,
                                      cluster_std=1.6, random_state=0)
    ysb, ytb = _run_pair(x_blobs, "blobs", perplexity=30.0, n_iter=500)
    plot_embeddings(
        {"SNE  (Gaussian low-dim)": ysb, "t-SNE  (Student-t low-dim)": ytb},
        y_blobs,
        "8 Gaussian blobs (50-D -> 2-D): the crowding problem and its fix",
        os.path.join(FIG_DIR, "blobs_sne_vs_tsne.png"),
    )
    print("       silhouette  SNE=%.3f  t-SNE=%.3f"
          % (silhouette_score(ysb, y_blobs), silhouette_score(ytb, y_blobs)))

    print("done -> figures written to %s" % FIG_DIR)


if __name__ == "__main__":
    main()
