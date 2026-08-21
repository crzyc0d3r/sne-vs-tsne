"""From-scratch NumPy implementations of SNE and t-SNE.

Both algorithms share the same high-dimensional affinity computation
(:func:`sne_tsne.affinities.joint_probabilities`) and the same
gradient-descent optimiser (:func:`sne_tsne.embedding.embed`).  They differ in
exactly one place: the kernel used to turn low-dimensional distances into
similarities.

    * SNE   uses a Gaussian kernel    ``exp(-d^2)``      -> crowds clusters.
    * t-SNE uses a Student-t kernel    ``1 / (1 + d^2)``  -> separates clusters.

That single change (a light tail vs. a heavy tail) is what fixes the
"crowding problem" and gives t-SNE its well-separated clusters.
"""
from .affinities import (
    conditional_probabilities,
    joint_probabilities,
    pairwise_sq_dists,
)
from .embedding import embed, sne, tsne

__all__ = [
    "pairwise_sq_dists",
    "conditional_probabilities",
    "joint_probabilities",
    "embed",
    "sne",
    "tsne",
]
__version__ = "0.1.0"
