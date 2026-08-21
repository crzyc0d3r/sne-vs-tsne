"""Matplotlib helpers that save the comparison figures as PNGs."""
import numpy as np
import matplotlib

matplotlib.use("Agg")               # headless / offline backend
import matplotlib.pyplot as plt      # noqa: E402


def plot_embeddings(embeddings, labels, title, path, point_size=16, legend=True):
    """Scatter one or more 2-D embeddings side by side, coloured by label.

    ``embeddings`` maps a panel title to an ``(n, 2)`` array.
    """
    names = list(embeddings.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 5.6),
                             squeeze=False)
    axes = axes[0]
    scatter = None
    for ax, name in zip(axes, names):
        Y = embeddings[name]
        scatter = ax.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10",
                             s=point_size, alpha=0.85, linewidths=0)
        ax.set_title(name, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        for spine in ax.spines.values():
            spine.set_visible(False)
    if legend and scatter is not None:
        handles, _ = scatter.legend_elements(prop="colors")
        classes = [str(c) for c in np.unique(labels)]
        fig.legend(handles, classes, title="class", loc="center right",
                   frameon=False, bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_kernel_tails(path, p0=0.2):
    """Illustrate why a heavier tail fixes crowding.

    For the same similarity ``p0`` (the dashed horizontal line), the Student-t
    kernel permits a *larger* distance in the 2-D map than the Gaussian kernel,
    so non-neighbours are free to spread out.
    """
    d = np.linspace(0.0, 5.0, 600)
    gaussian = np.exp(-d ** 2)
    student = 1.0 / (1.0 + d ** 2)
    d_gauss = np.sqrt(-np.log(p0))         # solves exp(-d^2) = p0
    d_student = np.sqrt(1.0 / p0 - 1.0)    # solves 1/(1+d^2) = p0

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.plot(d, gaussian, lw=2.4, color="#1f77b4",
            label=r"Gaussian  $e^{-d^2}$  (SNE)")
    ax.plot(d, student, lw=2.4, color="#d62728",
            label=r"Student-t  $1/(1+d^2)$  (t-SNE)")
    ax.axhline(p0, color="black", lw=1.1, ls="--")
    ax.plot([d_gauss, d_gauss], [0, p0], color="#1f77b4", ls=":", lw=1.6)
    ax.plot([d_student, d_student], [0, p0], color="#d62728", ls=":", lw=1.6)
    ax.annotate("same similarity,\nlarger map distance",
                xy=(d_student, p0), xytext=(d_student + 0.35, p0 + 0.2),
                arrowprops=dict(arrowstyle="->", color="black"), fontsize=10)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("distance between two points in the 2-D map")
    ax.set_ylabel("unnormalised similarity")
    ax.set_title("Heavier tails let t-SNE push non-neighbours farther apart")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
