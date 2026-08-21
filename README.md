# SNE vs. t-SNE, from scratch

A tiny, readable **NumPy** implementation of **SNE** and **t-SNE** built to make one
idea concrete: the two algorithms are almost identical, and the single change that
separates crowded clusters is swapping a **Gaussian** low-dimensional kernel for a
heavy-tailed **Student-t** kernel.

## What & why

Both SNE and t-SNE project high-dimensional data down to 2-D for visualisation by:

1. **High-dimensional affinities `P`.** For every point *i*, turn Euclidean
   distances to all other points into a Gaussian neighbour distribution whose width
   is tuned (per point, by binary search) so its **perplexity** matches a target.
   The conditionals are symmetrised into a joint distribution `P`.
2. **Low-dimensional affinities `Q`.** Randomly place a 2-D counterpart for each
   point and turn *its* pairwise distances into a similarity distribution `Q`.
3. **Match `P` and `Q`.** Minimise the Kullback-Leibler divergence
   `KL(P || Q)` by gradient descent, so the map preserves neighbourhoods.

**The crowding problem.** In high dimensions there is lots of room for points to
spread out. Squeeze everything into 2-D and that room disappears. A **Gaussian**
low-dimensional kernel has light tails, so moderately distant points are assigned
tiny similarities and the gradient never pushes them far enough apart. Clusters end
up crowded together.

**The fix (t-SNE).** Use a **Student-t** kernel (one degree of freedom) in the
low-dimensional map. Its heavier tail means two points can sit *farther apart* in
2-D and still carry the same similarity, so close neighbours stay close while
everything else gets room to breathe. Clusters separate cleanly.

In this project **that is literally the only difference** between the two methods:

| step | SNE | t-SNE |
|------|-----|-------|
| high-dim `P` (perplexity Gaussian) | same | same |
| optimiser (early exaggeration, momentum, gains) | same | same |
| **low-dim kernel** | `exp(-d^2)` (Gaussian) | `1 / (1 + d^2)` (Student-t) |
| KL gradient wrt `y_i` | `4 Σ (P-Q)_ij (y_i-y_j)` | `4 Σ (P-Q)_ij num_ij (y_i-y_j)` |

## Code map

| Path | Responsibility |
|------|----------------|
| `sne_tsne/__init__.py` | Package exports (`sne`, `tsne`, `embed`, affinity helpers). |
| `sne_tsne/affinities.py` | High-dimensional side: squared distances, per-point perplexity binary search, and the symmetric joint distribution `P`. Shared by both methods. |
| `sne_tsne/embedding.py` | The engine: low-dim Gaussian / Student-t kernels, the analytic KL gradient + cost, and the momentum-with-gains gradient-descent loop. `sne()` / `tsne()` pick the kernel. |
| `sne_tsne/datasets.py` | Offline toy data: a subsample of the 8x8 digits dataset and high-dimensional Gaussian blobs. |
| `sne_tsne/plotting.py` | Saves the figures: side-by-side embedding scatters and the Gaussian-vs-Student-t kernel-tail illustration. |
| `demo.py` | Runs everything end to end and writes three PNGs to `figures/`, printing silhouette scores. |
| `tests/test_embeddings.py` | Correctness: distances vs. scikit-learn, perplexity calibration, `P` invariants, **finite-difference gradient checks**, neighbourhood preservation, a **scikit-learn t-SNE cross-check**, and "t-SNE separates at least as well as SNE". |
| `conftest.py` | Puts the repo root on `sys.path` for `pytest`. |
| `requirements.txt` / `.gitignore` | Dependencies and ignore rules (`figures/` is generated). |

## How the pieces fit together

```mermaid
flowchart TD
    X["High-dim data X (n x d)"] --> A["affinities.py<br/>perplexity Gaussian -> joint P"]
    A --> E["embedding.py<br/>gradient descent on KL(P || Q)"]
    K{"low-dim kernel?"} --> E
    K -->|"Gaussian exp(-d^2)"| SNE["method='sne'"]
    K -->|"Student-t 1/(1+d^2)"| TSNE["method='tsne'"]
    E --> Y["2-D embedding Y (n x 2)"]
    Y --> P["plotting.py -> figures/*.png"]
    D["datasets.py<br/>digits / blobs"] --> X
    Y --> T["tests: gradient check + sklearn cross-check"]
```

## Run it

```bash
# 1. install (add --break-system-packages if your Python is externally managed)
pip install -r requirements.txt

# 2. run the tests (gradient checks + scikit-learn cross-check)
pytest -q

# 3. generate the figures in ./figures/
python demo.py
```

Minimal API:

```python
from sne_tsne import sne, tsne
from sne_tsne.datasets import digits

X, y = digits(n_per_class=60)
Y_sne  = sne(X,  perplexity=30, random_state=0)   # Gaussian  low-dim kernel
Y_tsne = tsne(X, perplexity=30, random_state=0)   # Student-t low-dim kernel
```

`figures/kernel_tails.png` shows why the heavy tail matters; `digits_sne_vs_tsne.png`
and `blobs_sne_vs_tsne.png` show SNE crowding the clusters while t-SNE separates them.

## Notes on the SNE optimiser

The Gaussian low-dimensional kernel gives SNE a much *stiffer* gradient than the
Student-t kernel: its light tail means almost no long-range repulsion, so at the
same learning rate SNE tends to (a) stay stuck in a crowded configuration and
(b) diverge numerically if pushed. Two small, honest safeguards keep the shared
optimiser usable for both methods:

- **Gradient clipping** (`max_grad_norm`) caps each point's step. It is a no-op
  for t-SNE and only ever binds for the runaway Gaussian gradient.
- The Gaussian `Q` is computed as a numerically stable soft-max over distances.

The **digits** example is the reliable, *converged* illustration of crowding
(SNE stays around silhouette ~0.35, t-SNE ~0.44). Isotropic Gaussian **blobs**
are easy: whether SNE crowds them or separates them depends on how many points
per cluster it has to work with, which is itself a symptom of that weak
long-range repulsion. The demo uses a blob setting where the effect is vivid.

## References

- G. Hinton and S. Roweis, *Stochastic Neighbor Embedding*, NIPS 2002 —
  <https://papers.nips.cc/paper/2002/hash/6150ccc6069bea6b5716254057a194ef-Abstract.html>
- L. van der Maaten and G. Hinton, *Visualizing Data using t-SNE*, JMLR 2008 —
  <https://www.jmlr.org/papers/v9/vandermaaten08a.html>
- scikit-learn t-SNE user guide —
  <https://scikit-learn.org/stable/modules/manifold.html#t-sne>

This is a standalone educational reimplementation. For production use prefer
`sklearn.manifold.TSNE` (Barnes-Hut / FFT accelerations, well-tuned defaults).
