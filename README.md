# Partial-anchor Procrustes

**A small alignment error on paired anchors does not guarantee a stable map for
new points.** This project fits weighted rigid transformations between two vector
spaces and examines what changes when anchors leave directions uncovered, when
weak directions are perturbed, and when reflections are forbidden.

It implements the established SVD Procrustes solution, an independent
two-dimensional trigonometric reference, and reproducible synthetic experiments.
The examples are useful for thinking about embedding alignment and geometric
registration; no actual embedding model or real dataset is evaluated.

![Synthetic alignment audit](results/anchor_geometry.png)

## What the examples show

1. **Zero fit error with different predictions.** Four 3D anchors lie on the
   x-axis. Every proper rotation around that axis fits them exactly, while the
   query `(0,1,0)` can map anywhere on a unit circle. Two valid predictions are
   distance 2 apart. Even orientation-preserving alignment remains ambiguous.
2. **Reflections are a modeling decision.** A mirrored full-rank cloud has zero
   optimal orthogonal loss. Requiring determinant `+1` raises its optimal mean
   squared Euclidean error to exactly `4/3` in the analytic example.
3. **Full rank need not mean stability.** Two sets of anchor labels become
   arbitrarily close as the anchors' spread in two directions shrinks. Both are
   matched perfectly by different proper rotations, but the same query's
   predictions stay distance 2 apart.
4. **Known noise levels can inform weights.** In 64 seeded paired experiments,
   uniform and inverse-variance fits use the same noisy anchors and are evaluated
   against clean held-out targets. The output reports both mean errors and the
   Monte Carlo standard error of their paired difference. This is a result for
   the stated synthetic noise model, not a universal ranking of estimators.

## Reproduce

Python 3.11 or later; CI checks Python 3.11 and 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
anchor-audit --output results
```

The demo writes `metrics.json` and `anchor_geometry.png`. To keep the committed
artifacts intact, use `--output /tmp/anchor-audit`. NumPy is the core dependency;
Matplotlib and pytest support the figure and tests. Direct dependency versions
are pinned; transitive dependencies are not fully locked. Small floating-point
differences across BLAS implementations are expected.

All data are hand-built geometric examples or explicitly seeded synthetic
Gaussian arrays. There are no external downloads, private data, personal research
claims, or fitted real-world performance metrics.

## Minimal API

```python
import numpy as np
from anchor_alignment import fit

x = np.array([[0., 0.], [1., 0.], [0., 2.], [2., 3.]])
r = np.array([[0., -1.], [1., 0.]])
y = x @ r + [4., -2.]

model = fit(x, y, weights=[1, 2, 1, 3], proper=True)
query = np.array([[0.5, 1.]])
np.testing.assert_allclose(model.transform(query), query @ r + [4., -2.])
np.testing.assert_allclose(model.inverse_transform(model.transform(query)), query)
assert model.anchor_rank == 2
assert model.anchor_mse < 1e-25
```

Rows are observations and columns are coordinates. **Row correspondence must
already be known:** source row `i` is paired with target row `i`. The prediction
convention is `(query-source_mean) @ rotation + target_mean`, equivalently
`query @ rotation + translation`. Translation is always fitted. Scaling,
anisotropic deformation, and matching of unknown correspondences are not fitted.

`proper=False` allows all orthogonal maps, including reflections; `proper=True`
restricts the determinant to `+1`. Whether a reflection is permissible depends
on the application: arbitrary embedding axes and a physically oriented object
can call for different constraints.

## Weighted fitting

Normalize nonnegative weights to sum to one, and form weighted anchor means
`xbar` and `ybar`. Define centered rows `Xc`, `Yc` and the cross-covariance

```text
C = Xc^T diag(w) Yc = U diag(sigma) V^T.
```

The objective is the weighted mean squared **Euclidean distance per row**, not
per-coordinate MSE. For unrestricted orthogonal alignment, `R=U V^T`. For a
proper rotation, use

```text
R = U diag(1, ..., 1, det(U V^T)) V^T.
translation = ybar - xbar R.
```

Singular values are ordered from largest to smallest. The determinant correction
is applied to the smallest singular direction. Expanding the squared loss
reduces minimization to maximizing `trace(R^T C)`. When the unrestricted solution
has negative determinant, the difference between the optimal proper and
unrestricted losses is `4*sigma_min`; otherwise it is zero. The reported
`reflection_penalty` uses this identity for the computed floating-point spectrum,
regardless of the chosen constraint. It is not an interval-arithmetic certificate.

The actual anchor loss is evaluated from residuals, avoiding subtraction of
nearly equal squared norms. Weight normalization first divides by the maximum
weight to avoid overflow from a large common scale. A positive weight that would
underflow to zero during normalization is rejected. Exactly zero weights are
allowed and contribute to neither fitting nor span diagnostics.

## Two rank diagnostics, neither a guarantee

`anchor_rank` comes from the singular values of `sqrt(w) * Xc`, before squaring
them in a Gram matrix. `cross_rank` comes from `C`. The default threshold is
`rank_rtol=1e-12` times the largest singular value of the corresponding matrix.
These thresholds report numerical rank; they are not statistical tests or exact
algebraic rank determinations.

The fitted rotation always uses the full SVD. Changing `rank_rtol` changes
diagnostics, **not the fitted map**. This matters in the weak-anchor example:
small but nonzero cross-covariance directions still affect the fitted rotation,
even if they fall below the diagnostic threshold.

`anchor_span_distance(query)` returns the Euclidean distance from each query to
the numerically retained affine **source** anchor span. It is a coverage
diagnostic, not a prediction error bound, ambiguity diameter, or confidence
interval. Several caveats are explicit:

- For proper rotations, an uncovered one-dimensional complement need not leave
  freedom: the determinant constraint can fix its sign. The circle example has
  a two-dimensional complement, so proper rotations still vary continuously.
- Full source span is insufficient if the source-target cross-covariance loses
  rank. For example, a full-rank centered source paired with a constant target
  has zero cross-covariance; every rotation has the same loss.
- Near-zero singular values are a numerical and modeling concern, not proof of
  an exactly unidentifiable direction. Proper-rotation solutions can also be
  nonunique when a determinant correction interacts with repeated smallest
  singular values. No general uniqueness classifier is claimed.

Returned parameter arrays are read-only by default, and caller input arrays
are copied. Nonuniqueness means different SVD implementations can select
different representatives with the same objective value.

## Reconstructing the geometric counterexamples

For partial anchors, use `(-2,0,0)`, `(-1,0,0)`, `(1,0,0)`, and `(2,0,0)` as
both source and target. A rotation around the x-axis leaves every anchor fixed.
The figure displays the target coordinates 2 and 3 of the off-axis query, not a
confidence region estimated from data.

For weak anchors, take the six rows `±(1,0,0)`, `±(0,e,0)`, `±(0,0,e)` for
`e>0`. Compare target labels `Y1=X` and `Y2=X diag(1,-1,-1)`. Both maps have
determinant `+1`. Their anchor-label RMS difference is `4e/sqrt(6)`, tending
to zero, but their predictions of `(0,1,0)` are distance 2 apart. This is a
deterministic sensitivity construction, not a statistical uncertainty estimate.

For reflection, replace the spreads by `(3,2,1)` and reflect only coordinate 3.
With uniform weights the cross singular values are `(3,4/3,1/3)`, giving the
analytic proper-rotation penalty `4/3`.

## Noisy-anchor experiment

The seed is `20261207`. Each of 64 replicates draws 48 independent 3D standard
normal source anchors. A fixed proper rotation and translation generate their
clean targets. Independent isotropic Gaussian target noise has standard deviation
`0.02` for 32 anchors and `0.8` for the other 16. Inverse-variance weights use
those **known synthetic** noise levels. The source anchors are noiseless.

Each replicate then draws 256 independent query points and evaluates predictions
against their clean transformed targets. Both methods use the same anchors and
queries. Queries and clean test targets do not enter fitting. The paired mean
MSE reduction is uniform minus weighted; its Monte Carlo standard error is the
sample standard deviation of the 64 differences divided by `sqrt(64)`.

In the committed local run, the mean clean held-out MSE was `0.0287430` with
uniform weights and `0.0000832649` with inverse-variance weights. The paired
mean reduction was `0.0286598`, with Monte Carlo standard error `0.00242998`.
These numbers concern only the synthetic setup above. The maximum loss
discrepancy across the demo's 160 planar reference comparisons was approximately
`2.22e-15`.

This standard error measures replicate-to-replicate simulation uncertainty. It
is not uncertainty for an individual fitted transformation. Real applications
would need to estimate noise levels and handle source measurement error, wrong
correspondences, dependence, and transformation misspecification. Arbitrary
weights are supported but are not a robust-outlier procedure.

## Validation and scope

Tests cover known rigid maps and inverse transformations; analytic reflection
penalties; one-dimensional proper rotations; invariance to weight scaling,
integer replication and separate source/target translation; zero-weight rows;
constant and underdetermined anchors; off-span ambiguity; near-degenerate
sensitivity; rank-threshold separation; and invalid inputs.

The independent 2D reference uses scalar sums and maximizes sine/cosine scores
for rotations and reflections, without an SVD. Tests disable the SVD function
while running that reference. The demo also compares 160 seeded 2D cases across
both determinant constraints. The installed command is tested end to end.

The implementation supports 1–100,000 anchor rows and 1–32 coordinates with
finite numeric entries of magnitude at most `1e6`. Queries permit magnitude up
to `1e12`. Boolean, complex and string arrays, negative/all-zero weights,
incompatible shapes, and unsupported tolerances are rejected. Float64 arithmetic
can still lose information for extremely ill-conditioned or underflowing input
coordinates; no exact-arithmetic or worst-case accuracy guarantee is made.

Work is `O(n d^2 + d^3)` with dense SVDs, and storage is `O(n d + d^2)` for the
small-coordinate regime. There is no GPU, large-scale throughput, training-speed,
semantic equivalence, or real-model performance claim.

## References and provenance

- Schönemann, [*A Generalized Solution of the Orthogonal Procrustes Problem*](https://web.stanford.edu/class/cs273/refs/procrustes.pdf),
  Psychometrika (1966), gives the classical orthogonal least-squares solution,
  including deficient-rank settings.
- Kabsch, [*A Solution for the Best Rotation to Relate Two Sets of Vectors*](https://doi.org/10.1107/S0567739476001873)
  (1976), and Lawrence, Bernal and Witzgall,
  [*A Purely Algebraic Justification of the Kabsch–Umeyama Algorithm*](https://arxiv.org/abs/1902.03138)
  (2019), develop and justify the proper-rotation formulation.

The implementation, reference checks, synthetic experiments, and figures were
written for this repository. The underlying alignment methods are established;
no new-method claim is made. MIT licensed.
