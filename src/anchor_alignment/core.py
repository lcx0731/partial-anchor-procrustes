"""Weighted SVD alignment using row vectors: target = source @ R + translation."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


def points(values, name, dimension=None, limit=1e6):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.ndim != 2 or not 1 <= raw.shape[0] <= 100_000 or not 1 <= raw.shape[1] <= 32:
        raise ValueError(f"{name} must be a real numeric matrix with 1..100000 rows and 1..32 columns")
    result = np.array(raw, dtype=float, copy=True)
    if dimension is not None and result.shape[1] != dimension:
        raise ValueError(f"{name} has the wrong feature dimension")
    if not np.isfinite(result).all() or np.max(np.abs(result)) > limit:
        raise ValueError(f"{name} entries must be finite and at most {limit:g} in absolute value")
    return result


def normalized_weights(weights, n):
    if weights is None:
        return np.full(n, 1/n)
    raw = np.asarray(weights)
    if raw.dtype.kind not in "fiu" or raw.shape != (n,):
        raise ValueError("weights must be a real vector matching the rows")
    w = np.array(raw, dtype=float, copy=True)
    if not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be finite, nonnegative, and not all zero")
    # Scaling before summation avoids overflow from a large common weight scale.
    w /= w.max()
    w /= w.sum()
    if np.any((raw > 0) & (w == 0)):
        raise ValueError("weight dynamic range underflows normalization")
    return w


def readonly(value):
    result = np.array(value, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def weighted_mse(predicted, target, weights=None):
    """Weighted mean squared Euclidean distance per row (not per coordinate)."""
    predicted = points(predicted, "predicted", limit=1e12)
    target = points(target, "target", predicted.shape[1], limit=1e12)
    if predicted.shape != target.shape:
        raise ValueError("predicted and target shapes must agree")
    w = normalized_weights(weights, len(predicted))
    return float(w @ np.sum((predicted-target)**2, axis=1))


@dataclass(frozen=True)
class Alignment:
    rotation: np.ndarray
    source_mean: np.ndarray
    target_mean: np.ndarray
    anchor_basis: np.ndarray
    anchor_singular_values: np.ndarray
    cross_singular_values: np.ndarray
    anchor_rank: int
    cross_rank: int
    proper: bool
    rank_rtol: float
    anchor_mse: float
    determinant: float
    orthogonality_error: float
    reflection_penalty: float

    @property
    def translation(self):
        return self.target_mean-self.source_mean @ self.rotation

    def transform(self, values):
        x = points(values, "query", self.rotation.shape[0], limit=1e12)
        return (x-self.source_mean) @ self.rotation + self.target_mean

    def inverse_transform(self, values):
        y = points(values, "target query", self.rotation.shape[0], limit=1e12)
        return (y-self.target_mean) @ self.rotation.T + self.source_mean

    def anchor_span_distance(self, values):
        """Distance to the numerically retained affine SOURCE anchor span.

        This is geometry, not a prediction error bound or confidence interval.
        Rank tolerance changes this diagnostic, never the fitted rotation.
        """
        q = points(values, "query", self.rotation.shape[0], limit=1e12)-self.source_mean
        residual = q - (q @ self.anchor_basis) @ self.anchor_basis.T
        return np.linalg.norm(residual, axis=1)


def fit(source, target, weights=None, *, proper=False, rank_rtol=1e-12):
    """Minimize sum_i w_i ||(x_i-xbar)R+ybar-y_i||^2 with R^T R=I.

    Set proper=True to require determinant +1. Always fit translation, never
    scale. Row i in source MUST correspond to row i in target. Numerical rank
    diagnostics do not truncate the SVD used for fitting.
    """
    x = points(source, "source")
    y = points(target, "target", x.shape[1])
    if x.shape != y.shape:
        raise ValueError("paired source and target shapes must agree")
    if type(proper) is not bool:
        raise ValueError("proper must be a boolean")
    if isinstance(rank_rtol, (bool, np.bool_)) or not isinstance(rank_rtol, Real) or not np.isfinite(rank_rtol) or not 0 <= rank_rtol < 1:
        raise ValueError("rank_rtol must be a real number in [0,1)")
    w = normalized_weights(weights, len(x))
    # Center relative to a positive-weight row; constant anchors remain exact.
    pivot = int(np.argmax(w))
    xm = x[pivot] + w @ (x-x[pivot])
    ym = y[pivot] + w @ (y-y[pivot])
    xc, yc = x-xm, y-ym
    covariance = (xc * w[:, None]).T @ yc
    u, singular, vt = np.linalg.svd(covariance)
    signs = np.ones(x.shape[1])
    unrestricted_determinant = float(np.linalg.det(u @ vt))
    if proper and unrestricted_determinant < 0:
        signs[-1] = -1
    rotation = (u * signs) @ vt
    # Use SVD of the weighted design, not its squared Gram matrix, for geometry.
    design = np.sqrt(w[:, None]) * xc
    _, sx, vtx = np.linalg.svd(design, full_matrices=(len(x) < x.shape[1]))
    rank_x = int(np.sum(sx > rank_rtol*sx[0])) if sx[0] > 0 else 0
    rank_c = int(np.sum(singular > rank_rtol*singular[0])) if singular[0] > 0 else 0
    basis = vtx[:rank_x].T
    residual = xc @ rotation-yc
    mse = float(w @ np.sum(residual**2, axis=1))
    # Difference of optimal SO(d) and O(d) objectives for the computed spectrum.
    penalty = 4*float(singular[-1]) if unrestricted_determinant < 0 else 0.0
    return Alignment(readonly(rotation), readonly(xm), readonly(ym), readonly(basis),
                     readonly(sx), readonly(singular), rank_x, rank_c, proper,
                     float(rank_rtol), mse, float(np.linalg.det(rotation)),
                     float(np.linalg.norm(rotation.T @ rotation-np.eye(x.shape[1]), ord="fro")), penalty)
