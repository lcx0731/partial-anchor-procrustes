"""Independent 2D trigonometric reference: no SVD or alignment implementation."""

from math import atan2, cos, fsum, hypot, sin

import numpy as np


def planar_reference(x, y, weights=None, *, proper=False):
    """Maximize the rotation and reflection sinusoidal scores in two dimensions.

    Intended for valid small reference cases. Centers and covariance are formed
    by scalar fsum operations, separately from the vectorized implementation.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or x.shape != y.shape or x.shape[1] != 2 or len(x) == 0:
        raise ValueError("reference requires matching nonempty two-column arrays")
    w = [1.0]*len(x) if weights is None else list(map(float, weights))
    scale = max(w)
    w = [v/scale for v in w]
    total = fsum(w)
    w = [v/total for v in w]
    xm = np.array([fsum(w[i]*x[i, j] for i in range(len(x))) for j in range(2)])
    ym = np.array([fsum(w[i]*y[i, j] for i in range(len(x))) for j in range(2)])
    a, b, c, d = [fsum(w[i]*(x[i, j]-xm[j])*(y[i, k]-ym[k]) for i in range(len(x))) for j, k in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    candidates = [(hypot(a+d, c-b), atan2(c-b, a+d), False)]
    if not proper:
        candidates.append((hypot(a-d, c+b), atan2(c+b, a-d), True))
    _, angle, reflect = max(candidates, key=lambda row: row[0])
    r = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
    if reflect:
        r[:, 1] *= -1
    predictions = (x-xm) @ r+ym
    loss = fsum(w[i]*fsum(float(v)**2 for v in predictions[i]-y[i]) for i in range(len(x)))
    return r, ym-xm@r, loss
