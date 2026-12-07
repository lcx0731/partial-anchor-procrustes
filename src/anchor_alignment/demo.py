"""Synthetic anchor geometry and a paired noisy-anchor experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from .core import fit, weighted_mse
from .reference import planar_reference


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # A continuum of proper rotations agrees on the x-axis anchors.
    x = np.array([[-2., 0, 0], [-1., 0, 0], [1., 0, 0], [2., 0, 0]])
    query = np.array([[0., 1., 0.]])
    angles = np.linspace(0, 2*np.pi, 73)
    predictions = np.array([(query @ rotation_x(t))[0] for t in angles])
    residuals = [weighted_mse(x @ rotation_x(t), x) for t in angles]
    partial = fit(x, x, proper=True)
    require(max(residuals) == 0 and partial.anchor_rank == 1, "partial-anchor reference failed")
    require(np.linalg.norm(predictions[0]-predictions[36]) > 1.999999999, "ambiguity diameter failed")

    # A mirrored full-rank point cloud cannot be matched by a proper rotation.
    cloud = np.vstack([np.diag([3., 2., 1.]), -np.diag([3., 2., 1.])])
    reflected = cloud @ np.diag([1., 1., -1.]) + [2., -1., 0.5]
    unrestricted = fit(cloud, reflected)
    proper = fit(cloud, reflected, proper=True)
    require(unrestricted.anchor_mse < 1e-25 and abs(proper.anchor_mse-4/3) < 1e-12, "reflection analytic reference failed")
    require(abs(proper.anchor_mse-unrestricted.anchor_mse-unrestricted.reflection_penalty) < 1e-12, "reflection penalty identity failed")

    # Both datasets are exactly rigid; their labels become arbitrarily close.
    weak = []
    for epsilon in np.logspace(0, -8, 17):
        a = np.vstack([np.diag([1., epsilon, epsilon]), -np.diag([1., epsilon, epsilon])])
        b = a @ np.diag([1., -1., -1.])
        first, second = fit(a, a, proper=True), fit(a, b, proper=True)
        label_rms = np.sqrt(weighted_mse(a, b))
        query_gap = float(np.linalg.norm(first.transform(query)-second.transform(query)))
        require(max(first.anchor_mse, second.anchor_mse) < 1e-25 and abs(query_gap-2) < 1e-12, "weak-anchor construction failed")
        weak.append({"anchor_spread": float(epsilon), "label_rms_difference": float(label_rms),
                     "query_prediction_difference": query_gap,
                     "anchor_rank": first.anchor_rank, "cross_rank": first.cross_rank,
                     "minimum_cross_singular_value": float(first.cross_singular_values[-1])})

    rng = np.random.default_rng(20261207)
    truth, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(truth) < 0:
        truth[:, -1] *= -1
    translation = np.array([2., -1., 0.5])
    noise_sd = np.array([0.02]*32 + [0.8]*16)
    weights = 1/noise_sd**2
    replicates = []
    for repeat in range(64):
        anchors = rng.normal(size=(48, 3))
        noisy = anchors @ truth + translation + rng.normal(size=(48, 3))*noise_sd[:, None]
        heldout = rng.normal(size=(256, 3))
        clean = heldout @ truth+translation
        uniform, weighted = fit(anchors, noisy, proper=True), fit(anchors, noisy, weights, proper=True)
        replicates.append({"replicate": repeat,
                           "uniform_heldout_mse": weighted_mse(uniform.transform(heldout), clean),
                           "weighted_heldout_mse": weighted_mse(weighted.transform(heldout), clean)})
    differences = np.array([r["uniform_heldout_mse"]-r["weighted_heldout_mse"] for r in replicates])
    uniform_mean = float(np.mean([r["uniform_heldout_mse"] for r in replicates]))
    weighted_mean = float(np.mean([r["weighted_heldout_mse"] for r in replicates]))

    reference_rng = np.random.default_rng(318)
    reference_errors = []
    for _ in range(80):
        a, b = reference_rng.normal(size=(12, 2)), reference_rng.normal(size=(12, 2))
        w = reference_rng.uniform(0.01, 2, size=12)
        for constraint in (False, True):
            model = fit(a, b, w, proper=constraint)
            _, _, reference_loss = planar_reference(a, b, w, proper=constraint)
            reference_errors.append(abs(model.anchor_mse-reference_loss))
    require(max(reference_errors) < 1e-11, "independent planar reference failed")
    report = {
        "data": "Deterministic geometric constructions and seeded synthetic Gaussian anchor noise; no external or private data",
        "loss_convention": "Weighted mean squared Euclidean distance per row, not per coordinate",
        "partial_anchors": {"rank": partial.anchor_rank, "dimension": 3,
                            "maximum_anchor_mse_over_rotations": max(residuals),
                            "query_span_distance": float(partial.anchor_span_distance(query)[0]),
                            "alternative_query_predictions": predictions.tolist(), "prediction_diameter": 2.0},
        "reflection": {"orthogonal_mse": unrestricted.anchor_mse, "proper_rotation_mse": proper.anchor_mse,
                       "orthogonal_determinant": unrestricted.determinant, "proper_determinant": proper.determinant,
                       "predicted_loss_penalty": unrestricted.reflection_penalty, "analytic_proper_mse": "4/3"},
        "weak_anchors": weak,
        "noisy_anchors": {"seed": 20261207, "replicates": replicates, "anchor_rows": 48,
                          "clean_heldout_rows_per_replicate": 256, "noise_sd": noise_sd.tolist(),
                          "uniform_mean_heldout_mse": uniform_mean, "weighted_mean_heldout_mse": weighted_mean,
                          "paired_mean_mse_reduction": float(differences.mean()),
                          "paired_mc_standard_error": float(differences.std(ddof=1)/np.sqrt(len(differences))),
                          "scope": "64 independent synthetic replicates with known target-only isotropic noise variances; no universal ranking guarantee"},
        "validation": {"planar_reference_cases": len(reference_errors), "max_planar_loss_discrepancy": max(reference_errors),
                       "partial_anchor_geometry_passed": True, "reflection_identity_passed": True,
                       "weak_anchor_construction_passed": True},
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    plot(report, output)
    return report


def plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
    blue, orange = "#21618c", "#c65d22"
    ax = axes[0, 0]
    predictions = np.array(report["partial_anchors"]["alternative_query_predictions"])
    ax.plot(predictions[:, 1], predictions[:, 2], color=blue)
    ax.scatter([0], [0], marker="x", color="black", label="All anchors (projection)")
    ax.scatter([1, -1], [0, 0], color=orange, label="Two admissible query predictions")
    ax.set(aspect="equal", xlabel="Target coordinate 2", ylabel="Target coordinate 3", title="Zero anchor loss, a whole circle of query predictions")
    ax.legend(fontsize=7, loc="lower center")
    ax = axes[0, 1]
    row = report["reflection"]
    ax.bar(["Allow reflection", "Proper rotation"], [row["orthogonal_mse"], row["proper_rotation_mse"]], color=[blue, orange])
    ax.text(0, 0.04, "0 (up to rounding)", ha="center", fontsize=9)
    ax.text(1, 4/3+0.04, "4/3", ha="center")
    ax.set(ylim=(0, 1.55), ylabel="Weighted anchor MSE", title="A mirrored cloud exposes the determinant constraint")
    ax = axes[1, 0]
    rows = report["weak_anchors"]
    ax.loglog([r["anchor_spread"] for r in rows], [r["label_rms_difference"] for r in rows], ".-", color=blue, label="Change in anchor labels (RMS)")
    ax.loglog([r["anchor_spread"] for r in rows], [r["query_prediction_difference"] for r in rows], "--", color=orange, label="Change in query prediction")
    ax.set(xlabel="Anchor spread in two weak directions", ylabel="Euclidean change", title="Nearly identical anchors can select different maps")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    rows = report["noisy_anchors"]["replicates"]
    uniform, weighted = [r["uniform_heldout_mse"] for r in rows], [r["weighted_heldout_mse"] for r in rows]
    ax.scatter(uniform, weighted, color=blue, alpha=0.7, s=18)
    limits = [min(uniform+weighted)*0.6, max(uniform+weighted)*1.5]
    ax.plot(limits, limits, "--", color="#666666", label="Equal held-out error")
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits, xlabel="Uniform-weight held-out MSE", ylabel="Inverse-variance held-out MSE", title="64 paired synthetic noisy-anchor replicates")
    ax.legend(fontsize=8)
    fig.suptitle("Partial-anchor Procrustes | fit quality, geometry, and prediction stability", fontsize=14)
    fig.savefig(output / "anchor_geometry.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({"reflection": report["reflection"],
                      "noisy_anchors": {key: report["noisy_anchors"][key] for key in ("uniform_mean_heldout_mse", "weighted_mean_heldout_mse", "paired_mean_mse_reduction", "paired_mc_standard_error")},
                      "validation": report["validation"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
