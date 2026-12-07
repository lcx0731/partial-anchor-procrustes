import numpy as np
import pytest

from anchor_alignment import fit, weighted_mse
from anchor_alignment.demo import rotation_x
from anchor_alignment.reference import planar_reference


def test_recovers_full_rank_rigid_map_and_inverse():
    rng = np.random.default_rng(7)
    x, query = rng.normal(size=(20, 3)), rng.normal(size=(10, 3))
    r, t = rotation_x(0.7), np.array([4, -2, 0.5])
    model = fit(x, x@r+t, proper=True)
    np.testing.assert_allclose(model.rotation, r, atol=2e-15)
    np.testing.assert_allclose(model.translation, t, atol=2e-15)
    np.testing.assert_allclose(model.transform(query), query@r+t, atol=3e-15)
    np.testing.assert_allclose(model.inverse_transform(model.transform(query)), query, atol=3e-15)
    assert model.anchor_mse < 1e-28 and model.anchor_rank == model.cross_rank == 3
    assert model.orthogonality_error < 3e-15


def test_reflection_constraint_has_known_objective_penalty():
    x = np.vstack([np.diag([3., 2., 1.]), -np.diag([3., 2., 1.])])
    y = x @ np.diag([1., 1., -1.]) + [2, -1, 0.5]
    full, proper = fit(x, y), fit(x, y, proper=True)
    assert full.determinant < -0.999 and proper.determinant > 0.999
    assert full.anchor_mse < 1e-28
    assert abs(proper.anchor_mse-4/3) < 1e-13
    assert abs(proper.anchor_mse-full.anchor_mse-full.reflection_penalty) < 1e-13


def test_independent_two_dimensional_sinusoidal_reference(monkeypatch):
    rng = np.random.default_rng(43)
    original = np.linalg.svd
    for _ in range(60):
        x, y, w = rng.normal(size=(9, 2)), rng.normal(size=(9, 2)), rng.uniform(0.01, 2, size=9)
        for proper in (False, True):
            model = fit(x, y, w, proper=proper)
            def forbidden(*args, **kwargs):
                raise AssertionError("planar reference must not call SVD")
            monkeypatch.setattr(np.linalg, "svd", forbidden)
            r, t, loss = planar_reference(x, y, w, proper=proper)
            monkeypatch.setattr(np.linalg, "svd", original)
            assert abs(loss-model.anchor_mse) < 2e-12
            np.testing.assert_allclose(model.transform(x), x@r+t, atol=3e-12)


def test_weights_scale_replication_zero_rows_and_translation_equivariance():
    x = np.array([[0., 0], [1, 0], [0, 2], [2, 3]])
    y = np.array([[1., 1], [2, 0], [0, 3], [4, 2]])
    w = np.array([1, 2, 3, 0])
    model = fit(x, y, w)
    for scale in (1e-280, 1e280):
        np.testing.assert_allclose(fit(x, y, w*scale).rotation, model.rotation, atol=2e-15)
    duplicated = fit(np.repeat(x, w, axis=0), np.repeat(y, w, axis=0))
    np.testing.assert_allclose(duplicated.rotation, model.rotation, atol=2e-15)
    x2, y2 = x.copy(), y.copy()
    x2[-1], y2[-1] = 1e5, -1e5
    np.testing.assert_allclose(fit(x2, y2, w).rotation, model.rotation, atol=2e-15)
    shifted = fit(x+[7, -5], y+[-2, 4], w)
    np.testing.assert_allclose(shifted.transform(x+[7, -5]), model.transform(x)+[-2, 4], atol=1e-14)


def test_partial_anchors_admit_distinct_proper_maps_with_same_zero_loss():
    x = np.array([[-2., 0, 0], [-1, 0, 0], [1, 0, 0], [2, 0, 0]])
    q = np.array([[0., 1, 0]])
    model = fit(x, x, proper=True)
    assert model.anchor_rank == model.cross_rank == 1
    np.testing.assert_allclose(model.anchor_span_distance(q), [1])
    np.testing.assert_allclose(model.anchor_span_distance(x), np.zeros(4))
    first, second = rotation_x(0), rotation_x(np.pi)
    assert weighted_mse(x@first, x) == weighted_mse(x@second, x) == 0
    assert np.linalg.norm(q@first-q@second) == 2
    assert np.linalg.det(first) > 0.999 and np.linalg.det(second) > 0.999


def test_rank_threshold_is_diagnostic_only_and_weak_anchors_can_be_unstable():
    epsilon = 1e-8
    x = np.vstack([np.diag([1., epsilon, epsilon]), -np.diag([1., epsilon, epsilon])])
    y = x @ np.diag([1., -1., -1.])
    first = fit(x, x, proper=True)
    second = fit(x, y, proper=True)
    looser = fit(x, y, proper=True, rank_rtol=0.1)
    assert second.anchor_rank == 3 and second.cross_rank == 1
    assert looser.anchor_rank == 1
    np.testing.assert_array_equal(looser.rotation, second.rotation)
    assert second.anchor_mse < 1e-28
    assert np.linalg.norm(first.transform([[0, 1, 0]])-second.transform([[0, 1, 0]])) == 2
    assert np.sqrt(weighted_mse(x, y)) < 2e-8


def test_full_source_span_is_not_sufficient_for_cross_covariance_identification():
    x = np.array([[1., 0], [-1, 0], [0, 1], [0, -1]])
    model = fit(x, np.zeros_like(x))
    assert model.anchor_rank == 2 and model.cross_rank == 0
    assert abs(model.anchor_mse-1) < 1e-15
    assert weighted_mse(x, np.zeros_like(x)) == weighted_mse(-x, np.zeros_like(x)) == 1


def test_constant_anchors_and_single_row_have_zero_retained_span():
    x = np.full((7, 3), 0.1)
    model = fit(x, x+1, np.arange(1, 8))
    assert model.anchor_rank == model.cross_rank == 0
    one = fit([[1, 2, 3]], [[4, 5, 6]], proper=True)
    assert one.anchor_rank == 0 and one.anchor_mse == 0
    np.testing.assert_allclose(one.transform([[1, 2, 3]]), [[4, 5, 6]])


def test_one_dimensional_proper_rotation_excludes_sign_flip():
    x, y = [[-1], [1]], [[1], [-1]]
    assert fit(x, y).anchor_mse == 0
    assert fit(x, y, proper=True).anchor_mse == 4


def test_fit_preserves_inputs_and_returns_read_only_arrays():
    x, y, w = np.eye(3), np.eye(3)*2, np.array([1., 2, 3])
    copies = [a.copy() for a in (x, y, w)]
    model = fit(x, y, w)
    for a, b in zip((x, y, w), copies):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        model.rotation[0, 0] = 7


@pytest.mark.parametrize("x,y,w", [
    ([1, 2], [1, 2], None), ([[True]], [[1]], None), ([[1j]], [[1]], None),
    ([["1"]], [[1]], None), ([[float("nan")]], [[1]], None),
    ([[1e7]], [[1]], None), ([[1]], [[1, 2]], None),
    ([[1]], [[1]], [0]), ([[1]], [[1]], [-1]), ([[1]], [[1]], [True]),
    ([[1]], [[1]], [float("inf")]), ([[1]], [[1]], [1, 2]),
    ([[0], [1]], [[0], [1]], [1e-300, 1e300]),
])
def test_invalid_inputs_and_underflowing_weights_rejected(x, y, w):
    with pytest.raises(ValueError):
        fit(x, y, w)


@pytest.mark.parametrize("options", [{"proper": 1}, {"rank_rtol": -1}, {"rank_rtol": 1}, {"rank_rtol": True}, {"rank_rtol": float("nan")}])
def test_invalid_options_rejected(options):
    with pytest.raises(ValueError):
        fit([[1]], [[2]], **options)
