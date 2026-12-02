import numpy as np
import pytest

from campusfix.services.ml import (
    complaint_text,
    cosine_similarity,
    cosine_similarity_matrix,
    l2_normalize,
)


def test_l2_normalize_gives_unit_rows_and_handles_zero():
    v = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(v[0]), 1.0)
    assert np.allclose(v[1], 0.0)  # no NaN for the zero vector


def test_cosine_known_values():
    assert cosine_similarity(np.array([1, 0]), np.array([1, 0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1, 0]), np.array([-1, 0])) == pytest.approx(-1.0)
    assert cosine_similarity(np.array([1, 1]), np.array([1, 0])) == pytest.approx(1 / np.sqrt(2))


def test_cosine_is_scale_invariant():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.5, 1.0])
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(10 * a, 0.1 * b))


def test_matrix_matches_manual_formula():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(3, 5)), rng.normal(size=(4, 5))
    m = cosine_similarity_matrix(a, b)
    manual = np.array([[x @ y / (np.linalg.norm(x) * np.linalg.norm(y)) for y in b] for x in a])
    assert m.shape == (3, 4)
    assert np.allclose(m, manual, atol=1e-6)


def test_complaint_text_joins_title_and_description():
    assert complaint_text(" Fan broken ", " Not rotating. ") == "Fan broken. Not rotating."
    assert complaint_text("Only title", "") == "Only title"
