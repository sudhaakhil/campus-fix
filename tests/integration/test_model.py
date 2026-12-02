"""Integration tests that load the real all-MiniLM-L6-v2 model.

Run with:  pytest -m model
They are skipped automatically if the model cannot be loaded (e.g. offline
with an empty Hugging Face cache) so the deterministic suite still runs.
"""

import numpy as np
import pytest

from campusfix.config import DATA_DIR, DEFAULT_MODEL
from campusfix.services.evaluation import compute_metrics, load_pairs, score_pairs
from campusfix.services.matching import SCOPE_ANY, Candidate, rank_matches
from campusfix.services.ml import try_load_embedding_service

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def model():
    svc, err = try_load_embedding_service(DEFAULT_MODEL)
    if svc is None:
        pytest.skip(f"model not available: {err}")
    return svc


def test_real_embeddings_are_384d_unit_vectors(model):
    v = model.encode(["The tap is leaking", "Wi-Fi is down"])
    assert v.shape == (2, 384)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_encoding_is_deterministic(model):
    a = model.encode(["Projector not working in room 204"])
    b = model.encode(["Projector not working in room 204"])
    assert np.allclose(a, b, atol=1e-6)


def test_paraphrase_scores_higher_than_unrelated(model):
    base, para, other = model.encode(
        [
            "Water is dripping from the bathroom ceiling.",
            "There is a leak from the roof of the washroom.",
            "The library printer keeps jamming.",
        ]
    )
    assert float(base @ para) > float(base @ other) + 0.2


def test_real_ranking_puts_paraphrase_first(model):
    texts = [
        "Ceiling fan is not rotating in my room.",
        "Wi-Fi keeps disconnecting on the second floor.",
        "The washroom tap will not close.",
    ]
    cands = [Candidate(public_id=f"CF-{i}", title=t, description="", building="BH1") for i, t in enumerate(texts)]
    vecs = model.encode(texts)
    q = model.encode(["The fan in the room has stopped spinning."])[0]
    res = rank_matches(q, cands, vecs, building="BH1", threshold=0.0, scope=SCOPE_ANY)
    assert res[0].candidate.public_id == "CF-0"


def test_test_split_beats_trivial_baseline(model):
    """Sanity check, not a performance claim: F1 must beat 'predict everything duplicate'."""
    df = score_pairs(load_pairs(DATA_DIR / "labeled_pairs.csv"), model)
    test = df[df["split"] == "test"]
    from campusfix.config import DEFAULT_THRESHOLD

    m = compute_metrics(test["label"], test["score"], DEFAULT_THRESHOLD)
    pos_rate = test["label"].mean()
    trivial_f1 = 2 * pos_rate / (1 + pos_rate)
    assert m.f1 > trivial_f1
