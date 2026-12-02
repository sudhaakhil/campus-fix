import numpy as np
import pytest

from campusfix.services.matching import (
    SCOPE_ANY,
    SCOPE_SAME_BUILDING,
    Candidate,
    find_duplicate_pairs,
    group_pairs,
    location_level,
    rank_matches,
)


def cand(pid, building="BH1", floor="1", room="101"):
    return Candidate(public_id=pid, title=pid, description="", building=building, floor=floor, room=room)


CANDS = [cand("CF-1"), cand("CF-2"), cand("CF-3", building="Library"), cand("CF-4")]
VECS = np.array(
    [
        [1.0, 0.0, 0.0],  # identical to query
        [0.8, 0.6, 0.0],  # cos = 0.8
        [0.9, 0.1, 0.0],  # high, but other building
        [0.0, 1.0, 0.0],  # cos = 0
    ]
)
Q = np.array([1.0, 0.0, 0.0])


def test_ranking_order_and_scores():
    res = rank_matches(Q, CANDS, VECS, building="BH1", threshold=0.5, scope=SCOPE_ANY)
    assert [m.candidate.public_id for m in res] == ["CF-1", "CF-3", "CF-2"]
    assert [m.rank for m in res] == [1, 2, 3]
    assert res[0].score == pytest.approx(1.0)
    assert res[2].score == pytest.approx(0.8)


def test_threshold_filters_low_scores():
    res = rank_matches(Q, CANDS, VECS, building="BH1", threshold=0.85, scope=SCOPE_ANY)
    assert {m.candidate.public_id for m in res} == {"CF-1", "CF-3"}


def test_same_building_scope_drops_other_buildings():
    res = rank_matches(Q, CANDS, VECS, building="BH1", threshold=0.5, scope=SCOPE_SAME_BUILDING)
    assert "CF-3" not in {m.candidate.public_id for m in res}


def test_location_does_not_change_score():
    any_scope = {m.candidate.public_id: m.score for m in rank_matches(Q, CANDS, VECS, building="BH1", threshold=0, scope=SCOPE_ANY)}
    same = {m.candidate.public_id: m.score for m in rank_matches(Q, CANDS, VECS, building="BH1", threshold=0)}
    for pid, s in same.items():
        assert any_scope[pid] == pytest.approx(s)


def test_never_matches_itself():
    res = rank_matches(Q, CANDS, VECS, building="BH1", threshold=0.5, exclude_ids=["CF-1"])
    assert "CF-1" not in {m.candidate.public_id for m in res}


def test_top_k_limits_results():
    res = rank_matches(Q, CANDS, VECS, building="BH1", threshold=-1, top_k=2, scope=SCOPE_ANY)
    assert len(res) == 2


def test_empty_candidates_returns_empty():
    assert rank_matches(Q, [], np.zeros((0, 3)), building="BH1") == []


def test_no_match_above_threshold_returns_empty():
    assert rank_matches(np.array([0, 0, 1.0]), CANDS, VECS, building="BH1", threshold=0.5, scope=SCOPE_ANY) == []


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        rank_matches(Q, CANDS, VECS[:2], building="BH1")


def test_location_levels():
    c = cand("X", building="BH1", floor="2", room="204")
    assert location_level("BH1", "2", "204", c) == "same_room"
    assert location_level("bh1 ", "2", "205", c) == "same_floor"
    assert location_level("BH1", "3", "", c) == "same_building"
    assert location_level("Library", "2", "204", c) == "different_building"


def test_duplicate_pairs_skip_diagonal_other_buildings_and_decided():
    pairs = find_duplicate_pairs(CANDS, VECS, threshold=0.7)
    ids = {(p.a.public_id, p.b.public_id) for p in pairs}
    assert ("CF-1", "CF-2") in ids
    assert all(p.a.public_id != p.b.public_id for p in pairs)
    assert not any("CF-3" in pair for pair in ids)  # other building
    pairs2 = find_duplicate_pairs(CANDS, VECS, threshold=0.7, skip_pairs=[("CF-2", "CF-1")])
    assert ("CF-1", "CF-2") not in {(p.a.public_id, p.b.public_id) for p in pairs2}


def test_grouping_is_transitive():
    cands = [cand(f"CF-{i}") for i in range(5)]
    vecs = np.array([[1, 0], [0.95, 0.31], [0.8, 0.6], [0, 1], [0, -1.0]])
    groups = group_pairs(find_duplicate_pairs(cands, vecs, threshold=0.9))
    assert len(groups) == 1
    assert [c.public_id for c in groups[0].members] == ["CF-0", "CF-1", "CF-2"]
