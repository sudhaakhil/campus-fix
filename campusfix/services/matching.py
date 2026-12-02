"""Ranking of similar complaints and potential-duplicate grouping.

Design rules (also explained in the README):
* The similarity score is the raw cosine similarity of the two embeddings.
  Location never changes the score; it is applied as a separate filter/label.
* A complaint is never compared with itself.
* Nothing is merged automatically. This module only *suggests*; an admin
  approves or rejects each suggestion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from campusfix.services.ml import cosine_similarity_matrix

SCOPE_SAME_BUILDING = "same_building"
SCOPE_ANY = "any"


@dataclass(frozen=True)
class Candidate:
    """Minimal view of a stored complaint needed for matching."""

    public_id: str
    title: str
    description: str
    building: str
    floor: str = ""
    room: str = ""
    status: str = "Submitted"
    category: str = ""


@dataclass(frozen=True)
class Match:
    candidate: Candidate
    score: float
    location_level: str  # "same_room" | "same_floor" | "same_building" | "different_building"
    rank: int


def _norm(value: str | None) -> str:
    return (value or "").strip().lower()


def location_level(a_building: str, a_floor: str, a_room: str, b: Candidate) -> str:
    """Describe how close two locations are. Purely rule-based, no ML."""
    if _norm(a_building) != _norm(b.building):
        return "different_building"
    if _norm(a_room) and _norm(a_room) == _norm(b.room) and _norm(a_floor) == _norm(b.floor):
        return "same_room"
    if _norm(a_floor) and _norm(a_floor) == _norm(b.floor):
        return "same_floor"
    return "same_building"


LOCATION_LABELS = {
    "same_room": "Same room",
    "same_floor": "Same floor",
    "same_building": "Same building",
    "different_building": "Different building",
}


def rank_matches(
    query_vector: np.ndarray,
    candidates: Sequence[Candidate],
    candidate_vectors: np.ndarray,
    *,
    building: str,
    floor: str = "",
    room: str = "",
    threshold: float = 0.39,
    top_k: int = 5,
    scope: str = SCOPE_SAME_BUILDING,
    exclude_ids: Iterable[str] = (),
) -> list[Match]:
    """Return the top-k candidates whose cosine similarity is >= threshold.

    `exclude_ids` lets the caller drop the query complaint itself (and anything
    else) so a complaint can never be matched with itself.
    """
    if len(candidates) == 0:
        return []
    if len(candidates) != len(candidate_vectors):
        raise ValueError("candidates and candidate_vectors must have the same length")
    if not 0 < top_k:
        raise ValueError("top_k must be positive")

    excluded = set(exclude_ids)
    scores = cosine_similarity_matrix(np.atleast_2d(query_vector), candidate_vectors)[0]

    results: list[tuple[float, Candidate, str]] = []
    for cand, score in zip(candidates, scores):
        if cand.public_id in excluded:
            continue
        level = location_level(building, floor, room, cand)
        if scope == SCOPE_SAME_BUILDING and level == "different_building":
            continue
        if score < threshold:
            continue
        results.append((float(score), cand, level))

    # Highest score first; ties broken by id so the order is deterministic.
    results.sort(key=lambda r: (-r[0], r[1].public_id))
    return [
        Match(candidate=c, score=s, location_level=lvl, rank=i + 1)
        for i, (s, c, lvl) in enumerate(results[:top_k])
    ]


@dataclass
class DuplicatePair:
    a: Candidate
    b: Candidate
    score: float


@dataclass
class DuplicateGroup:
    members: list[Candidate]
    pairs: list[DuplicatePair] = field(default_factory=list)

    @property
    def max_score(self) -> float:
        return max((p.score for p in self.pairs), default=0.0)


def find_duplicate_pairs(
    candidates: Sequence[Candidate],
    vectors: np.ndarray,
    *,
    threshold: float,
    require_same_building: bool = True,
    skip_pairs: Iterable[tuple[str, str]] = (),
) -> list[DuplicatePair]:
    """All unordered pairs (i < j) above the threshold. The diagonal is skipped."""
    n = len(candidates)
    if n < 2:
        return []
    skip = {tuple(sorted(p)) for p in skip_pairs}
    sims = cosine_similarity_matrix(vectors, vectors)
    pairs: list[DuplicatePair] = []
    rows, cols = np.triu_indices(n, k=1)  # k=1 excludes self-comparisons
    for i, j in zip(rows, cols):
        score = float(sims[i, j])
        if score < threshold:
            continue
        a, b = candidates[i], candidates[j]
        if require_same_building and _norm(a.building) != _norm(b.building):
            continue
        if tuple(sorted((a.public_id, b.public_id))) in skip:
            continue
        pairs.append(DuplicatePair(a=a, b=b, score=score))
    pairs.sort(key=lambda p: (-p.score, p.a.public_id, p.b.public_id))
    return pairs


def group_pairs(pairs: Sequence[DuplicatePair]) -> list[DuplicateGroup]:
    """Connected components over the suggested pairs (union-find)."""
    parent: dict[str, str] = {}
    by_id: dict[str, Candidate] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        for c in (p.a, p.b):
            by_id[c.public_id] = c
            parent.setdefault(c.public_id, c.public_id)
        ra, rb = find(p.a.public_id), find(p.b.public_id)
        if ra != rb:
            parent[rb] = ra

    groups: dict[str, DuplicateGroup] = {}
    for cid in by_id:
        root = find(cid)
        groups.setdefault(root, DuplicateGroup(members=[]))
        groups[root].members.append(by_id[cid])
    for p in pairs:
        groups[find(p.a.public_id)].pairs.append(p)
    result = list(groups.values())
    for g in result:
        g.members.sort(key=lambda c: c.public_id)
    result.sort(key=lambda g: (-g.max_score, g.members[0].public_id))
    return result
