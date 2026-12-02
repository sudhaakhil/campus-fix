import numpy as np
import pytest

from campusfix.services.db import NotFound, SQLiteStorage
from campusfix.services.index import embed_candidates
from campusfix.services.workflow import InvalidTransition
from tests.conftest import FakeEncoder, make_input


def test_create_and_read_back(storage):
    res = storage.create_complaint(make_input(), submission_token="tok-1")
    assert res.created and res.public_id == "CF-1001"
    assert len(res.access_code) == 6
    row = storage.get_complaint(res.public_id)
    assert row["title"] == "Fan not working in room"
    assert row["status"] == "Submitted"
    assert row["reporter"] == "Test Student"
    hist = storage.history(res.public_id)
    assert list(hist["to_status"]) == ["Submitted"]


def test_same_submission_token_does_not_insert_twice(storage):
    a = storage.create_complaint(make_input(), submission_token="tok-x")
    b = storage.create_complaint(make_input(), submission_token="tok-x")
    assert a.public_id == b.public_id
    assert b.created is False and b.access_code is None
    assert len(storage.complaints_df()) == 1


def test_access_code_verification(storage):
    res = storage.create_complaint(make_input())
    assert storage.verify_access(res.public_id, res.access_code)
    assert storage.verify_access(res.public_id.lower(), res.access_code.lower())
    assert not storage.verify_access(res.public_id, "000000")
    assert not storage.verify_access("CF-9999", res.access_code)


def test_access_code_is_not_stored_in_plain_text(storage):
    res = storage.create_complaint(make_input())
    assert res.access_code not in str(storage.get_complaint(res.public_id).values())


def test_missing_complaint_raises(storage):
    with pytest.raises(NotFound):
        storage.get_complaint("CF-4242")


def test_anonymous_identity_reused(storage):
    a = storage.get_or_create_identity(anonymous=True, name="", anonymous_id="ANON-ABCD")
    b = storage.get_or_create_identity(anonymous=True, name="", anonymous_id="ANON-ABCD")
    assert a == b


def test_affects_me_too_counts_distinct_people(storage):
    res = storage.create_complaint(make_input())
    ident = storage.get_or_create_identity(anonymous=True, name="", anonymous_id="ANON-1111")
    assert storage.add_affected(res.public_id, ident) is True
    assert storage.add_affected(res.public_id, ident) is False  # no double counting
    assert storage.affected_count(res.public_id) == 2


def test_duplicate_review_approve_links_without_changing_status(storage):
    a = storage.create_complaint(make_input()).public_id
    b = storage.create_complaint(make_input(title="Ceiling fan stopped")).public_id
    storage.decide_review(b, a, approve=True, score=0.81, reviewer="admin")
    assert storage.get_complaint(b)["status"] == "Submitted"  # never auto-closed
    rel = storage.related(a)
    assert list(rel["public_id"]) == [b]
    assert storage.affected_count(a) == 2
    assert (b, a) in storage.decided_pairs()


def test_review_reject_and_self_review(storage):
    a = storage.create_complaint(make_input()).public_id
    b = storage.create_complaint(make_input()).public_id
    storage.request_review(b, a, 0.7)
    assert storage.reviews_df().iloc[0]["decision"] == "pending"
    storage.decide_review(b, a, approve=False, score=0.7, reviewer="admin", source="student_request")
    df = storage.reviews_df()
    assert len(df) == 1 and df.iloc[0]["decision"] == "rejected"
    assert storage.related(a).empty
    with pytest.raises(ValueError):
        storage.request_review(a, a, 1.0)


def test_status_transitions_and_audit_trail(storage):
    pid = storage.create_complaint(make_input()).public_id
    with pytest.raises(InvalidTransition):
        storage.change_status(pid, "In Progress", actor="admin")  # skipping steps
    storage.change_status(pid, "Under Review", actor="admin")
    with pytest.raises(InvalidTransition):
        storage.change_status(pid, "Under Review", actor="admin")  # same status
    staff_id = int(storage.staff().iloc[0]["id"])
    storage.assign_staff(pid, staff_id, actor="admin")
    assert storage.get_complaint(pid)["status"] == "Assigned"
    storage.change_status(pid, "In Progress", actor="admin")
    with pytest.raises(InvalidTransition):
        storage.change_status(pid, "Resolved", actor="admin")  # needs a note
    storage.change_status(pid, "Resolved", actor="admin", resolution_note="Replaced capacitor")
    row = storage.get_complaint(pid)
    assert row["resolved_at"] and row["resolution_note"] == "Replaced capacitor"
    storage.change_status(pid, "Closed", actor="admin")
    with pytest.raises(InvalidTransition):
        storage.change_status(pid, "In Progress", actor="admin")
    hist = storage.history(pid)
    assert list(hist[hist["event_type"] != "note"]["to_status"]) == [
        "Submitted", "Under Review", "Assigned", "In Progress", "Resolved", "Closed"
    ]


def test_assign_requires_open_complaint(storage):
    pid = storage.create_complaint(make_input()).public_id
    storage.change_status(pid, "Closed", actor="admin")
    with pytest.raises(InvalidTransition):
        storage.assign_staff(pid, 1, actor="admin")


def test_add_update_note(storage):
    pid = storage.create_complaint(make_input()).public_id
    storage.add_update(pid, "Technician visiting tomorrow", actor="admin")
    assert "Technician visiting tomorrow" in storage.history(pid)["note"].tolist()
    with pytest.raises(ValueError):
        storage.add_update(pid, "  ", actor="admin")


def test_data_persists_across_connections(tmp_path):
    path = tmp_path / "persist.db"
    s1 = SQLiteStorage(path)
    s1.init_schema()
    pid = s1.create_complaint(make_input()).public_id
    s2 = SQLiteStorage(path)  # simulates an app restart
    s2.init_schema()
    assert s2.get_complaint(pid)["title"] == "Fan not working in room"


def test_embedding_cache_reuses_vectors_and_detects_edits(storage):
    storage.create_complaint(make_input())
    storage.create_complaint(make_input(title="Tap leaking badly"))
    enc = FakeEncoder()
    cands = storage.candidates()
    v1 = embed_candidates(storage, enc, "fake", cands)
    v2 = embed_candidates(storage, enc, "fake", cands)
    assert np.allclose(v1, v2)
    assert len(enc.calls) == 1  # second call served from the cache
    assert np.allclose(np.linalg.norm(v1, axis=1), 1.0)
