import io

import pandas as pd
import pytest

from campusfix.seed import seed_demo_data
from campusfix.services.analytics import (
    compute_kpis,
    counts_by,
    daily_trend,
    filter_complaints,
    to_csv_bytes,
)
from campusfix.services.evaluation import best_threshold, compute_metrics, errors, load_pairs, threshold_sweep
from campusfix.config import DATA_DIR
from tests.conftest import FakeEncoder, make_input


# ----------------------------------------------------------------- metrics
def test_precision_recall_f1_hand_computed():
    labels = [1, 1, 1, 0, 0, 0]
    scores = [0.9, 0.7, 0.3, 0.8, 0.2, 0.1]
    m = compute_metrics(labels, scores, 0.5)
    assert (m.tp, m.fp, m.tn, m.fn) == (2, 1, 2, 1)
    assert m.precision == pytest.approx(2 / 3)
    assert m.recall == pytest.approx(2 / 3)
    assert m.f1 == pytest.approx(2 / 3)


def test_metrics_with_no_positives_predicted():
    m = compute_metrics([1, 0], [0.1, 0.2], 0.9)
    assert m.precision == 0.0 and m.recall == 0.0 and m.f1 == 0.0


def test_best_threshold_and_sweep():
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.8, 0.4, 0.3]
    assert 0.4 < best_threshold(labels, scores) <= 0.8
    sweep = threshold_sweep(labels, scores, [0.5, 0.85])
    assert list(sweep["recall"]) == [1.0, 0.5]


def test_error_split():
    df = pd.DataFrame({"label": [1, 0, 1, 0], "score": [0.9, 0.7, 0.2, 0.1]})
    fp, fn = errors(df, 0.5)
    assert list(fp["score"]) == [0.7] and list(fn["score"]) == [0.2]


def test_labeled_pairs_file_is_valid_and_has_both_splits():
    df = load_pairs(DATA_DIR / "labeled_pairs.csv")
    assert set(df["split"]) == {"dev", "test"}
    for split in ("dev", "test"):
        part = df[df["split"] == split]
        assert part["label"].sum() > 5 and (1 - part["label"]).sum() > 5


def test_load_pairs_rejects_bad_columns(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_pairs(p)


# --------------------------------------------------------------- analytics
def test_kpis_on_empty_database(storage):
    k = compute_kpis(storage.complaints_df(), storage.relationships_df())
    assert k.total == 0 and k.avg_resolution_hours is None
    assert daily_trend(storage.complaints_df()).empty
    assert counts_by(storage.complaints_df(), "status").empty


def test_kpis_reflect_admin_edits(storage):
    a = storage.create_complaint(make_input()).public_id
    b = storage.create_complaint(make_input(title="Fan dead again")).public_id
    k1 = compute_kpis(storage.complaints_df(), storage.relationships_df())
    assert (k1.total, k1.open, k1.resolved, k1.duplicate_groups) == (2, 2, 0, 0)

    storage.decide_review(b, a, approve=True, score=0.8, reviewer="admin")
    storage.assign_staff(a, 1, actor="admin")
    storage.change_status(a, "In Progress", actor="admin")
    storage.change_status(a, "Resolved", actor="admin", resolution_note="fixed")
    k2 = compute_kpis(storage.complaints_df(), storage.relationships_df())
    assert (k2.open, k2.resolved, k2.duplicate_groups) == (1, 1, 1)
    assert k2.people_affected == 2
    assert k2.avg_resolution_hours is not None and k2.resolved_with_time == 1


def test_counts_and_filters(storage):
    storage.create_complaint(make_input())
    storage.create_complaint(make_input(category="Plumbing", building="Central Library", title="Tap leaking in library"))
    df = storage.complaints_df()
    assert counts_by(df, "category").set_index("category")["count"].to_dict() == {"Electrical": 1, "Plumbing": 1}
    assert len(filter_complaints(df, buildings=["Central Library"])) == 1
    assert len(filter_complaints(df, search="tap leaking")) == 1
    assert len(filter_complaints(df, search="CF-1001")) == 1


# --------------------------------------------------------------------- CSV
def test_csv_export_roundtrip(storage):
    storage.create_complaint(make_input(description='Text with "quotes", commas,\nand a newline here ok'))
    data = to_csv_bytes(storage.complaints_df())
    back = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    assert len(back) == 1
    assert back.loc[0, "public_id"] == "CF-1001"
    assert "commas" in back.loc[0, "description"]
    assert "access_code_hash" not in back.columns


# -------------------------------------------------------------------- seed
def test_seed_is_idempotent_and_loads_demo_data(storage):
    r1 = seed_demo_data(storage, encoder=FakeEncoder())
    assert 60 <= r1.inserted <= 100
    assert r1.duplicates_confirmed > 0
    r2 = seed_demo_data(storage, encoder=FakeEncoder())
    assert r2.inserted == 0 and r2.skipped == r1.inserted
    df = storage.complaints_df()
    assert len(df) == r1.inserted
    assert df["is_demo"].eq(1).all()
    assert set(df["status"]) >= {"Submitted", "Assigned", "Resolved", "Closed"}


def test_seed_without_model_skips_duplicate_scores(storage):
    r = seed_demo_data(storage, encoder=None)
    assert r.duplicates_confirmed == 0 and "Model unavailable" in r.note
