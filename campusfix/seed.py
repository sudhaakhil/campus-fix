"""Loads the DEMO DATA in data/demo_complaints.csv into storage.

Safe to run repeatedly: every demo row has a unique `seed_key`, so a rerun
inserts nothing new. Run from the command line with:

    python -m scripts.seed
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from campusfix.config import DATA_DIR
from campusfix.services.db import Storage, demo_access_code
from campusfix.services.ml import Encoder, complaint_text, cosine_similarity
from campusfix.services.validation import ComplaintInput

DEMO_CSV = DATA_DIR / "demo_complaints.csv"
SEED_ACTOR = "demo-seed"

# Pairs (duplicate, primary) that a human reviewer confirmed in the demo story.
DEMO_CONFIRMED_DUPLICATES = [
    ("D002", "D001"), ("D003", "D001"), ("D012", "D011"), ("D014", "D013"),
    ("D031", "D030"), ("D051", "D050"), ("D074", "D039"),
]
# Extra students who pressed "this affects me too" on a demo complaint.
DEMO_AFFECTED = {"D006": 2, "D015": 3, "D009": 1, "D046": 2, "D034": 1}

PATH = ["Submitted", "Under Review", "Assigned", "In Progress", "Resolved", "Closed"]


@dataclass
class SeedReport:
    inserted: int
    skipped: int
    duplicates_confirmed: int
    note: str = ""


def _row_to_input(row: pd.Series, incident: datetime) -> ComplaintInput:
    reporter = str(row["reporter"])
    anonymous = reporter.startswith("ANON-")
    return ComplaintInput(
        reporter_name="" if anonymous else reporter,
        anonymous=anonymous,
        anonymous_id=reporter if anonymous else "",
        title=row["title"],
        description=row["description"],
        category=row["category"],
        building=row["building"],
        floor=str(row["floor"]),
        room="" if pd.isna(row["room"]) else str(row["room"]),
        incident_at=incident,
    )


def _iso(ts: datetime) -> str:
    return ts.isoformat(timespec="seconds")


def seed_demo_data(
    storage: Storage,
    *,
    encoder: Encoder | None = None,
    csv_path: Path = DEMO_CSV,
    now: datetime | None = None,
) -> SeedReport:
    now = (now or datetime.now()).replace(microsecond=0)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    inserted = skipped = 0
    public_ids: dict[str, str] = {}

    for _, row in df.iterrows():
        created = (now - timedelta(days=int(row["days_ago"]))).replace(
            hour=int(row["hour"]), minute=0, second=0
        )
        created = min(created, now - timedelta(minutes=5))
        incident = created - timedelta(hours=2)
        result = storage.create_complaint(
            _row_to_input(row, incident),
            seed_key=row["seed_key"],
            created_at=_iso(created),
            is_demo=True,
            access_code=demo_access_code(row["seed_key"]),
        )
        public_ids[row["seed_key"]] = result.public_id
        if not result.created:
            skipped += 1
            continue
        inserted += 1
        _replay_workflow(storage, result.public_id, row, created, now)

    confirmed = 0
    note = ""
    if inserted:
        _seed_affected(storage, public_ids)
        if encoder is not None:
            confirmed = _seed_duplicates(storage, encoder, df, public_ids, now)
        else:
            note = "Model unavailable: demo duplicate confirmations were skipped (scores must be real)."
    return SeedReport(inserted=inserted, skipped=skipped, duplicates_confirmed=confirmed, note=note)


def _replay_workflow(storage: Storage, public_id: str, row: pd.Series, created: datetime, now: datetime) -> None:
    """Walk the complaint through the real workflow so history and timestamps are consistent."""
    target = row["status"]
    steps = PATH[1 : PATH.index(target) + 1]
    resolve_hours = float(row["resolve_hours"]) if row["resolve_hours"] else None
    resolved_at = created + timedelta(hours=resolve_hours) if resolve_hours else None
    # Spread earlier steps between creation and resolution (or now).
    end = resolved_at or now
    span = max((end - created).total_seconds(), 600)
    offsets = {"Under Review": 0.1, "Assigned": 0.25, "In Progress": 0.5}

    def at(step: str) -> str:
        if step == "Resolved" and resolved_at:
            return _iso(min(resolved_at, now))
        if step == "Closed" and resolved_at:
            return _iso(min(resolved_at + timedelta(hours=12), now))
        return _iso(min(created + timedelta(seconds=span * offsets.get(step, 0.6)), now))

    staff_id = None
    if row["staff"]:
        staff = storage.staff()
        match = staff[staff["name"] == row["staff"]]
        staff_id = int(match["id"].iloc[0]) if not match.empty else None

    for step in steps:
        if step == "Assigned":
            if staff_id is None:
                raise ValueError(f"{row['seed_key']}: status {target} needs a staff member")
            storage.assign_staff(public_id, staff_id, actor=SEED_ACTOR, at=at(step))
        elif step == "Resolved":
            storage.change_status(
                public_id, "Resolved", actor=SEED_ACTOR, resolution_note=row["resolution_note"], at=at(step)
            )
        else:
            storage.change_status(public_id, step, actor=SEED_ACTOR, at=at(step))


def _seed_affected(storage: Storage, public_ids: dict[str, str]) -> None:
    for key, n in DEMO_AFFECTED.items():
        for i in range(n):
            ident = storage.get_or_create_identity(anonymous=True, name="", anonymous_id=f"DEMO-{key}-{i + 1}")
            storage.add_affected(public_ids[key], ident)


def _seed_duplicates(
    storage: Storage, encoder: Encoder, df: pd.DataFrame, public_ids: dict[str, str], now: datetime
) -> int:
    by_key = df.set_index("seed_key")
    count = 0
    for dup, primary in DEMO_CONFIRMED_DUPLICATES:
        a, b = by_key.loc[dup], by_key.loc[primary]
        vecs = encoder.encode([complaint_text(a["title"], a["description"]), complaint_text(b["title"], b["description"])])
        score = cosine_similarity(vecs[0], vecs[1])  # real score, recorded for the audit trail
        storage.decide_review(
            public_ids[dup], public_ids[primary], approve=True, score=score,
            reviewer=SEED_ACTOR, note="Confirmed in demo data", source="system_suggestion",
        )
        count += 1
    return count
