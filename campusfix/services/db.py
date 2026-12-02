"""Storage layer.

`Storage` is the abstract interface the app talks to. `SQLiteStorage` is the
only implementation shipped. A Postgres/Supabase implementation can be added
by subclassing `Storage` and selecting it in `get_storage()`; the SQL below
sticks to features both databases support (no SQLite-only functions in
queries except `INSERT OR IGNORE`, which maps to `ON CONFLICT DO NOTHING`).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from campusfix.config import Settings
from campusfix.services.matching import Candidate
from campusfix.services.validation import ComplaintInput
from campusfix.services.workflow import InvalidTransition, check_transition

SCHEMA = """
CREATE TABLE IF NOT EXISTS identities (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL CHECK (kind IN ('named', 'anonymous')),
    display_name  TEXT NOT NULL,
    anonymous_id  TEXT UNIQUE,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS staff (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE,
    team       TEXT NOT NULL,
    active     INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS complaints (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    public_id          TEXT UNIQUE,
    title              TEXT NOT NULL,
    description        TEXT NOT NULL,
    category           TEXT NOT NULL,
    building           TEXT NOT NULL,
    floor              TEXT NOT NULL,
    room               TEXT NOT NULL DEFAULT '',
    incident_at        TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    status             TEXT NOT NULL DEFAULT 'Submitted',
    identity_id        INTEGER NOT NULL REFERENCES identities(id),
    assigned_staff_id  INTEGER REFERENCES staff(id),
    resolution_note    TEXT,
    resolved_at        TEXT,
    access_code_hash   TEXT NOT NULL,
    submission_token   TEXT UNIQUE,
    seed_key           TEXT UNIQUE,
    is_demo            INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS relationships (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id          INTEGER NOT NULL REFERENCES complaints(id),
    related_complaint_id  INTEGER REFERENCES complaints(id),
    identity_id           INTEGER REFERENCES identities(id),
    relation_type         TEXT NOT NULL CHECK (relation_type IN ('affects_me_too', 'duplicate_of')),
    score                 REAL,
    created_at            TEXT NOT NULL
);
-- NULLs are distinct inside a plain UNIQUE constraint, so use partial unique indexes instead.
CREATE UNIQUE INDEX IF NOT EXISTS uq_rel_affected ON relationships(complaint_id, identity_id)
    WHERE relation_type = 'affects_me_too';
CREATE UNIQUE INDEX IF NOT EXISTS uq_rel_duplicate ON relationships(complaint_id, related_complaint_id)
    WHERE relation_type = 'duplicate_of';

CREATE TABLE IF NOT EXISTS status_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id  INTEGER NOT NULL REFERENCES complaints(id),
    from_status   TEXT,
    to_status     TEXT NOT NULL,
    note          TEXT,
    actor         TEXT NOT NULL,
    event_type    TEXT NOT NULL DEFAULT 'status',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS duplicate_reviews (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id  INTEGER NOT NULL REFERENCES complaints(id),
    candidate_id  INTEGER NOT NULL REFERENCES complaints(id),
    score         REAL NOT NULL,
    source        TEXT NOT NULL CHECK (source IN ('student_request', 'system_suggestion')),
    decision      TEXT NOT NULL DEFAULT 'pending' CHECK (decision IN ('pending', 'approved', 'rejected')),
    reviewer      TEXT,
    note          TEXT,
    created_at    TEXT NOT NULL,
    decided_at    TEXT,
    UNIQUE (complaint_id, candidate_id),
    CHECK (complaint_id <> candidate_id)
);

-- Cache of embeddings so the model does not re-encode stored complaints on every rerun.
CREATE TABLE IF NOT EXISTS complaint_embeddings (
    complaint_id  INTEGER NOT NULL REFERENCES complaints(id),
    model_name    TEXT NOT NULL,
    text_hash     TEXT NOT NULL,
    dim           INTEGER NOT NULL,
    vector        BLOB NOT NULL,
    PRIMARY KEY (complaint_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status);
CREATE INDEX IF NOT EXISTS idx_complaints_building ON complaints(building);
CREATE INDEX IF NOT EXISTS idx_history_complaint ON status_history(complaint_id);
CREATE INDEX IF NOT EXISTS idx_rel_complaint ON relationships(complaint_id);
"""

DEFAULT_STAFF = [
    ("R. Iyer", "Electrical"),
    ("S. Khan", "Plumbing"),
    ("M. Das", "Carpentry"),
    ("P. Nair", "Housekeeping"),
    ("A. Mehta", "Network / IT"),
    ("K. Rao", "HVAC"),
    ("J. Thomas", "Civil Works"),
    ("L. Singh", "Security"),
]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def hash_access_code(public_id: str, code: str) -> str:
    return hashlib.sha256(f"{public_id.upper()}:{code.upper()}".encode()).hexdigest()


def new_access_code() -> str:
    return secrets.token_hex(3).upper()  # 6 hex characters, e.g. "9F3A1C"


def demo_access_code(seed_key: str) -> str:
    """Deterministic access code for DEMO DATA only, so the demo can be tracked."""
    return hashlib.sha256(f"campusfix-demo:{seed_key}".encode()).hexdigest()[:6].upper()


@dataclass
class CreateResult:
    public_id: str
    access_code: str | None  # None when the row already existed (idempotent re-run)
    created: bool


class NotFound(LookupError):
    pass


class Storage(ABC):
    """Interface the UI and services depend on."""

    @abstractmethod
    def init_schema(self) -> None: ...

    @abstractmethod
    def get_or_create_identity(self, *, anonymous: bool, name: str, anonymous_id: str) -> int: ...

    @abstractmethod
    def create_complaint(
        self,
        data: ComplaintInput,
        *,
        submission_token: str | None = None,
        seed_key: str | None = None,
        created_at: str | None = None,
        is_demo: bool = False,
        access_code: str | None = None,
    ) -> CreateResult: ...

    @abstractmethod
    def get_complaint(self, public_id: str) -> dict: ...

    @abstractmethod
    def verify_access(self, public_id: str, access_code: str) -> bool: ...

    @abstractmethod
    def complaints_df(self) -> pd.DataFrame: ...

    @abstractmethod
    def candidates(self, statuses: Sequence[str] | None = None) -> list[Candidate]: ...

    @abstractmethod
    def change_status(
        self, public_id: str, new_status: str, *, actor: str, note: str = "",
        resolution_note: str | None = None, at: str | None = None,
    ) -> None: ...

    @abstractmethod
    def assign_staff(self, public_id: str, staff_id: int, *, actor: str, at: str | None = None) -> None: ...

    @abstractmethod
    def add_update(self, public_id: str, note: str, *, actor: str) -> None: ...

    @abstractmethod
    def add_affected(self, public_id: str, identity_id: int, score: float | None = None) -> bool: ...

    @abstractmethod
    def history(self, public_id: str) -> pd.DataFrame: ...

    @abstractmethod
    def related(self, public_id: str) -> pd.DataFrame: ...

    @abstractmethod
    def affected_count(self, public_id: str) -> int: ...

    @abstractmethod
    def staff(self) -> pd.DataFrame: ...

    @abstractmethod
    def request_review(self, public_id: str, candidate_public_id: str, score: float) -> None: ...

    @abstractmethod
    def decide_review(
        self, public_id: str, candidate_public_id: str, *, approve: bool, score: float,
        reviewer: str, note: str = "", source: str = "system_suggestion",
    ) -> None: ...

    @abstractmethod
    def reviews_df(self) -> pd.DataFrame: ...

    @abstractmethod
    def decided_pairs(self) -> list[tuple[str, str]]: ...

    @abstractmethod
    def history_df(self) -> pd.DataFrame: ...

    @abstractmethod
    def relationships_df(self) -> pd.DataFrame: ...

    @abstractmethod
    def public_id_for_seed(self, seed_key: str) -> str | None: ...

    @abstractmethod
    def load_embeddings(self, public_ids: Sequence[str], model_name: str) -> dict[str, tuple[str, np.ndarray]]: ...

    @abstractmethod
    def save_embeddings(self, rows: Sequence[tuple[str, str, np.ndarray]], model_name: str) -> None: ...


class SQLiteStorage(Storage):
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = None
        if self.path == ":memory:":
            # A single shared connection keeps in-memory data alive (used by tests).
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
            self._memory_conn.execute("PRAGMA foreign_keys = ON")

    # ------------------------------------------------------------------ helpers
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            conn = self._memory_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _df(self, sql: str, params: Sequence = ()) -> pd.DataFrame:
        with self._conn() as conn:
            cur = conn.execute(sql, params)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return pd.DataFrame([tuple(r) for r in rows], columns=cols)

    @staticmethod
    def _internal_id(conn: sqlite3.Connection, public_id: str) -> int:
        row = conn.execute("SELECT id FROM complaints WHERE public_id = ?", (public_id.upper(),)).fetchone()
        if row is None:
            raise NotFound(f"No complaint with ID {public_id}")
        return int(row["id"])

    # ------------------------------------------------------------------- schema
    def init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            conn.executemany("INSERT OR IGNORE INTO staff (name, team) VALUES (?, ?)", DEFAULT_STAFF)

    # --------------------------------------------------------------- identities
    def get_or_create_identity(self, *, anonymous: bool, name: str, anonymous_id: str) -> int:
        with self._conn() as conn:
            return self._identity(conn, anonymous=anonymous, name=name, anonymous_id=anonymous_id)

    @staticmethod
    def _identity(conn: sqlite3.Connection, *, anonymous: bool, name: str, anonymous_id: str) -> int:
        if anonymous:
            anon = anonymous_id or f"ANON-{secrets.token_hex(3).upper()}"
            row = conn.execute("SELECT id FROM identities WHERE anonymous_id = ?", (anon,)).fetchone()
            if row:
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO identities (kind, display_name, anonymous_id, created_at) VALUES ('anonymous', ?, ?, ?)",
                (anon, anon, now_iso()),
            )
            return int(cur.lastrowid)
        cur = conn.execute(
            "INSERT INTO identities (kind, display_name, anonymous_id, created_at) VALUES ('named', ?, NULL, ?)",
            (name, now_iso()),
        )
        return int(cur.lastrowid)

    # --------------------------------------------------------------- complaints
    def create_complaint(
        self,
        data: ComplaintInput,
        *,
        submission_token: str | None = None,
        seed_key: str | None = None,
        created_at: str | None = None,
        is_demo: bool = False,
        access_code: str | None = None,
    ) -> CreateResult:
        with self._conn() as conn:
            # Idempotency: a rerun with the same token / seed key returns the existing row.
            for col, val in (("submission_token", submission_token), ("seed_key", seed_key)):
                if val:
                    row = conn.execute(f"SELECT public_id FROM complaints WHERE {col} = ?", (val,)).fetchone()
                    if row:
                        return CreateResult(public_id=row["public_id"], access_code=None, created=False)

            identity_id = self._identity(
                conn, anonymous=data.anonymous, name=data.reporter_name, anonymous_id=data.anonymous_id
            )
            ts = created_at or now_iso()
            cur = conn.execute(
                """INSERT INTO complaints (title, description, category, building, floor, room,
                       incident_at, created_at, updated_at, status, identity_id, access_code_hash,
                       submission_token, seed_key, is_demo)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Submitted', ?, 'pending', ?, ?, ?)""",
                (
                    data.title, data.description, data.category, data.building, data.floor, data.room,
                    data.incident_at.isoformat(timespec="minutes"), ts, ts, identity_id,
                    submission_token, seed_key, int(is_demo),
                ),
            )
            internal_id = int(cur.lastrowid)
            public_id = f"CF-{1000 + internal_id}"
            code = (access_code or new_access_code()).upper()
            conn.execute(
                "UPDATE complaints SET public_id = ?, access_code_hash = ? WHERE id = ?",
                (public_id, hash_access_code(public_id, code), internal_id),
            )
            conn.execute(
                "INSERT INTO status_history (complaint_id, from_status, to_status, note, actor, event_type, created_at)"
                " VALUES (?, NULL, 'Submitted', 'Complaint submitted', ?, 'status', ?)",
                (internal_id, "student", ts),
            )
        return CreateResult(public_id=public_id, access_code=code, created=True)

    def get_complaint(self, public_id: str) -> dict:
        with self._conn() as conn:
            row = conn.execute(
                """SELECT c.*, i.display_name AS reporter, i.kind AS reporter_kind,
                          s.name AS staff_name, s.team AS staff_team
                   FROM complaints c
                   JOIN identities i ON i.id = c.identity_id
                   LEFT JOIN staff s ON s.id = c.assigned_staff_id
                   WHERE c.public_id = ?""",
                (public_id.upper(),),
            ).fetchone()
        if row is None:
            raise NotFound(f"No complaint with ID {public_id}")
        return dict(row)

    def verify_access(self, public_id: str, access_code: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT access_code_hash FROM complaints WHERE public_id = ?", (public_id.strip().upper(),)
            ).fetchone()
        if row is None:
            return False
        return hmac.compare_digest(row["access_code_hash"], hash_access_code(public_id.strip(), access_code.strip()))

    def complaints_df(self) -> pd.DataFrame:
        return self._df(
            """SELECT c.public_id, c.title, c.description, c.category, c.building, c.floor, c.room,
                      c.incident_at, c.created_at, c.updated_at, c.status, c.resolution_note, c.resolved_at,
                      c.is_demo, c.identity_id, i.display_name AS reporter, s.name AS assigned_to, s.team AS staff_team,
                      (SELECT COUNT(*) FROM relationships r
                        WHERE r.complaint_id = c.id AND r.relation_type = 'affects_me_too') AS also_affected,
                      (SELECT p.public_id FROM relationships r JOIN complaints p ON p.id = r.related_complaint_id
                        WHERE r.complaint_id = c.id AND r.relation_type = 'duplicate_of' LIMIT 1) AS duplicate_of
               FROM complaints c
               JOIN identities i ON i.id = c.identity_id
               LEFT JOIN staff s ON s.id = c.assigned_staff_id
               ORDER BY c.id"""
        )

    def candidates(self, statuses: Sequence[str] | None = None) -> list[Candidate]:
        sql = "SELECT public_id, title, description, building, floor, room, status, category FROM complaints"
        params: list = []
        if statuses:
            sql += f" WHERE status IN ({','.join('?' * len(statuses))})"
            params = list(statuses)
        sql += " ORDER BY id"
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Candidate(**dict(r)) for r in rows]

    # ----------------------------------------------------------------- workflow
    def change_status(
        self, public_id: str, new_status: str, *, actor: str, note: str = "",
        resolution_note: str | None = None, at: str | None = None,
    ) -> None:
        ts = at or now_iso()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, status, assigned_staff_id, resolution_note FROM complaints WHERE public_id = ?",
                (public_id.upper(),),
            ).fetchone()
            if row is None:
                raise NotFound(f"No complaint with ID {public_id}")
            res_note = (resolution_note or "").strip() or (row["resolution_note"] or "")
            check_transition(
                row["status"], new_status, has_staff=row["assigned_staff_id"] is not None, resolution_note=res_note
            )
            resolved_at_sql = ""
            params: list = [new_status, ts]
            if new_status == "Resolved":
                resolved_at_sql = ", resolved_at = ?, resolution_note = ?"
                params += [ts, res_note]
            elif new_status == "In Progress" and row["status"] == "Resolved":
                resolved_at_sql = ", resolved_at = NULL"  # reopened
            params.append(row["id"])
            conn.execute(f"UPDATE complaints SET status = ?, updated_at = ?{resolved_at_sql} WHERE id = ?", params)
            history_note = note.strip() or (f"Resolution: {res_note}" if new_status == "Resolved" else "")
            conn.execute(
                "INSERT INTO status_history (complaint_id, from_status, to_status, note, actor, event_type, created_at)"
                " VALUES (?, ?, ?, ?, ?, 'status', ?)",
                (row["id"], row["status"], new_status, history_note, actor, ts),
            )

    def assign_staff(self, public_id: str, staff_id: int, *, actor: str, at: str | None = None) -> None:
        ts = at or now_iso()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, status FROM complaints WHERE public_id = ?", (public_id.upper(),)
            ).fetchone()
            if row is None:
                raise NotFound(f"No complaint with ID {public_id}")
            if row["status"] in ("Resolved", "Closed"):
                raise InvalidTransition("Cannot assign staff to a resolved or closed complaint.")
            staff = conn.execute("SELECT name, team FROM staff WHERE id = ?", (staff_id,)).fetchone()
            if staff is None:
                raise NotFound(f"No staff member with id {staff_id}")
            conn.execute(
                "UPDATE complaints SET assigned_staff_id = ?, updated_at = ? WHERE id = ?", (staff_id, ts, row["id"])
            )
            new_status = row["status"]
            if row["status"] in ("Submitted", "Under Review"):
                new_status = "Assigned"
                conn.execute("UPDATE complaints SET status = 'Assigned' WHERE id = ?", (row["id"],))
            conn.execute(
                "INSERT INTO status_history (complaint_id, from_status, to_status, note, actor, event_type, created_at)"
                " VALUES (?, ?, ?, ?, ?, 'assignment', ?)",
                (row["id"], row["status"], new_status, f"Assigned to {staff['name']} ({staff['team']})", actor, ts),
            )

    def add_update(self, public_id: str, note: str, *, actor: str) -> None:
        note = note.strip()
        if not note:
            raise ValueError("Update note cannot be empty.")
        with self._conn() as conn:
            row = conn.execute("SELECT id, status FROM complaints WHERE public_id = ?", (public_id.upper(),)).fetchone()
            if row is None:
                raise NotFound(f"No complaint with ID {public_id}")
            ts = now_iso()
            conn.execute(
                "INSERT INTO status_history (complaint_id, from_status, to_status, note, actor, event_type, created_at)"
                " VALUES (?, ?, ?, ?, ?, 'note', ?)",
                (row["id"], row["status"], row["status"], note, actor, ts),
            )
            conn.execute("UPDATE complaints SET updated_at = ? WHERE id = ?", (ts, row["id"]))

    def add_affected(self, public_id: str, identity_id: int, score: float | None = None) -> bool:
        """Record 'this affects me too'. Returns False if this identity already did so."""
        with self._conn() as conn:
            cid = self._internal_id(conn, public_id)
            cur = conn.execute(
                "INSERT OR IGNORE INTO relationships (complaint_id, related_complaint_id, identity_id, relation_type,"
                " score, created_at) VALUES (?, NULL, ?, 'affects_me_too', ?, ?)",
                (cid, identity_id, score, now_iso()),
            )
            return cur.rowcount == 1

    def history(self, public_id: str) -> pd.DataFrame:
        return self._df(
            """SELECT h.created_at, h.event_type, h.from_status, h.to_status, h.note, h.actor
               FROM status_history h JOIN complaints c ON c.id = h.complaint_id
               WHERE c.public_id = ? ORDER BY h.created_at, h.id""",
            (public_id.upper(),),
        )

    def related(self, public_id: str) -> pd.DataFrame:
        """Complaints linked to this one by an approved duplicate relationship (either direction)."""
        return self._df(
            """SELECT o.public_id, o.title, o.building, o.status, r.score,
                      CASE WHEN r.complaint_id = c.id THEN 'This report duplicates'
                           ELSE 'Duplicate of this report' END AS link
               FROM relationships r
               JOIN complaints c ON c.public_id = ?
               JOIN complaints o ON o.id = CASE WHEN r.complaint_id = c.id
                                                THEN r.related_complaint_id ELSE r.complaint_id END
               WHERE r.relation_type = 'duplicate_of'
                 AND (r.complaint_id = c.id OR r.related_complaint_id = c.id)
               ORDER BY o.public_id""",
            (public_id.upper(),),
        )

    def affected_count(self, public_id: str) -> int:
        """Reporter + 'affects me too' + reporters of approved duplicates (distinct identities)."""
        with self._conn() as conn:
            cid = self._internal_id(conn, public_id)
            row = conn.execute(
                """SELECT COUNT(DISTINCT ident) AS n FROM (
                       SELECT identity_id AS ident FROM complaints WHERE id = :c
                       UNION SELECT identity_id FROM relationships
                             WHERE complaint_id = :c AND relation_type = 'affects_me_too'
                       UNION SELECT d.identity_id FROM relationships r JOIN complaints d ON d.id = r.complaint_id
                             WHERE r.related_complaint_id = :c AND r.relation_type = 'duplicate_of'
                   )""",
                {"c": cid},
            ).fetchone()
        return int(row["n"])

    def staff(self) -> pd.DataFrame:
        return self._df("SELECT id, name, team FROM staff WHERE active = 1 ORDER BY team, name")

    # ------------------------------------------------------- duplicate reviews
    def request_review(self, public_id: str, candidate_public_id: str, score: float) -> None:
        if public_id.upper() == candidate_public_id.upper():
            raise ValueError("A complaint cannot be reviewed against itself.")
        with self._conn() as conn:
            a = self._internal_id(conn, public_id)
            b = self._internal_id(conn, candidate_public_id)
            conn.execute(
                "INSERT OR IGNORE INTO duplicate_reviews (complaint_id, candidate_id, score, source, created_at)"
                " VALUES (?, ?, ?, 'student_request', ?)",
                (a, b, float(score), now_iso()),
            )

    def decide_review(
        self, public_id: str, candidate_public_id: str, *, approve: bool, score: float,
        reviewer: str, note: str = "", source: str = "system_suggestion",
    ) -> None:
        """Record a human decision. Approval links `public_id` as a duplicate of the candidate.

        The complaint statuses are NOT changed automatically; the admin can close
        the duplicate separately if they want to.
        """
        if public_id.upper() == candidate_public_id.upper():
            raise ValueError("A complaint cannot be a duplicate of itself.")
        ts = now_iso()
        decision = "approved" if approve else "rejected"
        with self._conn() as conn:
            a = self._internal_id(conn, public_id)
            b = self._internal_id(conn, candidate_public_id)
            existing = conn.execute(
                "SELECT id FROM duplicate_reviews WHERE (complaint_id = ? AND candidate_id = ?)"
                " OR (complaint_id = ? AND candidate_id = ?)",
                (a, b, b, a),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE duplicate_reviews SET complaint_id = ?, candidate_id = ?, decision = ?, reviewer = ?,"
                    " note = ?, decided_at = ? WHERE id = ?",
                    (a, b, decision, reviewer, note, ts, existing["id"]),
                )
            else:
                conn.execute(
                    "INSERT INTO duplicate_reviews (complaint_id, candidate_id, score, source, decision, reviewer,"
                    " note, created_at, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (a, b, float(score), source, decision, reviewer, note, ts, ts),
                )
            if approve:
                conn.execute(
                    "INSERT OR IGNORE INTO relationships (complaint_id, related_complaint_id, identity_id,"
                    " relation_type, score, created_at) VALUES (?, ?, NULL, 'duplicate_of', ?, ?)",
                    (a, b, float(score), ts),
                )
            status = conn.execute("SELECT status FROM complaints WHERE id = ?", (a,)).fetchone()["status"]
            conn.execute(
                "INSERT INTO status_history (complaint_id, from_status, to_status, note, actor, event_type, created_at)"
                " VALUES (?, ?, ?, ?, ?, 'duplicate_review', ?)",
                (
                    a, status, status,
                    f"Duplicate suggestion vs {candidate_public_id.upper()} {decision}"
                    f" (similarity {score:.3f}){': ' + note if note else ''}",
                    reviewer, ts,
                ),
            )

    def reviews_df(self) -> pd.DataFrame:
        return self._df(
            """SELECT a.public_id AS complaint, b.public_id AS candidate, r.score, r.source, r.decision,
                      r.reviewer, r.note, r.created_at, r.decided_at,
                      a.title AS complaint_title, b.title AS candidate_title,
                      a.building AS complaint_building, b.building AS candidate_building
               FROM duplicate_reviews r
               JOIN complaints a ON a.id = r.complaint_id
               JOIN complaints b ON b.id = r.candidate_id
               ORDER BY r.created_at DESC, r.id DESC"""
        )

    def decided_pairs(self) -> list[tuple[str, str]]:
        df = self._df(
            """SELECT a.public_id AS x, b.public_id AS y FROM duplicate_reviews r
               JOIN complaints a ON a.id = r.complaint_id JOIN complaints b ON b.id = r.candidate_id
               WHERE r.decision <> 'pending'"""
        )
        return list(zip(df["x"], df["y"])) if not df.empty else []

    # --------------------------------------------------------------- analytics
    def history_df(self) -> pd.DataFrame:
        return self._df(
            """SELECT c.public_id, h.created_at, h.event_type, h.from_status, h.to_status, h.note, h.actor
               FROM status_history h JOIN complaints c ON c.id = h.complaint_id ORDER BY h.created_at, h.id"""
        )

    def relationships_df(self) -> pd.DataFrame:
        return self._df(
            """SELECT c.public_id, o.public_id AS related_public_id, r.identity_id, r.relation_type, r.score,
                      r.created_at
               FROM relationships r JOIN complaints c ON c.id = r.complaint_id
               LEFT JOIN complaints o ON o.id = r.related_complaint_id"""
        )

    def public_id_for_seed(self, seed_key: str) -> str | None:
        with self._conn() as conn:
            row = conn.execute("SELECT public_id FROM complaints WHERE seed_key = ?", (seed_key,)).fetchone()
        return row["public_id"] if row else None

    # -------------------------------------------------------- embedding cache
    def load_embeddings(self, public_ids: Sequence[str], model_name: str) -> dict[str, tuple[str, np.ndarray]]:
        if not public_ids:
            return {}
        out: dict[str, tuple[str, np.ndarray]] = {}
        with self._conn() as conn:
            for chunk_start in range(0, len(public_ids), 500):
                chunk = list(public_ids[chunk_start : chunk_start + 500])
                rows = conn.execute(
                    f"""SELECT c.public_id, e.text_hash, e.dim, e.vector FROM complaint_embeddings e
                        JOIN complaints c ON c.id = e.complaint_id
                        WHERE e.model_name = ? AND c.public_id IN ({','.join('?' * len(chunk))})""",
                    [model_name, *chunk],
                ).fetchall()
                for r in rows:
                    vec = np.frombuffer(r["vector"], dtype=np.float32).reshape(r["dim"])
                    out[r["public_id"]] = (r["text_hash"], vec)
        return out

    def save_embeddings(self, rows: Sequence[tuple[str, str, np.ndarray]], model_name: str) -> None:
        with self._conn() as conn:
            for public_id, thash, vec in rows:
                cid = self._internal_id(conn, public_id)
                v = np.asarray(vec, dtype=np.float32)
                conn.execute(
                    "INSERT OR REPLACE INTO complaint_embeddings (complaint_id, model_name, text_hash, dim, vector)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (cid, model_name, thash, int(v.shape[0]), v.tobytes()),
                )


def get_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "sqlite":
        storage = SQLiteStorage(settings.sqlite_path)
        storage.init_schema()
        return storage
    if settings.storage_backend in ("postgres", "supabase"):
        raise NotImplementedError(
            "A Postgres/Supabase backend is not implemented yet. Subclass `Storage` in "
            "campusfix/services/db.py, read DATABASE_URL from secrets, and register it here."
        )
    raise ValueError(f"Unknown storage backend: {settings.storage_backend!r}")
