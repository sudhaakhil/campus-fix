from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from campusfix.services.db import SQLiteStorage  # noqa: E402
from campusfix.services.validation import ComplaintInput  # noqa: E402


class FakeEncoder:
    """Deterministic stand-in for the real model, used ONLY in unit tests.

    Texts registered in `table` get fixed vectors so tests can assert exact
    rankings. Unknown texts get a vector derived from a hash, which is stable
    across runs but semantically meaningless (that is fine for plumbing tests).
    """

    def __init__(self, table: dict[str, list[float]] | None = None, dim: int = 4):
        self.table = {k: np.asarray(v, dtype=np.float32) for k, v in (table or {}).items()}
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        out = []
        for t in texts:
            if t in self.table:
                out.append(self.table[t])
            else:
                rng = np.random.default_rng(abs(hash(t)) % (2**32))
                out.append(rng.normal(size=self.dim).astype(np.float32))
        arr = np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return arr / norms


@pytest.fixture
def storage(tmp_path):
    s = SQLiteStorage(tmp_path / "test.db")
    s.init_schema()
    return s


def make_input(**overrides) -> ComplaintInput:
    base = dict(
        reporter_name="Test Student",
        anonymous=False,
        anonymous_id="",
        title="Fan not working in room",
        description="The ceiling fan in the room does not rotate at any speed setting.",
        category="Electrical",
        building="Boys Hostel 1",
        floor="1",
        room="110",
        incident_at=datetime(2026, 11, 1, 10, 0),
    )
    base.update(overrides)
    return ComplaintInput(**base)


@pytest.fixture
def complaint_input():
    return make_input
