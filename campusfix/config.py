"""Central configuration.

Values come from environment variables (optionally loaded from a local `.env`
file) and can be overridden by Streamlit secrets when running inside Streamlit.
No credentials are hard-coded here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

try:  # optional dependency; harmless if missing
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except Exception:  # pragma: no cover
    pass


def _secret(name: str) -> str | None:
    """Read a value from Streamlit secrets if available, without failing outside Streamlit."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        return None
    return None


def _get(name: str, default: str) -> str:
    return os.environ.get(name) or _secret(name) or default


@dataclass(frozen=True)
class Settings:
    storage_backend: str
    sqlite_path: Path
    database_url: str | None
    model_name: str
    similarity_threshold: float
    top_k: int


# Model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Default threshold chosen on the *dev* split of data/labeled_pairs.csv
# (see `python -m scripts.evaluate`). It is a starting point that admins can change.
DEFAULT_THRESHOLD = 0.39


def load_settings() -> Settings:
    sqlite_path = Path(_get("CAMPUSFIX_SQLITE_PATH", str(DATA_DIR / "campusfix.db")))
    if not sqlite_path.is_absolute():
        sqlite_path = PROJECT_ROOT / sqlite_path
    return Settings(
        storage_backend=_get("CAMPUSFIX_STORAGE", "sqlite").lower(),
        sqlite_path=sqlite_path,
        database_url=os.environ.get("DATABASE_URL") or _secret("DATABASE_URL"),
        model_name=_get("CAMPUSFIX_MODEL", DEFAULT_MODEL),
        similarity_threshold=float(_get("CAMPUSFIX_THRESHOLD", str(DEFAULT_THRESHOLD))),
        top_k=int(_get("CAMPUSFIX_TOP_K", "5")),
    )


CATEGORIES = [
    "Electrical",
    "Plumbing",
    "Furniture",
    "Cleanliness",
    "Network / Wi-Fi",
    "HVAC / Ventilation",
    "Civil / Structural",
    "Security",
    "Other",
]

BUILDINGS = [
    "Academic Block A",
    "Academic Block B",
    "Computer Lab Block",
    "Central Library",
    "Admin Block",
    "Cafeteria",
    "Sports Complex",
    "Boys Hostel 1",
    "Boys Hostel 2",
    "Girls Hostel 1",
]

STATUSES = ["Submitted", "Under Review", "Assigned", "In Progress", "Resolved", "Closed"]
OPEN_STATUSES = ["Submitted", "Under Review", "Assigned", "In Progress"]
DONE_STATUSES = ["Resolved", "Closed"]
