"""KPIs and chart data computed only from stored records."""

from __future__ import annotations

import io
from dataclasses import dataclass

import pandas as pd

from campusfix.config import DONE_STATUSES, OPEN_STATUSES, STATUSES

EXPORT_COLUMNS = [
    "public_id", "title", "description", "category", "building", "floor", "room", "status",
    "incident_at", "created_at", "updated_at", "resolved_at", "assigned_to", "staff_team",
    "resolution_note", "also_affected", "duplicate_of", "is_demo",
]


@dataclass
class KPIs:
    total: int
    open: int
    resolved: int
    duplicate_groups: int
    people_affected: int
    avg_resolution_hours: float | None
    resolved_with_time: int


def compute_kpis(complaints: pd.DataFrame, relationships: pd.DataFrame) -> KPIs:
    if complaints.empty:
        return KPIs(0, 0, 0, 0, 0, None, 0)
    total = len(complaints)
    open_n = int(complaints["status"].isin(OPEN_STATUSES).sum())
    resolved_n = int(complaints["status"].isin(DONE_STATUSES).sum())

    dup = relationships[relationships["relation_type"] == "duplicate_of"] if not relationships.empty else relationships
    # A group = one primary complaint plus every complaint confirmed as its duplicate.
    duplicate_groups = int(dup["related_public_id"].nunique()) if not dup.empty else 0

    identities = set(complaints["identity_id"].dropna().astype(int))
    if not relationships.empty:
        aff = relationships[relationships["relation_type"] == "affects_me_too"]["identity_id"].dropna()
        identities |= set(aff.astype(int))

    times = resolution_hours(complaints)
    avg = float(times.mean()) if len(times) else None
    return KPIs(total, open_n, resolved_n, duplicate_groups, len(identities), avg, int(len(times)))


def resolution_hours(complaints: pd.DataFrame) -> pd.Series:
    if complaints.empty or "resolved_at" not in complaints:
        return pd.Series(dtype=float)
    done = complaints.dropna(subset=["resolved_at"])
    if done.empty:
        return pd.Series(dtype=float)
    delta = pd.to_datetime(done["resolved_at"]) - pd.to_datetime(done["created_at"])
    hours = delta.dt.total_seconds() / 3600.0
    return hours[hours >= 0]


def counts_by(complaints: pd.DataFrame, column: str) -> pd.DataFrame:
    if complaints.empty:
        return pd.DataFrame(columns=[column, "count"])
    out = complaints[column].value_counts().rename_axis(column).reset_index(name="count")
    if column == "status":
        out["order"] = out["status"].map({s: i for i, s in enumerate(STATUSES)})
        out = out.sort_values("order").drop(columns="order")
    return out.reset_index(drop=True)


def daily_trend(complaints: pd.DataFrame) -> pd.DataFrame:
    """Complaints created per day, with zero-filled gaps."""
    if complaints.empty:
        return pd.DataFrame(columns=["date", "count"])
    dates = pd.to_datetime(complaints["created_at"]).dt.normalize()
    counts = dates.value_counts().sort_index()
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    counts = counts.reindex(full, fill_value=0)
    return pd.DataFrame({"date": counts.index, "count": counts.values})


def resolution_by_category(complaints: pd.DataFrame) -> pd.DataFrame:
    hours = resolution_hours(complaints)
    if hours.empty:
        return pd.DataFrame(columns=["category", "avg_hours", "n"])
    df = complaints.loc[hours.index, ["category"]].assign(hours=hours)
    out = df.groupby("category")["hours"].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"mean": "avg_hours", "count": "n"}).sort_values("avg_hours")


def to_csv_bytes(complaints: pd.DataFrame) -> bytes:
    cols = [c for c in EXPORT_COLUMNS if c in complaints.columns]
    buf = io.StringIO()
    complaints[cols].to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")  # BOM so Excel opens UTF-8 correctly


def filter_complaints(
    df: pd.DataFrame,
    *,
    statuses=None,
    categories=None,
    buildings=None,
    search: str = "",
) -> pd.DataFrame:
    out = df
    if statuses:
        out = out[out["status"].isin(statuses)]
    if categories:
        out = out[out["category"].isin(categories)]
    if buildings:
        out = out[out["building"].isin(buildings)]
    search = (search or "").strip().lower()
    if search:
        hay = (out["public_id"] + " " + out["title"] + " " + out["description"]).str.lower()
        out = out[hay.str.contains(search, regex=False)]
    return out
