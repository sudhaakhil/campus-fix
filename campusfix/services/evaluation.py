"""Evaluation of the similarity threshold against hand-labelled text pairs.

Ground truth comes from `data/labeled_pairs.csv` (label 1 = the two texts
describe the same maintenance problem, 0 = different problems). The file has a
`split` column: thresholds are chosen on `dev` and reported on `test` so the
reported numbers are not tuned on the data they are measured on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from campusfix.services.ml import Encoder

REQUIRED_COLUMNS = {"pair_id", "text_a", "text_b", "label", "split"}


@dataclass(frozen=True)
class Metrics:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else 0.0


def load_pairs(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"labeled pairs file is missing columns: {sorted(missing)}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("label must be 0 or 1")
    if not set(df["split"].unique()) <= {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    return df


def score_pairs(df: pd.DataFrame, encoder: Encoder) -> pd.DataFrame:
    """Add a `score` column = cosine similarity of the two texts' embeddings."""
    a = encoder.encode(df["text_a"].tolist())
    b = encoder.encode(df["text_b"].tolist())
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    out = df.copy()
    out["score"] = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)  # row-wise dot product = cosine
    return out


def compute_metrics(labels, scores, threshold: float) -> Metrics:
    labels = np.asarray(labels).astype(int)
    preds = (np.asarray(scores) >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    return Metrics(threshold=float(threshold), tp=tp, fp=fp, tn=tn, fn=fn)


def threshold_sweep(labels, scores, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.round(np.arange(0.20, 0.951, 0.01), 2)
    rows = []
    for t in thresholds:
        m = compute_metrics(labels, scores, float(t))
        rows.append({"threshold": float(t), "precision": m.precision, "recall": m.recall, "f1": m.f1})
    return pd.DataFrame(rows)


def best_threshold(labels, scores, thresholds=None) -> float:
    """Threshold with the highest F1; ties go to the higher threshold (fewer false alarms)."""
    sweep = threshold_sweep(labels, scores, thresholds)
    best = sweep.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"])


def errors(df_scored: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(false positives, false negatives) at the given threshold."""
    pred = df_scored["score"] >= threshold
    fp = df_scored[pred & (df_scored["label"] == 0)].sort_values("score", ascending=False)
    fn = df_scored[~pred & (df_scored["label"] == 1)].sort_values("score")
    return fp, fn
