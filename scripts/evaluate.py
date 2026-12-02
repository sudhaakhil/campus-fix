"""Evaluate the similarity threshold on data/labeled_pairs.csv (dev -> choose, test -> report).

    python -m scripts.evaluate
"""

from campusfix.config import DATA_DIR, load_settings
from campusfix.services.evaluation import best_threshold, compute_metrics, errors, load_pairs, score_pairs
from campusfix.services.ml import EmbeddingService


def main() -> None:
    model = EmbeddingService(load_settings().model_name)
    df = score_pairs(load_pairs(DATA_DIR / "labeled_pairs.csv"), model)
    dev, test = df[df["split"] == "dev"], df[df["split"] == "test"]
    t = best_threshold(dev["label"], dev["score"])
    for name, part in (("dev", dev), ("test", test)):
        m = compute_metrics(part["label"], part["score"], t)
        print(f"{name:4s} n={len(part):3d}  threshold={t:.2f}  P={m.precision:.3f}  R={m.recall:.3f}  "
              f"F1={m.f1:.3f}  acc={m.accuracy:.3f}  (TP {m.tp} FP {m.fp} TN {m.tn} FN {m.fn})")
    fp, fn = errors(test, t)
    for label, rows in (("False positives", fp), ("False negatives", fn)):
        print(f"\n{label} on test ({len(rows)}):")
        for r in rows.itertuples():
            print(f"  {r.score:.3f} [{r.kind}] {r.text_a!r} vs {r.text_b!r}")


if __name__ == "__main__":
    main()
