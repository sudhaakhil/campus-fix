"""Basic local inference benchmark (CPU). Writes reports/benchmark.json.

    python -m scripts.benchmark
"""

import json
import platform
import statistics
import time
from datetime import datetime

import numpy as np
import pandas as pd

from campusfix.config import DATA_DIR, PROJECT_ROOT, load_settings
from campusfix.services.matching import SCOPE_ANY, Candidate, rank_matches
from campusfix.services.ml import EmbeddingService, complaint_text


def timed(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return times


def main() -> None:
    settings = load_settings()
    t0 = time.perf_counter()
    model = EmbeddingService(settings.model_name)
    load_s = time.perf_counter() - t0

    demo = pd.read_csv(DATA_DIR / "demo_complaints.csv", dtype=str, keep_default_na=False)
    texts = [complaint_text(t, d) for t, d in zip(demo["title"], demo["description"])]
    model.encode(texts[:4])  # warm-up

    single = timed(lambda: model.encode([texts[0]]), 30)
    batch = timed(lambda: model.encode(texts), 5)
    vecs = model.encode(texts)
    cands = [Candidate(public_id=f"CF-{i}", title=t, description="", building="X") for i, t in enumerate(texts)]
    big = np.vstack([vecs] * 25)  # 2,000 synthetic rows to test ranking cost
    big_c = cands * 25
    rank = timed(lambda: rank_matches(vecs[0], big_c, big, building="X", threshold=0.0, scope=SCOPE_ANY), 20)

    result = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version()},
        "model": settings.model_name,
        "model_load_seconds": round(load_s, 2),
        "encode_single_ms_median": round(statistics.median(single), 1),
        "encode_single_ms_p95": round(sorted(single)[int(0.95 * len(single)) - 1], 1),
        f"encode_batch_{len(texts)}_ms_median": round(statistics.median(batch), 1),
        "throughput_texts_per_s": round(len(texts) / (statistics.median(batch) / 1000), 1),
        "rank_2000_candidates_ms_median": round(statistics.median(rank), 2),
    }
    out = PROJECT_ROOT / "reports" / "benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
