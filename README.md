# CampusFix ML

**An Intelligent Campus Maintenance Complaint Detection and Resolution System**

CampusFix ML is a Streamlit-based maintenance complaint management system that uses semantic similarity to identify potentially duplicate reports. It integrates a pretrained [Sentence-Transformer model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) with a human-reviewed resolution workflow.

`Python 3.12` · `Streamlit` · `Sentence-Transformers` · `SQLite` · `Plotly`

## Project author

| Field | Details |
|---|---|
| Student name | Sudha Akhil Eswar Reddy |
| PRN | 250200369 |
| University | Sai University |
| School | School of Computing and Data Science |
| Programme | B.Tech, Second Year |

## Key features

- Semantic duplicate detection before complaint submission.
- Student complaint tracking and participation in existing reports.
- Administrative review, staff assignment and status management.
- Interactive analytics and model evaluation tools.
- Cached embeddings and reproducible benchmark scripts.

---

## Project overview

Campus maintenance offices get the same problem reported many times: one leaking bathroom ceiling turns into
a dozen tickets written in a dozen different ways. Keyword search misses paraphrases ("ceiling dripping" vs
"leak from the roof"). CampusFix ML encodes each complaint's title and description into a 384-dimensional
sentence embedding, normalises it to unit length, and ranks existing complaints by cosine similarity. Matching is
restricted by a rule-based location filter (same building), and the result is shown to the student *before*
they submit. The student can join an existing report, submit a new one, or ask an admin to review. Admins see
potential duplicate groups and approve or reject each suggestion. Nothing is merged automatically. The
similarity threshold is chosen on a hand-labelled dev split and evaluated on a separate test split with
precision, recall and F1.

## Machine learning scope

| Does | Does not |
|---|---|
| Turns text into a 384-d vector with a pretrained Sentence-Transformer | Fine-tune or train any model |
| Computes real cosine similarity (`a @ b.T` on unit vectors) | Use keyword matching, random or hard-coded scores |
| Ranks candidates and applies a configurable threshold | Predict category, urgency or priority |
| Shows the exact computed score for every suggestion | Use an LLM or any paid API |
| Suggests potential duplicates for a human to confirm | Merge or close anything automatically |

Location is **not** mixed into the score. It is a separate filter and label (same room, same floor, same
building, different building), so the score you see is always the pure text similarity.

## Architecture

```
app.py                      Entry point: page config, theme, st.navigation, loads model + DB once
app_pages/
  home.py                   Overview
  student.py                Submit (with pre-submission matching) and track
  admin.py                  DEMO MODE admin console: filters, duplicate review, assign, status, CSV
  analytics.py              Plotly KPIs and charts from stored records
  ml_lab.py                 Live embedding comparison + dev/test evaluation
campusfix/
  config.py                 Settings from env / .env / Streamlit secrets; categories, buildings, statuses
  seed.py                   Idempotent DEMO DATA loader
  services/
    ml.py                   EmbeddingService (SentenceTransformer), l2_normalize, cosine maths
    matching.py             rank_matches, location rules, duplicate pairs, union-find grouping
    index.py                Embedding cache glue (only re-encodes new or edited complaints)
    db.py                   Storage interface + SQLiteStorage (6 tables + embedding cache)
    workflow.py             Status state machine
    validation.py           Input validation and cleaning
    analytics.py            KPIs, chart data, filters, CSV export
    evaluation.py           Precision / recall / F1, threshold sweep, error analysis
  ui/
    theme.py                Palette + scoped CSS
    components.py           KPI cards, badges, match cards, timeline, empty states
    state.py                st.cache_resource wrappers for the model and storage
data/
  demo_complaints.csv       80 synthetic complaints (DEMO DATA)
  labeled_pairs.csv         66 hand-labelled text pairs, split dev/test
scripts/                    seed.py, evaluate.py, benchmark.py
tests/unit/                 Deterministic tests (fake encoder, temp SQLite)
tests/integration/          Tests that load the real model (pytest -m model)
```

### Request flow: student submission

1. The form is validated (`services/validation.py`).
2. `title + ". " + description` is encoded by the model into a unit vector.
3. Stored complaints are embedded, reading from the `complaint_embeddings` cache. The cache key includes a
   SHA-256 of the text, so edited complaints are re-encoded.
4. `rank_matches` computes cosine similarity against every candidate, drops other buildings (by default),
   drops scores below the threshold, and returns the top 5 sorted by score.
5. The student chooses: **This affects me too** (adds a `relationships` row), **Submit as new**, or
   **Submit mine and request review** (creates the complaint plus a pending `duplicate_reviews` row).
6. The complaint gets an ID (`CF-1081`) and a random 6-character access code. Only a SHA-256 hash of the code
   is stored.

### Database (SQLite, normalised)

| Table | Purpose |
|---|---|
| `complaints` | One row per report; `submission_token` and `seed_key` are UNIQUE to stop duplicate inserts on reruns |
| `identities` | Named or anonymous reporters |
| `staff` | Maintenance staff and team |
| `relationships` | `affects_me_too` (identity → complaint) and `duplicate_of` (complaint → complaint), unique |
| `status_history` | Audit trail: every status change, assignment, note and duplicate decision with actor and time |
| `duplicate_reviews` | Pending / approved / rejected suggestions with the score, reviewer and note |
| `complaint_embeddings` | Cache of vectors per model (not business data) |

`Storage` in `services/db.py` is an abstract interface. To move to Supabase Postgres, implement a
`PostgresStorage(Storage)` that reads `DATABASE_URL` from secrets and register it in `get_storage()`. **This
backend is not implemented**; selecting `CAMPUSFIX_STORAGE=postgres` raises a clear `NotImplementedError`.

### Status workflow

```
Submitted ──► Under Review ──► Assigned ──► In Progress ──► Resolved ──► Closed
    │              │              ▲  │            │             │
    └──► Assigned  └──► Closed    │  └► Under Review  ◄─────────┘ (reopen to In Progress)
    └──► Closed                   └──── (back from In Progress)
```

Assigned and In Progress need a staff member. Resolved needs a resolution note. Closed is final.

## Setup on Windows

Needs Python 3.12 (3.13 should work too but this was built and tested on 3.12.10).

```powershell
git clone https://github.com/sudhaakhil/campus-fix.git
cd campus-fix
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Optional but much smaller: CPU-only PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call
`.\.venv\Scripts\python -m streamlit run app.py` directly.

On the first run the model (~90 MB) downloads from Hugging Face into `%USERPROFILE%\.cache\huggingface`. No
API key is needed. The database `data/campusfix.db` is created and filled with DEMO DATA automatically when
empty.

> **OneDrive note.** If the project is stored inside OneDrive, Sync can briefly lock `data/campusfix.db` and slows down
> the large `.venv`. If you see `database is locked`, pause OneDrive sync or set
> `CAMPUSFIX_SQLITE_PATH=C:\Projects\campusfix-data\campusfix.db` in `.env`.

### Useful commands

```powershell
python -m pytest -m "not model"   # fast deterministic tests
python -m pytest -m model         # tests that load the real model
python -m pytest                  # everything
python -m scripts.evaluate        # dev/test evaluation in the terminal
python -m scripts.benchmark       # CPU inference benchmark -> reports/benchmark.json
python -m scripts.seed            # (re)load demo data; safe to repeat
```

## Evaluation

Run `python -m scripts.evaluate`. Results measured on 2026-11-17 with the pinned versions:

| Split | Pairs | Threshold | Precision | Recall | F1 | Accuracy | TP / FP / TN / FN |
|---|---|---|---|---|---|---|---|
| dev (used to choose the threshold) | 34 | 0.39 | 0.773 | 1.000 | 0.872 | 0.853 | 17 / 5 / 12 / 0 |
| **test (held out)** | 32 | 0.39 | **0.727** | **1.000** | **0.842** | 0.812 | 16 / 6 / 10 / 0 |

The threshold 0.39 maximised F1 on dev and is the app's default (`CAMPUSFIX_THRESHOLD`).

**Error analysis (test).** All 6 false positives are pairs about the *same object or place with a different
fault*, e.g. "The water cooler is leaking" vs "The water cooler water is not cold" (0.715), or "The hand dryer
does not switch on" vs "The hand dryer blows cold air only" (0.678). The model encodes topic more strongly
than fault type. There were no false negatives at this threshold: every paraphrase pair, including the
low-word-overlap ones, scored above 0.39. In the app, false positives cost an admin one *Reject* click, which
is why a human confirms every suggestion.

These figures come from 66 hand-written pairs; treat them as a sanity check on this dataset, not as real-world
accuracy.

## Benchmark

`python -m scripts.benchmark` (CPU only, Intel laptop, Windows 11, Python 3.12.10, 2026-11-17).
Raw output: `reports/benchmark.json`.

| Measure | Result |
|---|---|
| Model load (from local cache) | 14.4 s, once per server process |
| Encode one complaint (median / p95) | 10.2 ms / 16.2 ms |
| Encode 80 complaints in one batch | 273 ms (≈ 294 texts/s) |
| Rank one query against 2,000 stored vectors | 4.9 ms |

Load time includes importing PyTorch and is the main start-up cost; per-submission matching is well under
a second.

## Deploying to Streamlit Community Cloud

1. Push the repo to GitHub (the `.gitignore` already excludes `.venv`, `.env`, secrets and the database).
2. On share.streamlit.io choose **New app**, pick the repo, branch and `app.py`.
3. Python version: 3.12 under *Advanced settings*. Paste any overrides from `.streamlit/secrets.toml.example`
   into *Secrets* (none are required).
4. The first boot downloads PyTorch and the model, so it takes several minutes.

**Persistence caveat.** Community Cloud's file system is not durable. The SQLite file is wiped whenever the app
restarts, redeploys or sleeps, so submitted complaints disappear and the demo data is re-seeded. That is fine
for a demo and not acceptable for real use; real use needs the Postgres backend described above.

This project has **not** been deployed as part of the build.

## Limitations

- **Small, synthetic data.** 80 demo complaints and 66 labelled pairs, all written for this project. The
  evaluation numbers describe this dataset only; one changed prediction moves test metrics by several points.
- **Single annotator.** The pair labels were written by one person (the developer), so there is no
  inter-annotator agreement figure.
- **Threshold tuning.** The threshold is chosen on dev and reported on test. The ML Lab also lets you move the
  threshold on test; that view is labelled as exploration because it is tuning on test data.
- **Pretrained, general-purpose model.** `all-MiniLM-L6-v2` was trained on general English sentence pairs, not
  on maintenance complaints. It tends to score texts that share an object or place ("water cooler",
  "room 110") as similar even when the faults differ.
- **English only.** Hinglish or regional-language complaints are not handled well.
- **Location is exact-match text.** "Floor 2" vs "2nd floor" counts as different floors (building is chosen
  from a list, so the building filter is reliable).
- **Groups can chain at a low threshold.** Duplicate groups are connected components, so at 0.39 a weak link
  can pull an unrelated report into a group (observed: a water-logging report joined a Wi-Fi group at 0.41).
  The admin decides pair by pair, so nothing is merged wrongly, but the group view can look noisy.
- **Cold start.** The first page load after starting the server takes roughly 30–40 s on a laptop CPU while
  PyTorch and the model load; later page loads reuse the cached model.
- **Admin is DEMO MODE.** There is no authentication. Anyone with the URL can use the admin page.
- **Brute-force search.** Each query is compared to every complaint (O(n)). That is milliseconds for thousands
  of rows; a vector index (FAISS, pgvector) would be needed for hundreds of thousands.
- **No Postgres backend yet**, only the interface for one.

## Future improvements

- Introduce authenticated, role-based access for students and maintenance administrators.
- Implement persistent PostgreSQL storage and vector indexing for larger deployments.
- Expand the labelled dataset with verified maintenance reports and evaluate domain-specific models.
- Improve multilingual support and location normalization.

## Demo data notice

Everything in `data/demo_complaints.csv` is **DEMO DATA**: synthetic complaints written for this project, not
real reports. Names are fictional. Demo access codes are derived from each row's seed key so the tracking page
can be demonstrated; the Track tab lists three of them.
