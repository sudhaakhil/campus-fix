# CampusFix ML

**An Intelligent Campus Maintenance Complaint Detection and Resolution System**

A Streamlit app that collects campus maintenance complaints and uses the pretrained Hugging Face
model [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
to find complaints that describe the same problem. A person always makes the final call.

---

## Abstract

Campus maintenance offices get the same problem reported many times: one leaking bathroom ceiling turns into
a dozen tickets written in a dozen different ways. Keyword search misses paraphrases ("ceiling dripping" vs
"leak from the roof"). CampusFix ML encodes each complaint's title and description into a 384-dimensional
sentence embedding, normalises it to unit length, and ranks existing complaints by cosine similarity. Matching is
restricted by a rule-based location filter (same building), and the result is shown to the student *before*
they submit. The student can join an existing report, submit a new one, or ask an admin to review. Admins see
potential duplicate groups and approve or reject each suggestion. Nothing is merged automatically. The
similarity threshold is chosen on a hand-labelled dev split and evaluated on a separate test split with
precision, recall and F1.

## What the ML does, and what it does not do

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
cd C:\Users\<you>\OneDrive\Desktop\campusfix-ml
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

> **OneDrive note.** This folder is inside OneDrive. Sync can briefly lock `data/campusfix.db` and slows down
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

## Viva questions and answers

**1. What is a sentence embedding?**
A fixed-length vector (here 384 numbers) produced by a neural network so that sentences with similar meaning
end up pointing in similar directions in vector space.

**2. Why all-MiniLM-L6-v2?**
It is small (6 transformer layers, ~22M parameters, ~90 MB), fast on a laptop CPU, free on Hugging Face, and
trained with a contrastive objective on over a billion sentence pairs, which is exactly the "are these two
sentences about the same thing" task.

**3. How does the model produce one vector for a whole sentence?**
The transformer outputs one vector per token; the Sentence-Transformers pipeline mean-pools them (average over
tokens, ignoring padding) and then L2-normalises the result.

**4. What is cosine similarity and why use it?**
cos(A, B) = A·B / (‖A‖‖B‖), the cosine of the angle between two vectors. It ignores length and compares only
direction, which is what carries meaning in these embeddings. Range −1 to 1; for this model unrelated
sentences usually land around 0–0.3.

**5. Why normalise the vectors?**
After L2 normalisation ‖A‖ = ‖B‖ = 1, so cosine similarity is just the dot product, and similarity against all
stored complaints is one matrix multiplication. The ML Lab shows the norms (1.0000) and that the sum of the
384 element-wise products equals the score.

**6. Is this supervised learning?**
No training happens in this project. The model was pretrained by its authors; we use it for inference only.
The labelled pairs are used only to choose and evaluate the threshold.

**7. How did you choose the threshold?**
Swept thresholds from 0.20 to 0.95 on the dev split, picked the one with the highest F1 (ties go to the higher
threshold to reduce false alarms), then measured once on the test split.

**8. Why not tune on all the data?**
The reported numbers would be optimistically biased: the threshold would be fitted to the same examples it is
scored on. Keeping a separate test split gives an honest estimate, though a noisy one with this little data.

**9. Precision vs recall here?**
Precision: of the pairs we flag, how many are really the same issue. Recall: of the real duplicates, how many we
flag. A false positive costs an admin one click to reject; a false negative leaves a duplicate ticket. Because
a human confirms every suggestion, slightly favouring recall is acceptable.

**10. Why not just use keywords or TF-IDF?**
Keyword overlap misses paraphrases ("geyser not working" vs "no hot water") and over-matches texts that share
words but not meaning. The labelled pairs include `low_overlap` positives specifically to test this.

**11. Why filter by building instead of adding location to the text?**
Two identical texts in different buildings are different problems. Putting the location in the text would let
the model blend place and problem into one fuzzy score. Keeping location as a hard rule makes the score
explainable and the filter predictable.

**12. How do you make sure a complaint is never matched to itself?**
At submission time the draft is not stored yet, so it cannot be a candidate. In admin pairwise matching we use
only the upper triangle of the similarity matrix (`np.triu_indices(n, k=1)`), which excludes the diagonal. The
database also has `CHECK (complaint_id <> candidate_id)` on reviews. Unit tests cover all three.

**13. Why not auto-merge high-confidence duplicates?**
Errors are cheap to catch but expensive to undo. A wrongly merged complaint hides a real problem from the
office. The model suggests; a person decides.

**14. How is the model loaded efficiently in Streamlit?**
`@st.cache_resource` loads it once per server process and shares it across users and reruns. Complaint
vectors are cached in SQLite keyed by a hash of the text, so only new or edited complaints get encoded.

**15. What happens if the model fails to load?**
`try_load_embedding_service` catches the error. The app shows the reason and a fix, disables matching, and
still lets students submit and admins manage complaints.

**16. How do you prevent duplicate inserts when Streamlit reruns?**
Each draft gets a UUID `submission_token` stored in a UNIQUE column; demo rows have a UNIQUE `seed_key`. A
second insert with the same token returns the existing row instead of creating another.

**17. How are tracking codes protected?**
A 6-hex-character random code from `secrets.token_hex`, stored only as a SHA-256 hash and compared with
`hmac.compare_digest`. It is a convenience code, not a password; real deployments would add rate limiting.

**18. How would you scale this?**
Move storage to Postgres with the `pgvector` extension, store vectors there, and use an approximate
nearest-neighbour index. Batch-encode new complaints in a background job.

**19. How would you improve accuracy?**
Collect real complaints and admin decisions, then fine-tune the model with a contrastive loss on confirmed
duplicate / non-duplicate pairs; or try a larger model such as `all-mpnet-base-v2` and compare on the same
test split.

**20. What are the main sources of error you observed?**
See the ML Lab error tables. False positives are mostly pairs that share an object or place but differ in the
fault; false negatives are paraphrases with little shared vocabulary.

## Demo data notice

Everything in `data/demo_complaints.csv` is **DEMO DATA**: synthetic complaints written for this project, not
real reports. Names are fictional. Demo access codes are derived from each row's seed key so the tracking page
can be demonstrated; the Track tab lists three of them.
