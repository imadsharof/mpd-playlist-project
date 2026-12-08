# INFO-H600 — Million Playlist Dataset project

ULB · Computing Foundations of Data Sciences · 2026-27 · group of 6
**Deadline: zip (report + code) on UV by 13 Dec 2026** · presentation (≤ 10 min) 14–18 Dec.

Who does what → **[TEAM.md](TEAM.md)**.

## Project structure
```
├── data/
│   ├── raw/          # mpd.slice.*.json  (NOT in git — each member downloads)
│   ├── processed/    # Parquet tables + sparse matrix (NOT in git — generated)
│   └── sample/       # synthetic slices for tests (generated, NOT in git)
├── src/mpd/          # shared Python package — reusable code goes HERE
│   ├── config.py               paths (never hard-code /Users/...)
│   ├── ingest.py               Task 1: JSON -> Parquet pipeline        (P1)
│   ├── io.py                   load helpers + DuckDB views              (P1)
│   ├── matrix.py               playlist x track sparse matrix           (P1)
│   ├── stats.py                Task 2                                   (P2)
│   ├── track_similarity.py     Task 3                                   (P3)
│   ├── playlist_similarity.py  Task 4                                   (P4)
│   ├── continuation.py         Task 5                                   (P5)
│   └── evaluation.py           Task 5 metrics                           (P6)
├── notebooks/        # one notebook per task: explanations + results + figures
│   ├── 01_pipeline_big_data.ipynb … 05_playlist_continuation.ipynb
│   └── 06_demo.ipynb           live demo for the presentation
├── scripts/
│   ├── download_subset.sh      download only N slices from Kaggle
│   ├── make_sample.py          synthetic data (test without downloading)
│   ├── run_pipeline.py         run Task 1
│   └── make_submission.sh      build the final zip for UV
├── report/           # report outline + figures (report/figures/)
├── presentation/
└── tests/            # pytest
```

## Setup (once, each member) — step by step, no experience needed
1. Install **Python 3.11+** (python.org), **Git** (git-scm.com) and **VS Code** with the extensions **Python** and **Jupyter** (Microsoft).
2. Open a terminal (VS Code: *Terminal → New Terminal*) and type, line by line:
```bash
git clone https://github.com/imadsharof/mpd-playlist-project.git
cd mpd-playlist-project
python3 -m venv .venv                 # creates a private Python environment for the project
source .venv/bin/activate             # Windows: .venv\Scripts\activate   -> "(.venv)" appears
pip install -r requirements.txt       # installs pandas, dask, duckdb, ...
pip install -e .                      # makes `import mpd` work everywhere
pytest -q                             # must print "2 passed" (uses fake data)
```
3. In VS Code: *File → Open Folder* → `mpd-playlist-project`. Open a notebook in `notebooks/`,
   click **Select Kernel** (top right) → **Python Environments** → the one in **`.venv`**, then **Run All**.

Every time you come back: open the folder in VS Code, and in the terminal `source .venv/bin/activate`.

## Get the data — do NOT download the 35 GB
The dataset is 1000 files `mpd.slice.X-Y.json` with 1000 playlists each (~33 MB per file).
Playlists are spread randomly over the slices, so **the first N slices are a random sample**.
We develop on 20 slices and produce final results on 50–100, with code that scales to all 1000.

**Option A — Kaggle CLI (only the slices you need)**
1. kaggle.com → Settings → API → *Create New Token* → move `kaggle.json` to `~/.kaggle/`, then `chmod 600 ~/.kaggle/kaggle.json`
2. `bash scripts/download_subset.sh 20`

**Option B — browser**: download the archive from Kaggle, copy only the first N `mpd.slice.*.json` into `data/raw/`, delete the rest.

**Option C — no data yet**: `python scripts/make_sample.py --n-slices 3`, then use `--raw-dir data/sample`.

## Run the pipeline (Task 1)
```bash
python scripts/run_pipeline.py --n-slices 20 --workers 4
```
Produces in `data/processed/`:
| file | content |
|---|---|
| `playlists/part-*.parquet` | 1 row / playlist (pid, name, name_norm, num_tracks, followers, …) |
| `playlist_tracks/part-*.parquet` | 1 row / (pid, pos, track_uri) |
| `tracks.parquet` | 1 row / distinct track + `n_playlists` (popularity) |
| `playlist_track_matrix.npz` | sparse CSR matrix playlists × tracks (for Tasks 3–5) |
| `track_index.parquet`, `playlist_index.parquet` | track_uri ↔ column, pid ↔ row |

Re-running skips slices already processed, so slices can be added incrementally.
Engines: `--engine multiprocessing` (default), `--engine dask`, or `--engine spark` (Apache Spark, needs Java 17+ and `pip install pyspark`). All engines write identical tables.

**Task 3 scaling addition:** the similarity index is built from these Parquet tables with a
minimum support of 20 distinct playlists. This filters noisy, low-support tracks
before candidate joins; the source tables remain complete. The same cutoff can
also be applied to the sparse matrix with `--min-track-playlists 20` when a
smaller Task 3 matrix is preferred.

## Track similarity (Task 3)
```bash
python scripts/evaluate_track_similarity.py --min-support 20 --sample-size 500 --num-hashes 32 64 128 256
```
Track similarity is exact Jaccard similarity over the sets of playlists
containing each track. The URI identifies an identical track (score 1); scores
for different URIs are capped at 0.999. The Parquet postings index deduplicates
`(pid, track_uri)` pairs, drops tracks below the support cutoff, and is rebuilt
when the Task 1 playlist-track files change.

The evaluation compares same-artist pairs with random pairs and benchmarks
MinHash with LSH against exact Jaccard on one reproducible subset. Its CSV and
JSON results are written under `data/processed/similarity_evaluation/`.
MinHash error is averaged across all pairs in the subset; speedup compares exact
all-pairs scoring time with signature creation, LSH index construction, and
queries. The LSH top-10 recall is also reported so speed is considered alongside
retrieval quality. Increase `--sample-size` for a larger benchmark; use the same
seed and subset size when comparing hash counts.

## Using the data in a notebook
```python
from mpd.io import load_playlists, load_tracks, duckdb_con
from mpd.matrix import load_matrix
con = duckdb_con()
con.sql("SELECT name_norm, COUNT(*) n FROM playlists GROUP BY 1 ORDER BY n DESC LIMIT 10").df()
X, track_index, playlist_index = load_matrix()
```
