"""Task 1 - Ingestion pipeline: raw MPD JSON slices -> columnar Parquet tables.

Why this design (summary, details in notebooks/01_pipeline_big_data.ipynb):

* The 35 GB dataset is split in 1000 independent JSON files ("slices") of
  1000 playlists each (~33 MB per file). A slice fits easily in RAM, the whole
  dataset does not. So we process ONE SLICE AT A TIME (streaming / chunking):
  peak memory is bounded by the size of one slice, whatever the number of slices.
* Slices are independent -> embarrassingly parallel (multiprocessing Pool, one
  worker per slice). The exact same "map one slice -> parquet" function could be
  run by Spark/Dask workers on a cluster: the design scales to the full dataset.
* The nested JSON is flattened into 3 normalised tables (like a star schema):
      playlists        (1 row per playlist)
      playlist_tracks  (1 row per (playlist, position) -> the "fact" table)
      tracks           (1 row per distinct track -> dimension table)
  stored in Parquet (columnar, compressed ~10x smaller than JSON, typed, and
  readable lazily column by column by pandas / DuckDB / Spark / Dask).
* The step is idempotent & resumable: a slice whose parquet already exists is
  skipped, so we can add slices incrementally (10 -> 100 -> 1000).

Usage (from project root):
    python -m mpd.ingest --n-slices 50 --workers 4
or simply:  python scripts/run_pipeline.py --n-slices 50
"""
from __future__ import annotations

import argparse
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from . import config

SLICE_RE = re.compile(r"mpd\.slice\.(\d+)-(\d+)\.json$")

PLAYLIST_COLS = [
    "pid", "name", "name_norm", "description", "collaborative", "modified_at",
    "num_tracks", "num_albums", "num_artists", "num_followers", "num_edits",
    "duration_ms",
]
TRACK_COLS = [
    "track_uri", "track_name", "artist_uri", "artist_name",
    "album_uri", "album_name", "duration_ms",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_name(name: str) -> str:
    """Normalise a playlist title (same idea as the official MPD stats script):
    lowercase, remove punctuation, collapse spaces. 'Chill Vibes!!' -> 'chill vibes'.

    Cleaning rule found on the real data: ~1.6 % of titles contain ONLY emojis or
    symbols ('❤️', '🔥🔥'). Removing punctuation would turn them into '' and merge
    them all into one meaningless title, so for those we keep the lowercased title."""
    raw = re.sub(r"\s+", " ", (name or "").lower()).strip()
    norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", raw)).strip()
    return norm if norm else raw


def list_slices(raw_dir: Path = config.RAW_DIR, n_slices: int | None = None) -> list[Path]:
    """Return slice files sorted by their start index (0-999, 1000-1999, ...)."""
    files = [p for p in Path(raw_dir).rglob("mpd.slice.*.json") if SLICE_RE.search(p.name)]
    files.sort(key=lambda p: int(SLICE_RE.search(p.name).group(1)))
    return files[:n_slices] if n_slices else files


def slice_id(path: Path) -> str:
    start, end = SLICE_RE.search(path.name).groups()
    return f"{int(start):07d}-{int(end):07d}"



# --------------------------------------------------------------------------- #
# Map step: one JSON slice -> 3 small DataFrames
# --------------------------------------------------------------------------- #
def clean_slice_tables(
    df_pl: pd.DataFrame, df_pt: pd.DataFrame, df_tr: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Apply explicit data cleaning rules and return cleaned tables + audit stats."""
    stats = {
        "raw_playlists": len(df_pl),
        "raw_pt_rows": len(df_pt),
        "raw_tracks": len(df_tr),
    }

    # 1. Remove playlists without a valid ID or with 0 tracks
    df_pl = df_pl.dropna(subset=["pid"]).drop_duplicates(subset=["pid"])
    df_pl = df_pl[df_pl["num_tracks"] > 0].copy()

    # 2. Clean playlist text fields (preserving emoji-only titles via normalize_name)
    df_pl["name"] = df_pl["name"].fillna("").astype(str).str.strip()
    df_pl["name_norm"] = df_pl["name"].map(normalize_name)
    df_pl["description"] = df_pl["description"].fillna("").astype(str).str.strip()

    # 3. Clean track metadata: require valid track_uri and positive duration
    df_tr = df_tr.dropna(subset=["track_uri"]).drop_duplicates(subset=["track_uri"]).copy()
    df_tr = df_tr[df_tr["duration_ms"].notna() & (df_tr["duration_ms"] >= 0)].copy()
    for col in ["track_name", "artist_name", "album_name"]:
        df_tr[col] = df_tr[col].fillna("Unknown").astype(str).str.strip()
        df_tr.loc[df_tr[col] == "", col] = "Unknown"

    # 4. Enforce referential integrity & valid positions in playlist_tracks
    valid_pids = set(df_pl["pid"])
    valid_uris = set(df_tr["track_uri"])
    df_pt = df_pt.dropna(subset=["pid", "pos", "track_uri"]).copy()
    df_pt = df_pt[
        (df_pt["pos"] >= 0)
        & (df_pt["pid"].isin(valid_pids))
        & (df_pt["track_uri"].isin(valid_uris))
    ].copy()

    # Recompute exact num_tracks after filtering invalid tracks (if any)
    actual_counts = df_pt.groupby("pid").size()
    df_pl["num_tracks"] = df_pl["pid"].map(actual_counts).fillna(0).astype("int32")
    df_pl = df_pl[df_pl["num_tracks"] > 0].copy()

    stats["dropped_playlists"] = stats["raw_playlists"] - len(df_pl)
    stats["dropped_pt_rows"] = stats["raw_pt_rows"] - len(df_pt)
    stats["dropped_tracks"] = stats["raw_tracks"] - len(df_tr)
    return df_pl, df_pt, df_tr, stats


def parse_slice(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    playlists, pt_rows, track_rows = [], [], []
    for pl in data["playlists"]:
        pid = pl["pid"]
        playlists.append({
            "pid": pid,
            "name": pl.get("name", ""),
            "name_norm": normalize_name(pl.get("name", "")),
            "description": pl.get("description"),          # optional field
            "collaborative": str(pl.get("collaborative")).lower() == "true",
            "modified_at": pl.get("modified_at"),
            "num_tracks": pl.get("num_tracks"),
            "num_albums": pl.get("num_albums"),
            "num_artists": pl.get("num_artists"),
            "num_followers": pl.get("num_followers"),
            "num_edits": pl.get("num_edits"),
            "duration_ms": pl.get("duration_ms"),
        })
        for t in pl["tracks"]:
            pt_rows.append((pid, t["pos"], t["track_uri"]))
            track_rows.append((t["track_uri"], t["track_name"], t["artist_uri"],
                               t["artist_name"], t["album_uri"], t["album_name"],
                               t["duration_ms"]))

    df_pl = pd.DataFrame(playlists, columns=PLAYLIST_COLS)
    df_pl["modified_at"] = pd.to_datetime(df_pl["modified_at"], unit="s", errors="coerce")
    df_pt = pd.DataFrame(pt_rows, columns=["pid", "pos", "track_uri"])
    df_tr = pd.DataFrame(track_rows, columns=TRACK_COLS)

    # Explicit data cleaning & referential integrity
    df_pl, df_pt, df_tr, _ = clean_slice_tables(df_pl, df_pt, df_tr)

    # Compact dtypes -> less RAM & smaller files
    for c in ["pid", "num_tracks", "num_albums", "num_artists", "num_followers", "num_edits"]:
        df_pl[c] = df_pl[c].fillna(0).astype("int32")
    df_pt[["pid", "pos"]] = df_pt[["pid", "pos"]].astype("int32")
    df_tr["duration_ms"] = df_tr["duration_ms"].astype("int32")
    return df_pl, df_pt, df_tr


def process_slice(path: Path, overwrite: bool = False) -> dict:
    """Parse one slice and write its 3 parquet parts. Safe to run in parallel."""
    sid = slice_id(path)
    out_pl = config.PLAYLISTS_DIR / f"part-{sid}.parquet"
    out_pt = config.PLAYLIST_TRACKS_DIR / f"part-{sid}.parquet"
    out_tr = config.TRACKS_RAW_DIR / f"part-{sid}.parquet"
    if not overwrite and out_pl.exists() and out_pt.exists() and out_tr.exists():
        return {"slice": sid, "skipped": True}

    t0 = time.perf_counter()
    df_pl, df_pt, df_tr = parse_slice(path)
    df_pl.to_parquet(out_pl, index=False)
    df_pt.to_parquet(out_pt, index=False)
    df_tr.to_parquet(out_tr, index=False)
    return {"slice": sid, "skipped": False, "playlists": len(df_pl),
            "rows": len(df_pt), "seconds": round(time.perf_counter() - t0, 2)}


def _process_slice_star(args):
    return process_slice(*args)


# --------------------------------------------------------------------------- #
# Reduce step: global track catalogue (deduplicated over all slices)
# --------------------------------------------------------------------------- #
def build_track_catalogue() -> pd.DataFrame:
    """Merge per-slice track tables into one deduplicated catalogue, adding the
    number of playlists each track appears in (its popularity).
    DuckDB is used because it streams over the parquet files out-of-core."""
    import duckdb

    con = duckdb.connect()
    tracks_glob = str(config.TRACKS_RAW_DIR / "*.parquet")
    pt_glob = str(config.PLAYLIST_TRACKS_DIR / "*.parquet")
    df = con.execute(f"""
        WITH cat AS (
            SELECT track_uri, any_value(track_name) AS track_name,
                   any_value(artist_uri) AS artist_uri, any_value(artist_name) AS artist_name,
                   any_value(album_uri) AS album_uri, any_value(album_name) AS album_name,
                   any_value(duration_ms) AS duration_ms
            FROM read_parquet('{tracks_glob}') GROUP BY track_uri
        ),
        pop AS (
            SELECT track_uri, COUNT(*) AS n_occurrences, COUNT(DISTINCT pid) AS n_playlists
            FROM read_parquet('{pt_glob}') GROUP BY track_uri
        )
        SELECT cat.*, pop.n_occurrences, pop.n_playlists
        FROM cat JOIN pop USING (track_uri)
        ORDER BY n_playlists DESC
    """).df()
    df.to_parquet(config.TRACKS_FILE, index=False)
    return df


def _remove_foreign_files() -> None:
    """If the tables were last written by Spark (files named part-00000-<uuid>...),
    remove them before the Python engines write part-<slice>.parquet, so that the
    same rows are never stored twice."""
    for d in (config.PLAYLISTS_DIR, config.PLAYLIST_TRACKS_DIR, config.TRACKS_RAW_DIR):
        for f in d.iterdir():
            if f.is_file() and not re.fullmatch(r"part-\d{7}-\d{7}\.parquet", f.name):
                f.unlink()


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(n_slices: int | None = None, workers: int = 4, overwrite: bool = False,
        raw_dir: Path = config.RAW_DIR, build_matrix: bool = True,
        min_track_playlists: int = 1, engine: str = "multiprocessing") -> None:
    """engine = "multiprocessing" (default), "dask" (dask.delayed task graph, course 3.2),
    "spark" (PySpark DataFrames, course 3.3) or "sequential".
    All engines write the same tables in the same folders."""
    for d in (config.PLAYLISTS_DIR, config.PLAYLIST_TRACKS_DIR, config.TRACKS_RAW_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if engine != "spark":
        _remove_foreign_files()
    slices = list_slices(raw_dir, n_slices)
    if not slices:
        raise FileNotFoundError(
            f"No mpd.slice.*.json found in {raw_dir}. See README.md -> 'Get the data'.")
    if workers <= 1:
        engine = "sequential"
    print(f"[ingest] {len(slices)} slice(s) -> {config.PROCESSED_DIR} "
          f"| engine={engine}, {workers} worker(s)")

    t0 = time.perf_counter()
    jobs = [(p, overwrite) for p in slices]
    if engine == "spark":
        from .spark_ingest import ingest_with_spark
        info = ingest_with_spark(slices, workers=workers)
        results = [{"skipped": False}] * len(slices)
        print(f"[spark] {info}")
    elif engine == "dask":
        # One independent task per slice: the task graph has no edges, so the
        # degree of concurrency = number of slices (embarrassingly parallel).
        import dask
        tasks = [dask.delayed(process_slice)(p, ow) for p, ow in jobs]
        results = list(dask.compute(*tasks, scheduler="processes", num_workers=workers))
    elif engine == "multiprocessing":
        with Pool(workers) as pool:
            results = list(pool.imap_unordered(_process_slice_star, jobs))
    else:
        results = [process_slice(*j) for j in jobs]
    done = [r for r in results if not r["skipped"]]
    print(f"[ingest] parsed {len(done)} new slice(s), skipped {len(results) - len(done)} "
          f"in {time.perf_counter() - t0:.1f}s")

    tracks = build_track_catalogue()
    print(f"[catalogue] {len(tracks):,} distinct tracks -> {config.TRACKS_FILE.name}")

    if build_matrix:
        from .matrix import build_playlist_track_matrix
        X = build_playlist_track_matrix(min_track_playlists=min_track_playlists)
        print(f"[matrix] playlist x track sparse matrix {X.shape}, nnz={X.nnz:,}")
    print(f"[done] total {time.perf_counter() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description="MPD ingestion pipeline (Task 1)")
    ap.add_argument("--n-slices", type=int, default=None, help="process only the first N slices")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--no-matrix", action="store_true")
    ap.add_argument("--min-track-playlists", type=int, default=1,
                    help="drop tracks appearing in fewer playlists from the matrix")
    ap.add_argument("--engine", choices=["multiprocessing", "dask", "sequential", "spark"],
                    default="multiprocessing")
    a = ap.parse_args()
    run(a.n_slices, a.workers, a.overwrite, a.raw_dir, not a.no_matrix,
        a.min_track_playlists, a.engine)


if __name__ == "__main__":
    main()
