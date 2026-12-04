"""Shared data structure for Tasks 3, 4 and 5: the playlist x track sparse matrix.

X[i, j] = 1 if playlist i contains track j. With 1M playlists x 2.26M tracks a
dense matrix would need ~2.2e12 cells; the sparse CSR one only stores the ~66M ones.

* Rows    = playlists  -> playlist similarity (Task 4) compares rows
* Columns = tracks     -> track similarity (Task 3) compares columns (co-occurrence)
* Task 5 (continuation) = recommend columns for a (partial) row

Scalability: the string -> integer id mapping is done by DuckDB directly on the
Parquet files (out-of-core). Python only receives two int32 arrays (row, col):
66M x 2 x 4 bytes ~ 0.5 GB for the full dataset, instead of 66M Python strings.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config


def build_playlist_track_matrix(min_track_playlists: int = 1) -> sp.csr_matrix:
    pt = f"read_parquet('{config.PLAYLIST_TRACKS_DIR}/*.parquet')"
    con = duckdb.connect()
    # column index for each track (optionally drop tracks that are too rare)
    con.execute(f"""
        CREATE TABLE ti AS
        SELECT track_uri, CAST(row_number() OVER (ORDER BY track_uri) - 1 AS INTEGER) AS col
        FROM (SELECT track_uri FROM {pt} GROUP BY track_uri
              HAVING COUNT(DISTINCT pid) >= {int(min_track_playlists)})""")
    # row index for each playlist
    con.execute(f"""
        CREATE TABLE pi AS
        SELECT pid, CAST(row_number() OVER (ORDER BY pid) - 1 AS INTEGER) AS "row"
        FROM (SELECT DISTINCT pid FROM {pt})""")
    coo = con.execute(f"""
        SELECT DISTINCT pi."row", ti.col
        FROM {pt} p JOIN ti USING (track_uri) JOIN pi USING (pid)""").fetchnumpy()
    n_rows = con.execute("SELECT COUNT(*) FROM pi").fetchone()[0]
    n_cols = con.execute("SELECT COUNT(*) FROM ti").fetchone()[0]

    X = sp.csr_matrix(
        (np.ones(len(coo["col"]), dtype=np.float32),
         (coo["row"].astype(np.int32), coo["col"].astype(np.int32))),
        shape=(n_rows, n_cols),
    )
    sp.save_npz(config.MATRIX_FILE, X)
    con.execute(f"COPY (SELECT * FROM ti ORDER BY col) TO '{config.TRACK_INDEX_FILE}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM pi ORDER BY \"row\") TO '{config.PLAYLIST_INDEX_FILE}' (FORMAT PARQUET)")
    return X


def load_matrix() -> tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame]:
    """Return (X, track_index[track_uri, col], playlist_index[pid, row])."""
    X = sp.load_npz(config.MATRIX_FILE).tocsr()
    return X, pd.read_parquet(config.TRACK_INDEX_FILE), pd.read_parquet(config.PLAYLIST_INDEX_FILE)
