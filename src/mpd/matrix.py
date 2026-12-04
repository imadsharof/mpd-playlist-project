"""Shared data structure for Tasks 3, 4 and 5: the playlist x track sparse matrix.

X[i, j] = 1 if playlist i contains track j. With 1M playlists x 2.2M tracks a
dense matrix would need ~2 TB; the sparse CSR one only stores the ~66M ones.

* Rows    = playlists  -> playlist similarity (Task 4) compares rows
* Columns = tracks     -> track similarity (Task 3) compares columns (co-occurrence)
* Task 5 (continuation) = recommend columns for a (partial) row
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .io import load_playlist_tracks


def build_playlist_track_matrix(min_track_playlists: int = 1) -> sp.csr_matrix:
    pt = load_playlist_tracks(columns=["pid", "track_uri"]).drop_duplicates()

    if min_track_playlists > 1:  # optional pruning of very rare tracks
        counts = pt["track_uri"].value_counts()
        pt = pt[pt["track_uri"].isin(counts[counts >= min_track_playlists].index)]

    track_codes, track_uris = pd.factorize(pt["track_uri"], sort=True)
    pid_codes, pids = pd.factorize(pt["pid"], sort=True)

    X = sp.csr_matrix(
        (np.ones(len(pt), dtype=np.float32), (pid_codes, track_codes)),
        shape=(len(pids), len(track_uris)),
    )
    sp.save_npz(config.MATRIX_FILE, X)
    pd.DataFrame({"track_uri": track_uris, "col": np.arange(len(track_uris))}).to_parquet(
        config.TRACK_INDEX_FILE, index=False)
    pd.DataFrame({"pid": pids, "row": np.arange(len(pids))}).to_parquet(
        config.PLAYLIST_INDEX_FILE, index=False)
    return X


def load_matrix() -> tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame]:
    """Return (X, track_index, playlist_index)."""
    X = sp.load_npz(config.MATRIX_FILE).tocsr()
    return X, pd.read_parquet(config.TRACK_INDEX_FILE), pd.read_parquet(config.PLAYLIST_INDEX_FILE)
