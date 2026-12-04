"""Loading helpers used by every notebook: read the processed Parquet tables.

Always load only the columns you need (Parquet is columnar -> much less RAM).
For heavy aggregations prefer `duckdb_con()` which works out-of-core on the files.
"""
from __future__ import annotations

import pandas as pd

from . import config


def _read_dir(path, columns=None) -> pd.DataFrame:
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet in {path}. Run: python scripts/run_pipeline.py")
    return pd.concat((pd.read_parquet(f, columns=columns) for f in files), ignore_index=True)


def load_playlists(columns=None) -> pd.DataFrame:
    return _read_dir(config.PLAYLISTS_DIR, columns)


def load_playlist_tracks(columns=None) -> pd.DataFrame:
    return _read_dir(config.PLAYLIST_TRACKS_DIR, columns)


def load_tracks(columns=None) -> pd.DataFrame:
    return pd.read_parquet(config.TRACKS_FILE, columns=columns)


def duckdb_con():
    """DuckDB connection with 3 views (playlists, playlist_tracks, tracks) over the
    parquet files. Example: duckdb_con().sql("SELECT COUNT(*) FROM playlists").df()"""
    import duckdb

    con = duckdb.connect()
    con.execute(f"CREATE VIEW playlists AS SELECT * FROM read_parquet('{config.PLAYLISTS_DIR}/*.parquet')")
    con.execute(f"CREATE VIEW playlist_tracks AS SELECT * FROM read_parquet('{config.PLAYLIST_TRACKS_DIR}/*.parquet')")
    con.execute(f"CREATE VIEW tracks AS SELECT * FROM read_parquet('{config.TRACKS_FILE}')")
    return con
