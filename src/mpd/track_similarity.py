"""Scalable track similarity from playlist co-occurrence.

The similarity index is a support-filtered, deduplicated track-to-playlist
posting table stored as Parquet. DuckDB builds and queries it without loading
the full playlist-track matrix into Python memory.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config

DEFAULT_MIN_SUPPORT = 20
MAX_NONIDENTICAL_SCORE = 0.999
_CONNECTIONS: dict[int, duckdb.DuckDBPyConnection] = {}


def _validate_method(method: str) -> None:
    if method not in {"jaccard", "cosine"}:
        raise ValueError(f"unknown method {method}")


def _validate_support(min_support: int) -> None:
    if min_support < 1:
        raise ValueError("min_support must be at least 1")


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _index_paths(min_support: int) -> tuple[Path, Path, Path]:
    directory = config.PROCESSED_DIR / "track_similarity"
    stem = f"min_support_{min_support}"
    return (
        directory / f"{stem}_postings.parquet",
        directory / f"{stem}_support.parquet",
        directory / f"{stem}_manifest.json",
    )


def _input_fingerprint() -> list[dict[str, int | str]]:
    files = sorted(config.PLAYLIST_TRACKS_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No playlist-track Parquet files in {config.PLAYLIST_TRACKS_DIR}. "
            "Run scripts/run_pipeline.py first."
        )
    return [
        {"name": file.name, "size": file.stat().st_size, "mtime_ns": file.stat().st_mtime_ns}
        for file in files
    ]


def _index_is_current(postings: Path, support: Path, manifest: Path,
                      min_support: int, inputs: list[dict[str, int | str]]) -> bool:
    if not postings.exists() or not support.exists() or not manifest.exists():
        return False
    try:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata == {"version": 1, "min_support": min_support, "inputs": inputs}


def _close_connections() -> None:
    for connection in _CONNECTIONS.values():
        connection.close()
    _CONNECTIONS.clear()


def build_similarity_index(min_support: int = DEFAULT_MIN_SUPPORT,
                           force: bool = False) -> Path:
    """Create a deduplicated posting index, excluding tracks below min_support."""
    _validate_support(min_support)
    postings, support, manifest = _index_paths(min_support)
    inputs = _input_fingerprint()
    # Reuse the index only while the Task 1 Parquet parts and support setting match.
    if not force and _index_is_current(postings, support, manifest, min_support, inputs):
        return postings

    postings.parent.mkdir(parents=True, exist_ok=True)
    _close_connections()
    source = _sql_path(config.PLAYLIST_TRACKS_DIR / "*.parquet")

    with tempfile.TemporaryDirectory(
        prefix=f".similarity-{min_support}-", dir=postings.parent
    ) as temporary_directory:
        temporary = Path(temporary_directory)
        postings_tmp = temporary / "postings.parquet"
        support_tmp = temporary / "support.parquet"

        connection = duckdb.connect()
        try:
            connection.execute(
                f"SET temp_directory = '{_sql_path(temporary)}'"
            )
            # Grouping by both fields enforces set membership: repeated tracks count once per playlist.
            connection.execute(
                f"""
                CREATE TEMP TABLE memberships AS
                SELECT track_uri, pid
                FROM read_parquet('{source}')
                WHERE track_uri IS NOT NULL
                GROUP BY track_uri, pid
                """
            )
            connection.execute(
                """
                CREATE TEMP TABLE eligible_support AS
                SELECT track_uri, COUNT(*) AS n_playlists
                FROM memberships
                GROUP BY track_uri
                HAVING COUNT(*) >= ?
                """,
                [min_support],
            )
            connection.execute(
                f"""
                COPY (
                    SELECT track_uri, n_playlists
                    FROM eligible_support
                    ORDER BY track_uri
                ) TO '{_sql_path(support_tmp)}'
                (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            connection.execute(
                f"""
                COPY (
                    SELECT m.track_uri, m.pid
                    FROM memberships m
                    INNER JOIN eligible_support s USING (track_uri)
                    ORDER BY m.track_uri, m.pid
                ) TO '{_sql_path(postings_tmp)}'
                (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        finally:
            connection.close()

        postings.unlink(missing_ok=True)
        support.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        postings_tmp.replace(postings)
        support_tmp.replace(support)
        manifest_tmp = temporary / "manifest.json"
        manifest_tmp.write_text(
            json.dumps(
                {"version": 1, "min_support": min_support, "inputs": inputs},
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest_tmp.replace(manifest)

    return postings


def _connection(min_support: int) -> duckdb.DuckDBPyConnection:
    postings = build_similarity_index(min_support)
    if min_support not in _CONNECTIONS:
        postings, support, _ = _index_paths(min_support)
        connection = duckdb.connect()
        connection.execute("PRAGMA threads=4")
        connection.execute(
            f"CREATE VIEW track_postings AS SELECT * FROM read_parquet('{_sql_path(postings)}')"
        )
        connection.execute(
            f"CREATE VIEW track_support AS SELECT * FROM read_parquet('{_sql_path(support)}')"
        )
        _CONNECTIONS[min_support] = connection
    return _CONNECTIONS[min_support]


def _candidate_query(method: str) -> str:
    if method == "jaccard":
        score = (
            "CAST(c.shared AS DOUBLE) / "
            "(q.n_playlists + s.n_playlists - c.shared)"
        )
    else:
        score = (
            "CAST(c.shared AS DOUBLE) / "
            "SQRT(q.n_playlists * s.n_playlists)"
        )
    # Restrict scoring to tracks sharing at least one playlist with the query track.
    return f"""
        WITH query_postings AS MATERIALIZED (
            SELECT pid FROM track_postings WHERE track_uri = ?
        ),
        query_support AS (
            SELECT COUNT(*) AS n_playlists FROM query_postings
        ),
        cooccurrence AS (
            SELECT p.track_uri, COUNT(*) AS shared
            FROM track_postings p
            INNER JOIN query_postings q USING (pid)
            WHERE p.track_uri <> ?
            GROUP BY p.track_uri
        )
        SELECT c.track_uri, LEAST({score}, {MAX_NONIDENTICAL_SCORE}) AS score,
               s.n_playlists
        FROM cooccurrence c
        INNER JOIN track_support s USING (track_uri)
        CROSS JOIN query_support q
    """


def _candidate_scores(uri: str, method: str, min_support: int,
                      limit: int | None = None) -> pd.DataFrame:
    connection = _connection(min_support)
    sql = _candidate_query(method) + " ORDER BY score DESC, c.track_uri"
    params: list[object] = [uri, uri]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return connection.execute(sql, params).df()


def _pair_counts(uri_a: str, uri_b: str,
                 min_support: int) -> tuple[int, int, int]:
    connection = _connection(min_support)
    result = connection.execute(
        """
        WITH a AS MATERIALIZED (
            SELECT pid FROM track_postings WHERE track_uri = ?
        ),
        b AS MATERIALIZED (
            SELECT pid FROM track_postings WHERE track_uri = ?
        )
        SELECT (SELECT COUNT(*) FROM a),
               (SELECT COUNT(*) FROM b),
               (SELECT COUNT(*) FROM a INNER JOIN b USING (pid))
        """,
        [uri_a, uri_b],
    ).fetchone()
    return tuple(int(value) for value in result)


def _score_from_counts(uri_a: str, uri_b: str, n_a: int, n_b: int,
                       shared: int, method: str) -> float:
    if uri_a == uri_b:
        return 1.0
    if not n_a or not n_b or not shared:
        return 0.0
    if method == "jaccard":
        score = shared / (n_a + n_b - shared)
    else:
        score = shared / np.sqrt(n_a * n_b)
    return min(float(score), MAX_NONIDENTICAL_SCORE)


def track_similarity(uri_a: str, uri_b: str, method: str = "jaccard",
                     min_support: int = DEFAULT_MIN_SUPPORT) -> float:
    """Return exact playlist co-occurrence similarity for a pair of tracks."""
    _validate_method(method)
    _validate_support(min_support)
    if uri_a == uri_b:
        return 1.0
    n_a, n_b, shared = _pair_counts(uri_a, uri_b, min_support)
    return _score_from_counts(uri_a, uri_b, n_a, n_b, shared, method)


def similarity_vector(uri: str, method: str = "jaccard",
                      min_support: int = DEFAULT_MIN_SUPPORT) -> np.ndarray:
    """Return similarities in the shared matrix's track-column order.

    This compatibility API is dense by definition. Use most_similar_tracks for
    scalable top-k queries.
    """
    _validate_method(method)
    _validate_support(min_support)
    index_path = config.TRACK_INDEX_FILE
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}; run the Task 1 pipeline first.")
    connection = _connection(min_support)
    n_tracks = connection.execute(
        f"SELECT COUNT(*) FROM read_parquet('{_sql_path(index_path)}')"
    ).fetchone()[0]
    result = np.zeros(int(n_tracks), dtype=np.float32)
    sql = (
        "WITH candidates AS (" + _candidate_query(method) + ") "
        f"SELECT i.col, c.score FROM candidates c "
        f"INNER JOIN read_parquet('{_sql_path(index_path)}') i USING (track_uri)"
    )
    for column, score in connection.execute(sql, [uri, uri]).fetchall():
        result[int(column)] = float(score)
    identity_column = connection.execute(
        f"""
        SELECT col FROM read_parquet('{_sql_path(index_path)}')
        WHERE track_uri = ?
        """,
        [uri],
    ).fetchone()
    if identity_column is not None:
        result[int(identity_column[0])] = 1.0
    return result


def most_similar_tracks(uri: str, k: int = 10, method: str = "jaccard",
                        min_support: int = DEFAULT_MIN_SUPPORT) -> pd.DataFrame:
    """Return the top-k co-occurring tracks without scoring the full catalogue."""
    _validate_method(method)
    _validate_support(min_support)
    if k < 0:
        raise ValueError("k must be non-negative")
    columns = ["track_uri", "score", "track_name", "artist_name", "n_playlists"]
    if k == 0:
        return pd.DataFrame(columns=columns)

    candidates = _candidate_scores(uri, method, min_support, limit=k)
    connection = _connection(min_support)
    if len(candidates) < k:
        excluded_uris = [uri, *candidates["track_uri"].tolist()]
        placeholders = ", ".join("?" for _ in excluded_uris)
        remaining = connection.execute(
            f"""
            SELECT track_uri, 0.0 AS score, n_playlists
            FROM track_support
            WHERE track_uri NOT IN ({placeholders})
            ORDER BY track_uri
            LIMIT ?
            """,
            [*excluded_uris, k - len(candidates)],
        ).df()
        candidates = pd.concat([candidates, remaining], ignore_index=True)
    if candidates.empty:
        return pd.DataFrame(columns=columns)

    connection.register("_track_similarity_candidates", candidates)
    try:
        return connection.execute(
            f"""
            SELECT c.track_uri, c.score, t.track_name, t.artist_name,
                   c.n_playlists
            FROM _track_similarity_candidates c
            LEFT JOIN read_parquet('{_sql_path(config.TRACKS_FILE)}') t
                USING (track_uri)
            ORDER BY c.score DESC, c.track_uri
            """
        ).df()
    finally:
        connection.unregister("_track_similarity_candidates")
