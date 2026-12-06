"""Task 2 - Statistics / aggregates.  OWNER: Lucas

Reusable functions; the explanations and plots are in notebooks/02_statistics.ipynb.
All functions use DuckDB SQL on the Parquet files, so they also work on 1000 slices.
"""
from .io import duckdb_con, load_tracks
import pandas as pd

def basic_counts():
    """Number of playlists, track occurrences, distinct tracks / artists / albums."""
    return duckdb_con().sql("""
        SELECT (SELECT COUNT(*) FROM playlists)                AS n_playlists,
               (SELECT COUNT(*) FROM playlist_tracks)          AS n_track_occurrences,
               (SELECT COUNT(*) FROM tracks)                   AS n_distinct_tracks,
               (SELECT COUNT(DISTINCT artist_uri) FROM tracks) AS n_distinct_artists,
               (SELECT COUNT(DISTINCT album_uri) FROM tracks)  AS n_distinct_albums
    """).df()


def top_tracks(k: int = 20):
    """The k tracks that appear in the most playlists."""
    return duckdb_con().sql(f"""
        SELECT track_name, artist_name, n_playlists FROM tracks
        ORDER BY n_playlists DESC LIMIT {k}""").df()


def top_artists(k: int = 20):
    """The k artists that appear in the most playlists."""
    return duckdb_con().sql(f"""
        SELECT t.artist_name, COUNT(DISTINCT pt.pid) AS n_playlists, COUNT(*) AS n_occurrences
        FROM playlist_tracks pt JOIN tracks t USING (track_uri)
        GROUP BY t.artist_name ORDER BY n_playlists DESC LIMIT {k}""").df()


def top_playlist_names(k: int = 20):
    """Most frequent (normalised) playlist titles."""
    return duckdb_con().sql(f"""
        SELECT name_norm, COUNT(*) AS n FROM playlists
        GROUP BY name_norm ORDER BY n DESC LIMIT {k}""").df()


def top_artists_for_title(keyword: str, k: int = 10):
    """The k artists that appear in the most playlists whose normalised title contains keyword."""
    kw = keyword.replace("'", "''")
    return duckdb_con().sql(f"""
        SELECT t.artist_name, COUNT(DISTINCT pt.pid) AS n_playlists
        FROM playlists p JOIN playlist_tracks pt USING (pid) JOIN tracks t USING (track_uri)
        WHERE p.name_norm LIKE '%{kw}%'
        GROUP BY t.artist_name ORDER BY n_playlists DESC LIMIT {k}""").df()


def long_tail_shares(top_frac: float = 0.01):
    """Share of tracks that appear in a single playlist, and share of all occurrences
    held by the top_frac most popular tracks."""
    tr = load_tracks()
    s = tr.n_playlists.sort_values(ascending=False)
    k = max(1, int(round(top_frac * len(s))))
    return {"share_single": float((tr.n_playlists == 1).mean()),
            "share_top": float(s.iloc[:k].sum() / s.sum())}


def stability_table(slice_counts=(1, 2, 5, 10, 20)):
    """Key statistics on the first n slices (the slice of a playlist is pid // 1000)."""
    con = duckdb_con()
    rows = []
    for n in slice_counts:
        lim = int(n) * 1000
        r = con.sql(f"""
        WITH pt  AS (SELECT * FROM playlist_tracks WHERE pid < {lim}),
             pop AS (SELECT track_uri, COUNT(DISTINCT pid) AS c FROM pt GROUP BY track_uri)
        SELECT
          (SELECT AVG(num_tracks) FROM playlists WHERE pid < {lim})    AS mean_tracks,
          (SELECT MEDIAN(num_tracks) FROM playlists WHERE pid < {lim}) AS median_tracks,
          (SELECT AVG((c = 1)::INT) FROM pop)                          AS share_single_playlist,
          (SELECT COUNT(*) FROM pop)                                   AS n_distinct_tracks,
          (SELECT AVG(num_followers) FROM playlists WHERE pid < {lim}) AS mean_followers
        """).df()
        r.insert(0, "n_slices", n)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)