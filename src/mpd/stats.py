"""Task 2 - Statistics / aggregates.  OWNER: Person 2

Reusable functions; the explanations and plots are in notebooks/02_statistics.ipynb.
All functions use DuckDB SQL on the Parquet files, so they also work on 1000 slices.
"""
from .io import duckdb_con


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
