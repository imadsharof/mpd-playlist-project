"""Task 2 - Statistics / aggregates.  OWNER: Person 2

Put here reusable functions; the narrative + plots go in notebooks/02_statistics.ipynb.
Prefer DuckDB (mpd.io.duckdb_con) for aggregations: it scales to all slices.
"""
from .io import duckdb_con


def basic_counts():
    """Number of playlists, (distinct) tracks, artists, albums, edits..."""
    return duckdb_con().sql("""
        SELECT (SELECT COUNT(*) FROM playlists)                        AS n_playlists,
               (SELECT COUNT(*) FROM playlist_tracks)                  AS n_track_occurrences,
               (SELECT COUNT(*) FROM tracks)                           AS n_distinct_tracks,
               (SELECT COUNT(DISTINCT artist_uri) FROM tracks)         AS n_distinct_artists,
               (SELECT COUNT(DISTINCT album_uri) FROM tracks)          AS n_distinct_albums
    """).df()


def top_tracks(k: int = 20):
    return duckdb_con().sql(f"""
        SELECT track_name, artist_name, n_playlists FROM tracks
        ORDER BY n_playlists DESC LIMIT {k}""").df()

# TODO (Person 2): top artists, playlist length distribution, popular titles,
# long tail / Zipf law, collaborative vs not, modified_at over time, followers...
