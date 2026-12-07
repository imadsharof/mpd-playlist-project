"""Task 2 - Statistics / aggregates.  OWNER: Lucas

Reusable functions; the explanations and plots are in notebooks/02_statistics.ipynb.
All functions use DuckDB SQL (or the Parquet tables loaded by mpd.io), so they also
work on 1000 slices.
"""
import numpy as np
import pandas as pd

from .io import duckdb_con, load_playlists, load_tracks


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
        ORDER BY n_playlists DESC LIMIT {int(k)}""").df()


def top_artists(k: int = 20):
    """The k artists that appear in the most distinct playlists (grouped by artist_uri)."""
    return duckdb_con().sql(f"""
        SELECT t.artist_name, COUNT(DISTINCT pt.pid) AS n_playlists, COUNT(*) AS n_occurrences
        FROM playlist_tracks pt JOIN tracks t USING (track_uri)
        GROUP BY t.artist_uri, t.artist_name ORDER BY n_playlists DESC LIMIT {int(k)}""").df()


def top_playlist_names(k: int = 20):
    """Most frequent (normalised) playlist titles."""
    return duckdb_con().sql(f"""
        SELECT name_norm, COUNT(*) AS n FROM playlists
        GROUP BY name_norm ORDER BY n DESC LIMIT {int(k)}""").df()


def top_artists_for_title(keyword: str, k: int = 10):
    """The k artists in the most playlists whose normalised title contains keyword."""
    kw = keyword.replace("'", "''")
    return duckdb_con().sql(f"""
        SELECT t.artist_name, COUNT(DISTINCT pt.pid) AS n_playlists
        FROM playlists p JOIN playlist_tracks pt USING (pid) JOIN tracks t USING (track_uri)
        WHERE p.name_norm LIKE '%{kw}%'
        GROUP BY t.artist_uri, t.artist_name ORDER BY n_playlists DESC LIMIT {int(k)}""").df()


def long_tail_shares(top_frac: float = 0.01):
    """Long-tail summary of track popularity (n_playlists).

    Returns the share of tracks in a single playlist, the share in at least 10
    playlists, the share of all occurrences held by the top_frac most popular
    tracks, and the log-log slope of the popularity distribution (popularity <= 100).
    """
    tr = load_tracks()
    n = len(tr)
    s = tr.n_playlists.sort_values(ascending=False)
    k = max(1, int(np.ceil(top_frac * n)))
    dist = tr.n_playlists.value_counts().sort_index()
    core = dist[dist.index <= 100]
    slope = float(np.polyfit(np.log10(core.index), np.log10(core.values), 1)[0])
    return {"n_tracks": n,
            "share_single": float((tr.n_playlists == 1).mean()),
            "share_at_least_10": float((tr.n_playlists >= 10).mean()),
            "n_top": k,
            "share_top": float(s.iloc[:k].sum() / s.sum()),
            "max_popularity": int(s.iloc[0]),
            "loglog_slope": slope}


def popularity_reach(ks=(1, 5, 10, 20, 100, 500)):
    """Number and share of playlists containing at least one of the k most popular tracks."""
    con = duckdb_con()
    n_pl = con.sql("SELECT COUNT(*) AS n FROM playlists").df().n.iloc[0]
    rows = []
    for k in ks:
        n = con.sql(f"""
            SELECT COUNT(DISTINCT pid) AS n FROM playlist_tracks
            WHERE track_uri IN (SELECT track_uri FROM tracks
                                ORDER BY n_playlists DESC, track_uri LIMIT {int(k)})""").df().n.iloc[0]
        rows.append({"k": int(k), "n_playlists": int(n), "share": float(n / n_pl)})
    return pd.DataFrame(rows)


TITLE_KINDS = {  # first match wins, in this order
    "empty":     r"^$",
    "genre":     r"\b(?:country|rock|pop|rap|hip ?hop|jazz|classical|edm|metal|indie|latin|r&?b|reggae|house|techno)\b",
    "activity":  r"\b(?:workout|gym|run|running|party|study|sleep|road ?trip|driving|work|dance|cardio|cooking)\b",
    "mood":      r"\b(?:chill|happy|sad|mood|relax|love|vibes|feel|feels|hype|lit)\b",
    "occasion":  r"\b(?:christmas|summer|wedding|holiday|winter|spring|birthday|disney)\b",
    "nostalgia": r"\b(?:oldies|throwback|old school|classics?|[5-9]0s|2000s)\b",
    "year":      r"\b(?:19|20)\d\d\b",
    "religion":  r"\b(?:worship|gospel|praise|jesus|church)\b",
}


def title_kinds(playlists: pd.DataFrame) -> pd.Series:
    """Kind of each playlist title (genre, mood, ...), from keyword rules on name_norm."""
    name = playlists.name_norm.fillna("")
    kind = pd.Series("other", index=playlists.index)
    for k, pat in TITLE_KINDS.items():
        kind[name.str.contains(pat, regex=True) & (kind == "other")] = k
    return kind


def playlists_per_year():
    """Number of playlists per year of last modification, and the collaborative share."""
    pl = load_playlists()
    year = pd.to_datetime(pl.modified_at).dt.year
    collab = pl.collaborative.astype(str).str.lower().isin(["true", "1"])
    return year.value_counts().sort_index(), float(collab.mean())


def track_duration_summary():
    """Track duration in seconds: plain and popularity-weighted mean, median, quartiles."""
    tr = load_tracks()
    d = tr.duration_ms / 1000
    return {"mean": float(d.mean()), "median": float(d.median()),
            "q25": float(d.quantile(0.25)), "q75": float(d.quantile(0.75)),
            "min": float(d.min()), "max": float(d.max()),
            "weighted_mean": float(np.average(d, weights=tr.n_playlists))}


def followers_by_length(n_groups: int = 5):
    """Followers per playlist-length group (quantiles of num_tracks) and Spearman correlation."""
    pl = load_playlists()
    groups = pd.qcut(pl.num_tracks, n_groups, duplicates="drop")
    tab = pl.groupby(groups, observed=True).agg(
        n_playlists=("pid", "size"),
        median_followers=("num_followers", "median"),
        mean_followers=("num_followers", "mean"),
        share_more_than_1=("num_followers", lambda s: (s > 1).mean()),
        share_at_least_5=("num_followers", lambda s: (s >= 5).mean()))
    rho = float(pl.num_followers.corr(pl.num_tracks, method="spearman"))
    return tab, rho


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