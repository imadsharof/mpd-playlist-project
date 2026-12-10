"""Task 4 - Similarity between two playlists, score in [0, 1].  OWNER: Person 4

Version 1 (working baseline, to be discussed / improved in notebook 04):

    Two playlists are similar if they share many tracks.

    T(p) = set of tracks of playlist p
    Jaccard(p, q) = |T(p) ∩ T(q)| / |T(p) ∪ T(q)|          in [0, 1]
    Cosine(p, q)  = |T(p) ∩ T(q)| / sqrt(|T(p)| * |T(q)|)

    Variant "artist": same formulas on the SETS OF ARTISTS -> two playlists with
    different songs of the same artists are still similar.

CONTRACT (used by Task 5):
    playlist_similarity(pid_a, pid_b, method="jaccard", level="track") -> float in [0, 1]
    most_similar_playlists(pid, k=10, method="jaccard") -> DataFrame
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import load_playlist_tracks, load_playlists, load_tracks
from .matrix import load_matrix

_DATA: dict = {}


def _data() -> dict:
    if "X" not in _DATA:
        X, _, playlist_index = load_matrix()
        _DATA["X"] = X
        _DATA["Xc"] = X.tocsc()
        _DATA["pid2row"] = dict(zip(playlist_index["pid"], playlist_index["row"]))
        _DATA["row2pid"] = playlist_index["pid"].to_numpy()
        _DATA["size"] = np.diff(X.indptr)          # number of tracks of each playlist
    return _DATA


def _artist_sets() -> dict:
    """pid -> set of artist_uri (computed once, lazily)."""
    if "artists" not in _DATA:
        pt = load_playlist_tracks(columns=["pid", "track_uri"])
        tr = load_tracks(columns=["track_uri", "artist_uri"])
        merged = pt.merge(tr, on="track_uri")
        _DATA["artists"] = merged.groupby("pid")["artist_uri"].agg(set).to_dict()
    return _DATA["artists"]

def _title_sets() -> dict:
    """Return the set of title words for each playlist."""
    if "titles" not in _DATA:
        titles = load_playlists(columns=["pid", "name_norm"])
        title_sets = {}

        for pid, name in zip(titles["pid"], titles["name_norm"].fillna("")):
            title_sets[pid] = set(name.split())

        _DATA["titles"] = title_sets

    return _DATA["titles"]


def tracks_of(pid: int) -> set:
    d = _data()
    row = d["pid2row"].get(pid)
    return set() if row is None else set(d["X"][row].indices)


def _score(a: set, b: set, method: str) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if method == "jaccard":
        return inter / len(a | b)
    if method == "cosine":
        return inter / np.sqrt(len(a) * len(b))
    raise ValueError(f"unknown method {method}")


def playlist_similarity(pid_a: int, pid_b: int, method: str = "jaccard",
                        level: str = "track") -> float:
    if pid_a == pid_b:
        return 1.0
    if level == "track":
        return _score(tracks_of(pid_a), tracks_of(pid_b), method)
    if level == "artist":
        arts = _artist_sets()
        return _score(arts.get(pid_a, set()), arts.get(pid_b, set()), method)
    if level == "title":
        titles = _title_sets()
        return _score(titles.get(pid_a, set()), titles.get(pid_b, set()), method)
    raise ValueError(f"unknown level {level}")


def similarity_vector_from_tracks(track_cols, method: str = "jaccard") -> np.ndarray:
    """Similarity between a SET of tracks (column numbers) and ALL playlists.
    Used for a real playlist and for a new, partial playlist (Task 5)."""
    d = _data()
    track_cols = np.asarray(list(track_cols), dtype=int)
    if len(track_cols) == 0:
        return np.zeros(d["X"].shape[0])
    shared = np.asarray(d["Xc"][:, track_cols].sum(axis=1)).ravel()  # |T(p) ∩ seeds|
    n, size = len(track_cols), d["size"]
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "jaccard":
            sim = shared / (n + size - shared)
        elif method == "cosine":
            sim = shared / np.sqrt(n * size)
        else:
            raise ValueError(f"unknown method {method}")
    return np.nan_to_num(sim)


def most_similar_playlists(pid: int, k: int = 10, method: str = "jaccard") -> pd.DataFrame:
    d = _data()
    row = d["pid2row"][pid]
    sim = similarity_vector_from_tracks(d["X"][row].indices, method)
    sim[row] = -1                                    # exclude the playlist itself
    top = np.argsort(-sim)[:k]
    res = pd.DataFrame({"pid": d["row2pid"][top], "score": sim[top]})
    names = load_playlists(columns=["pid", "name", "num_tracks"])
    return res.merge(names, on="pid", how="left")

def combined_similarity(track_score,artist_score,title_score,weights):
    w1, w2, w3 = weights
    return w1 * track_score+ w2 * artist_score + w3 * title_score

def weighted_playlist_similarity(pid_a, pid_b, method="jaccard", weights=(0.5, 0.4, 0.1)):
    """Compute weighted similarity using tracks, artists and titles."""
    if len(weights) != 3 or min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError("Weights must be non-negative and sum to 1")

    track_score = playlist_similarity(pid_a, pid_b, method, "track")
    artist_score = playlist_similarity(pid_a, pid_b, method, "artist")
    title_score = playlist_similarity(pid_a, pid_b, method, "title")

    return combined_similarity(track_score, artist_score, title_score, weights) / sum(weights)
