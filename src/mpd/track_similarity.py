"""Task 3 - Similarity between two tracks, score in [0, 1].  OWNER: Person 3

Version 1 (working baseline, to be discussed / improved in notebook 03):

    Two tracks are similar if they often appear in the SAME playlists.

    P(a) = set of playlists that contain track a
    Jaccard(a, b) = |P(a) ∩ P(b)| / |P(a) ∪ P(b)|          in [0, 1]
    Cosine(a, b)  = |P(a) ∩ P(b)| / sqrt(|P(a)| * |P(b)|)    in [0, 1]

    = 1 if both tracks are always together (or a == b), 0 if never together.

CONTRACT (used by Task 5, do not change the signatures without telling the team):
    track_similarity(uri_a, uri_b, method="jaccard") -> float in [0, 1]
    most_similar_tracks(uri, k=10, method="jaccard") -> DataFrame
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import load_tracks
from .matrix import load_matrix

_DATA: dict = {}


def _data() -> dict:
    """Load the playlist x track matrix once and keep it in memory (cache)."""
    if "X" not in _DATA:
        X, track_index, _ = load_matrix()
        _DATA["X"] = X                       # rows = playlists (CSR: fast row access)
        _DATA["Xc"] = X.tocsc()              # same matrix, fast COLUMN access (= tracks)
        _DATA["uri2col"] = dict(zip(track_index["track_uri"], track_index["col"]))
        _DATA["col2uri"] = track_index["track_uri"].to_numpy()
        _DATA["pop"] = np.asarray(X.sum(axis=0)).ravel()   # |P(t)| for every track
    return _DATA


def playlists_of(uri: str) -> np.ndarray:
    """Row numbers of the playlists that contain this track (= the set P(t))."""
    d = _data()
    col = d["uri2col"].get(uri)
    return np.array([], dtype=int) if col is None else d["Xc"][:, col].indices


def track_similarity(uri_a: str, uri_b: str, method: str = "jaccard") -> float:
    if uri_a == uri_b:
        return 1.0
    pa, pb = set(playlists_of(uri_a)), set(playlists_of(uri_b))
    if not pa or not pb:
        return 0.0
    inter = len(pa & pb)
    if method == "jaccard":
        return inter / len(pa | pb)
    if method == "cosine":
        return inter / np.sqrt(len(pa) * len(pb))
    raise ValueError(f"unknown method {method}")


def similarity_vector(uri: str, method: str = "jaccard") -> np.ndarray:
    """Similarity between `uri` and ALL tracks at once (vectorised, fast).
    co[j] = number of playlists containing both uri and track j."""
    d = _data()
    rows = playlists_of(uri)
    if len(rows) == 0:
        return np.zeros(d["X"].shape[1])
    co = np.asarray(d["X"][rows].sum(axis=0)).ravel()
    pop, pa = d["pop"], len(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "jaccard":
            sim = co / (pa + pop - co)
        elif method == "cosine":
            sim = co / np.sqrt(pa * pop)
        else:
            raise ValueError(f"unknown method {method}")
    return np.nan_to_num(sim)


def most_similar_tracks(uri: str, k: int = 10, method: str = "jaccard") -> pd.DataFrame:
    d = _data()
    sim = similarity_vector(uri, method)
    col = d["uri2col"].get(uri)
    if col is not None:
        sim[col] = -1                                   # exclude the track itself
    top = np.argsort(-sim)[:k]
    res = pd.DataFrame({"track_uri": d["col2uri"][top], "score": sim[top]})
    names = load_tracks(columns=["track_uri", "track_name", "artist_name", "n_playlists"])
    return res.merge(names, on="track_uri", how="left")
