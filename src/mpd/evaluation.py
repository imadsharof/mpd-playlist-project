"""Evaluation of Task 5, same metrics as the official RecSys Challenge 2018.  OWNER: Person 6

Protocol (what we do to know if a recommender is good):
  1. Put some playlists aside: the TEST set. Build the model ONLY on the other ones
     (TRAIN set). Otherwise the model has "seen the answer" (data leakage).
  2. For each test playlist: give the model its name + its first n tracks (seeds),
     hide the other tracks.
  3. Compare the k recommended tracks with the hidden ones using 3 metrics:
       R-precision : fraction of hidden tracks found in the first |hidden| recommendations
       NDCG        : like precision but hits ranked higher count more (in [0, 1])
       clicks      : how many "pages" of 10 tracks the user scrolls before the first
                     correct track (0 = best, 51 = nothing found)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .continuation import ContinuationModel
from .io import load_playlist_tracks, load_playlists
from .matrix import load_matrix


def r_precision(recommended: list[str], hidden: set[str]) -> float:
    if not hidden:
        return 0.0
    top = recommended[: len(hidden)]
    return len(set(top) & hidden) / len(hidden)


def ndcg(recommended: list[str], hidden: set[str], k: int = 500) -> float:
    rel = np.array([1.0 if t in hidden else 0.0 for t in recommended[:k]])
    if rel.sum() == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(rel) + 2))
    dcg = float((rel * discounts).sum())
    idcg = float(discounts[: min(len(hidden), k)].sum())
    return dcg / idcg


def clicks(recommended: list[str], hidden: set[str]) -> int:
    for i, t in enumerate(recommended):
        if t in hidden:
            return i // 10
    return 51


def train_test_split(n_test: int = 300, min_tracks: int = 30, seed: int = 42):
    """Return (model built on train playlists only, test DataFrame).
    test has one row per test playlist: pid, name, tracks (list ordered by position)."""
    X, track_index, playlist_index = load_matrix()
    pls = load_playlists(columns=["pid", "name", "name_norm", "num_tracks"])
    candidates = pls.loc[pls["num_tracks"] >= min_tracks, "pid"]
    test_pids = set(candidates.sample(min(n_test, len(candidates)), random_state=seed))

    is_train = ~playlist_index["pid"].isin(test_pids).to_numpy()
    names = playlist_index.merge(pls[["pid", "name_norm"]], on="pid")["name_norm"].to_numpy()
    model = ContinuationModel(X[is_train], track_index["track_uri"].to_numpy(), names[is_train])

    pt = load_playlist_tracks()
    pt = pt[pt["pid"].isin(test_pids)].sort_values(["pid", "pos"])
    test = (pt.groupby("pid")["track_uri"].agg(list).rename("tracks").reset_index()
              .merge(pls[["pid", "name"]], on="pid"))
    return model, test


def evaluate(model: ContinuationModel, test: pd.DataFrame, n_seeds: int, method: str,
             k: int = 500, use_name: bool = True) -> dict:
    rows = []
    for _, pl in test.iterrows():
        seeds, hidden = pl["tracks"][:n_seeds], set(pl["tracks"][n_seeds:])
        recs = model.recommend(seeds, pl["name"] if use_name else None, k=k, method=method)
        rows.append((r_precision(recs, hidden), ndcg(recs, hidden, k), clicks(recs, hidden)))
    r = np.array(rows)
    return {"method": method, "n_seeds": n_seeds, "R-precision": r[:, 0].mean(),
            "NDCG": r[:, 1].mean(), "clicks": r[:, 2].mean()}
