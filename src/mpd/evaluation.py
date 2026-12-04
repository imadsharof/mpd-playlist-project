"""Evaluation of Task 5, same metrics as the official RecSys Challenge 2018.  OWNER: Person 6

Protocol: hold out some playlists (test set), keep only their first n tracks
(n in {0, 1, 5, 10, 25, 100}) + name as input, hide the rest, and measure how
well recommend() retrieves the hidden tracks.
"""
from __future__ import annotations

import numpy as np


def r_precision(recommended: list[str], hidden: set[str]) -> float:
    """|relevant in the first |hidden| recommendations| / |hidden|"""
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
    """Recommended Songs Clicks: number of 'pages' of 10 tracks before the first hit (max 51)."""
    for i, t in enumerate(recommended):
        if t in hidden:
            return i // 10
    return 51

# TODO (Person 6): train/test split by pid (test playlists must NOT be in the
# matrix used to compute similarities!), evaluation loop, results table.
