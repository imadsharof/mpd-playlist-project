"""Task 5 - Playlist continuation.  OWNER: Person 5 (methods) + Person 6 (evaluation)

Given a playlist name and a few "seed" tracks, recommend k other tracks.

Version 1 = 4 simple methods, all built on the playlist x track matrix X:

1. "popular"  : the k most popular tracks (ignores the input). The baseline to beat.
2. "item"     : item-based collaborative filtering. A candidate track gets the sum of
                its co-occurrence similarity (Task 3 idea) with every seed track.
3. "knn"      : user-based collaborative filtering. Find the playlists most similar
                to the seeds (Task 4 idea), recommend the tracks they contain,
                weighted by their similarity.
4. "name"     : cold start (no seed): popular tracks among playlists with the same
                normalised name (e.g. all playlists called "workout").

Version 2 (method="v2"), the improvements tested in notebook 05 (step 6):
- knn with 200 neighbours instead of 100;
- a shared RARE track counts more than a shared hit (IDF weight, like in text search);
- neighbours with the same title as the new playlist get a bonus;
- cold start: also use playlists with SIMILAR titles (words in common), not only the
  exact same title.

The class takes the matrix as input, so the evaluation (Person 6) can build a model
on TRAINING playlists only (no data leakage).

CONTRACT:
    model = ContinuationModel.from_processed()
    model.recommend(seed_track_uris, name=None, k=500, method="knn") -> list[str]
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .ingest import normalize_name
from .io import load_playlists
from .matrix import load_matrix


class ContinuationModel:
    def __init__(self, X: sp.csr_matrix, track_uris: np.ndarray, playlist_names: np.ndarray):
        self.X = X.tocsr()                       # rows = playlists, cols = tracks
        self.Xc = self.X.tocsc()
        self.track_uris = np.asarray(track_uris)
        self.uri2col = {u: i for i, u in enumerate(self.track_uris)}
        self.names = np.asarray(playlist_names)   # name_norm of each row
        self.pop = np.asarray(self.X.sum(axis=0)).ravel()
        self.size = np.diff(self.X.indptr)
        # IDF weight of each track: high for rare tracks, low for very popular tracks
        self.idf = np.log(self.X.shape[0] / (1.0 + self.pop))
        self._word_index = None                   # built the first time it is needed

    # ------------------------------------------------------------------ build
    @classmethod
    def from_processed(cls) -> "ContinuationModel":
        X, track_index, playlist_index = load_matrix()
        names = playlist_index.merge(load_playlists(columns=["pid", "name_norm"]), on="pid")
        return cls(X, track_index["track_uri"].to_numpy(), names["name_norm"].to_numpy())

    # ---------------------------------------------------------------- methods
    def _scores_popular(self, seeds):
        return self.pop.astype(float)

    def _scores_item(self, seeds):
        scores = np.zeros(self.X.shape[1])
        for c in seeds:
            rows = self.Xc[:, c].indices                       # playlists containing seed c
            co = np.asarray(self.X[rows].sum(axis=0)).ravel()  # co-occurrence with all tracks
            with np.errstate(divide="ignore", invalid="ignore"):
                scores += np.nan_to_num(co / (len(rows) + self.pop - co))  # Jaccard
        return scores

    def _scores_knn(self, seeds, n_neighbors: int = 100):
        shared = np.asarray(self.Xc[:, seeds].sum(axis=1)).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.nan_to_num(shared / np.sqrt(len(seeds) * self.size))  # cosine
        neigh = np.argsort(-sim)[:n_neighbors]
        neigh = neigh[sim[neigh] > 0]
        # weighted sum of the neighbours' rows = sim-weighted votes for each track
        return np.asarray(self.X[neigh].T @ sim[neigh]).ravel()

    def _scores_name(self, name):
        rows = np.where(self.names == normalize_name(name or ""))[0]
        if len(rows) == 0:
            return self.pop.astype(float)
        return np.asarray(self.X[rows].sum(axis=0)).ravel()

    # ------------------------------------------------------- version 2 methods
    def _scores_knn_v2(self, seeds, name, n_neighbors: int = 200, title_bonus: float = 1.0):
        # 1) similarity of every playlist with the seeds: shared tracks weighted by IDF
        weighted_shared = np.asarray(self.Xc[:, seeds].multiply(self.idf[seeds]).sum(axis=1)).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.nan_to_num(weighted_shared / np.sqrt(self.size))
        # 2) bonus for the playlists that have the same title
        same_title = self.names == normalize_name(name or "")
        sim = sim * (1 + title_bonus * same_title)
        # 3) keep the best neighbours and let them vote for their tracks
        neigh = np.argsort(-sim)[:n_neighbors]
        neigh = neigh[sim[neigh] > 0]
        return np.asarray(self.X[neigh].T @ sim[neigh]).ravel()

    def _build_word_index(self):
        """word -> list of rows (playlists) whose title contains this word."""
        index = {}
        for row, title in enumerate(self.names):
            for word in set(str(title).split()):
                index.setdefault(word, []).append(row)
        self._word_index = index

    def _scores_name_v2(self, name, min_exact: int = 20):
        query = normalize_name(name or "")
        exact_rows = np.where(self.names == query)[0]
        if len(exact_rows) >= min_exact:                 # enough playlists with this exact title
            return np.asarray(self.X[exact_rows].sum(axis=0)).ravel()
        if self._word_index is None:
            self._build_word_index()
        query_words = set(query.split())
        candidate_rows = set()
        for word in query_words:
            candidate_rows.update(self._word_index.get(word, []))
        if not candidate_rows:
            return self.pop.astype(float)
        rows = np.array(sorted(candidate_rows))
        weights = []
        for row in rows:                                  # Jaccard similarity between the titles
            words = set(str(self.names[row]).split())
            weights.append(len(query_words & words) / len(query_words | words))
        weights = np.array(weights)
        weights[np.isin(rows, exact_rows)] = 1.0
        return np.asarray(self.X[rows].T @ weights).ravel()

    # ------------------------------------------------------------- public API
    def recommend(self, seed_track_uris, name: str | None = None, k: int = 500,
                  method: str = "knn") -> list[str]:
        seeds = [self.uri2col[u] for u in seed_track_uris if u in self.uri2col]
        if not seeds and method == "v2":           # cold start, version 2
            scores = self._scores_name_v2(name)
        elif not seeds:                            # cold start: only the name is known
            scores = self._scores_name(name)
        elif method == "v2":
            scores = self._scores_knn_v2(seeds, name)
        elif method == "popular":
            scores = self._scores_popular(seeds)
        elif method == "item":
            scores = self._scores_item(seeds)
        elif method == "knn":
            scores = self._scores_knn(seeds)
        else:
            raise ValueError(f"unknown method {method}")
        # tie-break / fill with popularity, never recommend a seed
        scores = scores + 1e-9 * self.pop
        scores[seeds] = -np.inf
        top = np.argsort(-scores)[:k]
        return list(self.track_uris[top])


def show(uris: list[str], tracks: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Pretty display: track and artist names of a list of URIs."""
    return (pd.DataFrame({"track_uri": uris[:n]})
              .merge(tracks[["track_uri", "track_name", "artist_name"]], on="track_uri", how="left"))
