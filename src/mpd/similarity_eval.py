"""Reproducible checks and MinHash/LSH benchmark for Task 3."""
from __future__ import annotations

from itertools import combinations
import random
import time

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

from . import config
from .track_similarity import (
    DEFAULT_MIN_SUPPORT,
    MAX_NONIDENTICAL_SCORE,
    _connection,
    _index_paths,
    _sql_path,
    build_similarity_index,
)


def _jaccard(left: set[int], right: set[int]) -> float:
    union = len(left | right)
    if not union:
        return 0.0
    return min(len(left & right) / union, MAX_NONIDENTICAL_SCORE)


def _sample_tracks(min_support: int, sample_size: int, seed: int) -> pd.DataFrame:
    _, support, _ = _index_paths(min_support)
    if not config.TRACKS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {config.TRACKS_FILE}; run the Task 1 pipeline first."
        )
    connection = _connection(min_support)
    return connection.execute(
        f"""
        SELECT s.track_uri, t.artist_uri
        FROM read_parquet('{_sql_path(support)}') s
        INNER JOIN read_parquet('{_sql_path(config.TRACKS_FILE)}') t
            USING (track_uri)
        ORDER BY hash(s.track_uri || ':{seed}')
        LIMIT ?
        """,
        [sample_size],
    ).df()


def _sample_memberships(track_uris: list[str], min_support: int) -> dict[str, set[int]]:
    if not track_uris:
        return {}
    connection = _connection(min_support)
    chosen = pd.DataFrame({"track_uri": track_uris})
    connection.register("_task3_sample_tracks", chosen)
    try:
        rows = connection.execute(
            """
            SELECT p.track_uri, LIST(p.pid ORDER BY p.pid) AS pids
            FROM track_postings p
            INNER JOIN _task3_sample_tracks s USING (track_uri)
            GROUP BY p.track_uri
            """
        ).fetchall()
    finally:
        connection.unregister("_task3_sample_tracks")
    return {uri: set(pids) for uri, pids in rows}


def _pair_samples(tracks: pd.DataFrame, seed: int,
                  max_pairs: int = 500) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    rng = random.Random(seed)
    # Use distinct URI pairs and a fixed seed so the artist sanity check is repeatable.
    artist_groups = tracks.dropna(subset=["artist_uri"]).groupby("artist_uri")["track_uri"]
    same_artist_candidates = [
        tuple(sorted(pair))
        for _, group in artist_groups
        for pair in combinations(sorted(group.tolist()), 2)
    ]
    same_artist_candidates = list(dict.fromkeys(same_artist_candidates))
    same_artist_pairs = rng.sample(
        same_artist_candidates, min(max_pairs, len(same_artist_candidates))
    )

    uris = tracks["track_uri"].tolist()
    target_random_pairs = min(max_pairs, len(uris) * (len(uris) - 1) // 2)
    random_pairs: set[tuple[str, str]] = set()
    while len(random_pairs) < target_random_pairs:
        left, right = rng.sample(uris, 2)
        random_pairs.add(tuple(sorted((left, right))))
    return same_artist_pairs, sorted(random_pairs)


def same_artist_vs_random(min_support: int = DEFAULT_MIN_SUPPORT,
                          sample_size: int = 500, seed: int = 42) -> dict:
    """Compare exact Jaccard averages for same-artist and random track pairs."""
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2")
    build_similarity_index(min_support)
    tracks = _sample_tracks(min_support, sample_size, seed)
    if len(tracks) < 2:
        raise ValueError(
            f"Only {len(tracks)} tracks meet min_support={min_support}; "
            "at least two are required."
        )

    same_pairs, random_pairs = _pair_samples(tracks, seed)
    selected_uris = tracks["track_uri"].tolist()
    memberships = _sample_memberships(selected_uris, min_support)
    same_scores = [_jaccard(memberships[a], memberships[b]) for a, b in same_pairs]
    random_scores = [_jaccard(memberships[a], memberships[b]) for a, b in random_pairs]

    same_mean = float(np.mean(same_scores)) if same_scores else None
    random_mean = float(np.mean(random_scores)) if random_scores else None
    return {
        "min_support": min_support,
        "sample_tracks": len(tracks),
        "same_artist_pairs": len(same_pairs),
        "random_pairs": len(random_pairs),
        "same_artist_mean_jaccard": same_mean,
        "random_pair_mean_jaccard": random_mean,
        "same_artist_higher": (
            same_mean > random_mean
            if same_mean is not None and random_mean is not None
            else None
        ),
    }


def minhash_lsh_benchmark(min_support: int = DEFAULT_MIN_SUPPORT,
                          sample_size: int = 500,
                          num_hashes: tuple[int, ...] = (32, 64, 128, 256),
                          seed: int = 42,
                          lsh_threshold: float = 0.05) -> pd.DataFrame:
    """Compare exact all-pairs Jaccard with MinHash/LSH on one fixed subset.

    Error is measured over every pair in the subset. LSH speed includes
    signature creation, index construction, and querying; recall@10 measures
    whether LSH retrieves each track's exact top-10 positive-similarity peers.
    """
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2")
    if not num_hashes or any(value < 1 for value in num_hashes):
        raise ValueError("num_hashes must contain positive integers")
    if not 0.0 < lsh_threshold < 1.0:
        raise ValueError("lsh_threshold must be between 0 and 1")

    build_similarity_index(min_support)
    tracks = _sample_tracks(min_support, sample_size, seed)
    if len(tracks) < 2:
        raise ValueError(
            f"Only {len(tracks)} tracks meet min_support={min_support}; "
            "at least two are required."
        )

    uris = tracks["track_uri"].tolist()
    memberships = _sample_memberships(uris, min_support)
    exact_scores: dict[tuple[str, str], float] = {}
    exact_neighbors: dict[str, list[tuple[str, float]]] = {uri: [] for uri in uris}
    exact_started = time.perf_counter()
    for left, right in combinations(uris, 2):
        score = _jaccard(memberships[left], memberships[right])
        pair = tuple(sorted((left, right)))
        exact_scores[pair] = score
        if score > 0.0:
            exact_neighbors[left].append((right, score))
            exact_neighbors[right].append((left, score))
    exact_seconds = time.perf_counter() - exact_started
    positive_pairs = {pair for pair, score in exact_scores.items() if score > 0.0}

    rows = []
    for num_perm in num_hashes:
        started = time.perf_counter()
        # Recompute signatures for the same selected tracks at each precision.
        signatures = {}
        for uri in uris:
            signature = MinHash(num_perm=num_perm, seed=seed)
            for pid in memberships[uri]:
                signature.update(str(pid).encode("utf-8"))
            signatures[uri] = signature

        lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
        for uri, signature in signatures.items():
            lsh.insert(uri, signature)

        neighbors: dict[str, set[str]] = {}
        candidate_pairs: set[tuple[str, str]] = set()
        for uri, signature in signatures.items():
            found = set(lsh.query(signature))
            found.discard(uri)
            neighbors[uri] = found
            candidate_pairs.update(tuple(sorted((uri, other))) for other in found)
        lsh_seconds = time.perf_counter() - started

        errors = {
            pair: abs(exact - signatures[pair[0]].jaccard(signatures[pair[1]]))
            for pair, exact in exact_scores.items()
        }
        candidate_positive = candidate_pairs & positive_pairs
        recalls = []
        for uri in uris:
            exact_top = sorted(
                exact_neighbors[uri], key=lambda item: (-item[1], item[0])
            )[:10]
            if not exact_top:
                continue
            approximate_neighbors = sorted(
                neighbors[uri],
                key=lambda other: (-signatures[uri].jaccard(signatures[other]), other),
            )[:10]
            recalls.append(
                len({other for other, _ in exact_top} & set(approximate_neighbors))
                / len(exact_top)
            )

        rows.append({
            "num_hashes": num_perm,
            "sample_tracks": len(uris),
            "exact_pairs": len(exact_scores),
            "exact_all_pairs_seconds": exact_seconds,
            "minhash_lsh_seconds": lsh_seconds,
            "speedup": exact_seconds / lsh_seconds if lsh_seconds else float("inf"),
            "mean_absolute_error": float(np.mean(list(errors.values()))) if errors else 0.0,
            "positive_pair_mean_absolute_error": (
                float(np.mean([errors[pair] for pair in positive_pairs]))
                if positive_pairs else 0.0
            ),
            "lsh_candidate_pairs": len(candidate_pairs),
            "positive_pair_recall": (
                len(candidate_positive) / len(positive_pairs) if positive_pairs else 0.0
            ),
            "top_10_recall": float(np.mean(recalls)) if recalls else 0.0,
        })
    return pd.DataFrame(rows)


def evaluate_track_similarity(min_support: int = DEFAULT_MIN_SUPPORT,
                              sample_size: int = 500,
                              num_hashes: tuple[int, ...] = (32, 64, 128, 256),
                              seed: int = 42,
                              lsh_threshold: float = 0.05) -> tuple[dict, pd.DataFrame]:
    """Run the same-artist check and MinHash/LSH benchmark."""
    artist_check = same_artist_vs_random(min_support, sample_size, seed)
    benchmark = minhash_lsh_benchmark(
        min_support=min_support,
        sample_size=sample_size,
        num_hashes=num_hashes,
        seed=seed,
        lsh_threshold=lsh_threshold,
    )
    return artist_check, benchmark
