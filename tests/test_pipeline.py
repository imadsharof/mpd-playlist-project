"""End-to-end test of Task 1 on synthetic data (no download needed).
Run:  pytest -q
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_end_to_end(tmp_path):
    env = dict(os.environ, MPD_DATA_DIR=str(tmp_path), PYTHONPATH=str(ROOT / "src"))
    raw = tmp_path / "raw"
    subprocess.run([sys.executable, ROOT / "scripts" / "make_sample.py", "--n-slices", "2",
                    "--out", raw], check=True, env=env)
    subprocess.run([sys.executable, ROOT / "scripts" / "run_pipeline.py", "--workers", "2",
                    "--raw-dir", raw], check=True, env=env)

    import pandas as pd
    import scipy.sparse as sp

    proc = tmp_path / "processed"
    pl = pd.concat(pd.read_parquet(f) for f in (proc / "playlists").glob("*.parquet"))
    pt = pd.concat(pd.read_parquet(f) for f in (proc / "playlist_tracks").glob("*.parquet"))
    tracks = pd.read_parquet(proc / "tracks.parquet")
    X = sp.load_npz(proc / "playlist_track_matrix.npz")

    assert len(pl) == 2000 and pl["pid"].is_unique
    assert (pl.set_index("pid")["num_tracks"].sort_index() == pt.groupby("pid").size().sort_index()).all()
    assert tracks["track_uri"].is_unique
    assert X.shape == (2000, len(tracks)) and X.nnz == len(pt)

    # idempotence: a 2nd run skips the slices
    out = subprocess.run([sys.executable, ROOT / "scripts" / "run_pipeline.py", "--raw-dir", raw,
                          "--no-matrix"], check=True, env=env, capture_output=True, text=True)
    assert "skipped 2" in out.stdout


def test_tasks_3_4_5_v1(tmp_path):
    """The v1 functions of Tasks 3-5 return scores in [0, 1] and valid recommendations."""
    env = dict(os.environ, MPD_DATA_DIR=str(tmp_path), PYTHONPATH=str(ROOT / "src"))
    raw = tmp_path / "raw"
    subprocess.run([sys.executable, ROOT / "scripts" / "make_sample.py", "--n-slices", "2",
                    "--out", raw], check=True, env=env)
    subprocess.run([sys.executable, ROOT / "scripts" / "run_pipeline.py", "--workers", "1",
                    "--raw-dir", raw], check=True, env=env)
    code = """
from mpd.track_similarity import track_similarity, most_similar_tracks
from mpd.playlist_similarity import playlist_similarity, most_similar_playlists
from mpd.evaluation import train_test_split, evaluate
a, b = 'spotify:track:T000000', 'spotify:track:T000001'
assert track_similarity(a, a) == 1.0 and 0 <= track_similarity(a, b) <= 1
assert most_similar_tracks(a, 5)['score'].between(0, 1).all()
assert playlist_similarity(0, 0) == 1.0 and 0 <= playlist_similarity(0, 1, level='artist') <= 1
assert len(most_similar_playlists(0, 5)) == 5
model, test = train_test_split(n_test=20)
seeds = test.tracks.iloc[0][:5]
recs = model.recommend(seeds, k=50)
assert len(recs) == 50 and not set(recs) & set(seeds)
r = evaluate(model, test, 5, 'knn')
assert 0 <= r['R-precision'] <= 1
print('OK')
"""
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert "OK" in out.stdout, out.stderr


# Task 3 regression coverage: support filtering, pair scores, top-k, and LSH metrics.
def test_track_similarity_support_and_minhash(tmp_path, monkeypatch):
    import pandas as pd

    from mpd import config
    from mpd.similarity_eval import evaluate_track_similarity
    from mpd.track_similarity import (
        _close_connections,
        build_similarity_index,
        most_similar_tracks,
        similarity_vector,
        track_similarity,
    )

    processed = tmp_path / "processed"
    playlist_tracks = processed / "playlist_tracks"
    playlist_tracks.mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    monkeypatch.setattr(config, "PLAYLIST_TRACKS_DIR", playlist_tracks)
    monkeypatch.setattr(config, "TRACKS_FILE", processed / "tracks.parquet")
    monkeypatch.setattr(config, "TRACK_INDEX_FILE", processed / "track_index.parquet")

    memberships = {
        "a1": [1, 2, 3, 4, 5, 6],
        "a2": [1, 2, 3, 4, 5, 6],
        "b1": [7, 8, 9, 10, 11, 12],
        "b2": [7, 8, 9, 10, 11, 12],
        "c1": [1, 7, 13, 14, 15, 16],
        "c2": [17, 18, 19, 20, 21, 22],
        "rare": [1],
    }
    rows = [
        {"pid": pid, "track_uri": uri, "pos": position}
        for uri, pids in memberships.items()
        for position, pid in enumerate(pids)
    ]
    pd.DataFrame(rows).to_parquet(playlist_tracks / "part-test.parquet", index=False)
    tracks = pd.DataFrame([
        {
            "track_uri": uri,
            "track_name": uri,
            "artist_uri": f"artist-{uri[0]}",
            "artist_name": f"Artist {uri[0]}",
            "n_playlists": len(pids),
        }
        for uri, pids in memberships.items()
    ])
    tracks.to_parquet(config.TRACKS_FILE, index=False)
    pd.DataFrame([
        {"track_uri": uri, "col": column}
        for column, uri in enumerate(sorted(memberships))
    ]).to_parquet(config.TRACK_INDEX_FILE, index=False)

    try:
        postings = build_similarity_index(min_support=3)
        indexed = pd.read_parquet(postings)
        assert indexed["track_uri"].nunique() == 6
        assert indexed.groupby("track_uri")["pid"].nunique().min() >= 3
        assert track_similarity("a1", "a2", min_support=3) == 0.999
        assert track_similarity("a1", "b1", min_support=3) == 0.0
        assert track_similarity("a1", "rare", min_support=3) == 0.0
        assert track_similarity("rare", "rare", min_support=3) == 1.0
        assert len(most_similar_tracks("a1", k=10, min_support=3)) == 5
        vector = similarity_vector("a1", min_support=3)
        assert vector[sorted(memberships).index("a1")] == 1.0
        assert vector[sorted(memberships).index("a2")] == 0.999

        artist_check, benchmark = evaluate_track_similarity(
            min_support=3,
            sample_size=6,
            num_hashes=(16, 32),
            seed=42,
            lsh_threshold=0.1,
        )
        assert artist_check["same_artist_pairs"] > 0
        assert artist_check["same_artist_mean_jaccard"] > artist_check["random_pair_mean_jaccard"]
        assert benchmark["num_hashes"].tolist() == [16, 32]
        assert benchmark["mean_absolute_error"].between(0, 1).all()
        assert benchmark["positive_pair_mean_absolute_error"].between(0, 1).all()
        assert benchmark["speedup"].gt(0).all()
        assert benchmark["top_10_recall"].between(0, 1).all()
    finally:
        _close_connections()
