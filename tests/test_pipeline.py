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
