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
