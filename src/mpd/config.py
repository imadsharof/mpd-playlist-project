"""Central configuration: every path used by the project lives here.

All notebooks and scripts import from this module, so nobody hard-codes
paths like "/Users/<name>/..." (which would break for the 5 other people).
"""
from pathlib import Path
import os

# Project root = two levels above this file (src/mpd/config.py -> project root)
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("MPD_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"            # mpd.slice.*.json files (NOT in git)
PROCESSED_DIR = DATA_DIR / "processed"  # Parquet + sparse matrices (NOT in git)
SAMPLE_DIR = DATA_DIR / "sample"      # tiny synthetic slice used by tests (in git)

# Processed layout
PLAYLISTS_DIR = PROCESSED_DIR / "playlists"          # one parquet per slice
PLAYLIST_TRACKS_DIR = PROCESSED_DIR / "playlist_tracks"
TRACKS_RAW_DIR = PROCESSED_DIR / "tracks_per_slice"  # tracks seen in each slice (with duplicates)
TRACKS_FILE = PROCESSED_DIR / "tracks.parquet"       # deduplicated track catalogue
MATRIX_FILE = PROCESSED_DIR / "playlist_track_matrix.npz"  # sparse CSR (playlists x tracks)
TRACK_INDEX_FILE = PROCESSED_DIR / "track_index.parquet"   # track_uri <-> column index
PLAYLIST_INDEX_FILE = PROCESSED_DIR / "playlist_index.parquet"  # pid <-> row index

REPORT_FIGURES = ROOT / "report" / "figures"

# Each MPD slice contains exactly 1000 playlists; the full dataset has 1000 slices.
PLAYLISTS_PER_SLICE = 1000
TOTAL_SLICES = 1000
