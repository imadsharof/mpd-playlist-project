"""Task 1 entry point. Examples (from the project root, venv activated):
    python scripts/run_pipeline.py --n-slices 10            # quick test
    python scripts/run_pipeline.py --n-slices 100 --workers 6
    python scripts/run_pipeline.py --raw-dir data/sample      # synthetic data, no download
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mpd.ingest import main  # noqa: E402

if __name__ == "__main__":
    main()
