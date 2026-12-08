"""Run the Task 3 artist check and MinHash/LSH benchmark."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpd import config  # noqa: E402
from mpd.similarity_eval import evaluate_track_similarity  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--num-hashes", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lsh-threshold", type=float, default=0.05)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.PROCESSED_DIR / "similarity_evaluation",
    )
    args = parser.parse_args()

    artist_check, benchmark = evaluate_track_similarity(
        min_support=args.min_support,
        sample_size=args.sample_size,
        num_hashes=tuple(args.num_hashes),
        seed=args.seed,
        lsh_threshold=args.lsh_threshold,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Persist both checks so report figures/tables can cite the exact run.
    benchmark_path = args.output_dir / "minhash_benchmark.csv"
    summary_path = args.output_dir / "artist_check.json"
    benchmark.to_csv(benchmark_path, index=False)
    summary_path.write_text(json.dumps(artist_check, indent=2), encoding="utf-8")

    print("Same-artist vs random-pair check")
    print(json.dumps(artist_check, indent=2))
    print("\nMinHash/LSH benchmark")
    print(benchmark.to_string(index=False))
    print(f"\nSaved: {benchmark_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
