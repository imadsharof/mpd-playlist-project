"""Generate small SYNTHETIC slices with the exact MPD JSON format, so that
everyone can test the code before (or without) downloading the real data.
    python scripts/make_sample.py --n-slices 3
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Chill", "workout", "Road Trip", "party!!", "throwback", "rap", "Country",
         "sleep", "summer 2017", "gym", "Study", "rock", "love songs", "disney"]


def make_catalogue(n_tracks=3000, n_artists=300, seed=0):
    rng = random.Random(seed)
    cat = []
    for j in range(n_tracks):
        a = rng.randrange(n_artists)
        cat.append({
            "artist_name": f"Artist {a}", "artist_uri": f"spotify:artist:A{a:05d}",
            "track_uri": f"spotify:track:T{j:06d}", "track_name": f"Song {j}",
            "album_uri": f"spotify:album:B{a:05d}{j % 3}", "album_name": f"Album {a}-{j % 3}",
            "duration_ms": rng.randint(120_000, 360_000),
        })
    return cat


def make_slice(idx, cat, rng):
    start = idx * 1000
    weights = [1 / (r + 1) for r in range(len(cat))]  # Zipf-like popularity
    playlists = []
    for pid in range(start, start + 1000):
        n = rng.randint(5, 80)
        chosen = list({t["track_uri"]: t for t in rng.choices(cat, weights, k=n)}.values())
        tracks = [dict(t, pos=i) for i, t in enumerate(chosen)]
        pl = {
            "name": rng.choice(NAMES), "collaborative": rng.choice(["false"] * 9 + ["true"]),
            "pid": pid, "modified_at": rng.randint(1_300_000_000, 1_509_000_000),
            "num_tracks": len(tracks), "num_albums": len({t["album_uri"] for t in tracks}),
            "num_followers": rng.randint(1, 50), "num_edits": rng.randint(1, 30),
            "duration_ms": sum(t["duration_ms"] for t in tracks),
            "num_artists": len({t["artist_uri"] for t in tracks}), "tracks": tracks,
        }
        if rng.random() < 0.02:
            pl["description"] = "a synthetic description"
        playlists.append(pl)
    return {"info": {"generated_on": "synthetic", "slice": f"{start}-{start + 999}",
                     "version": "synthetic"}, "playlists": playlists}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-slices", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sample")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng, cat = random.Random(42), make_catalogue()
    for i in range(a.n_slices):
        s = make_slice(i, cat, rng)
        (a.out / f"mpd.slice.{s['info']['slice']}.json").write_text(json.dumps(s))
    print(f"{a.n_slices} synthetic slice(s) written to {a.out}")
