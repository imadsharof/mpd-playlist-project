"""Task 5 - Playlist continuation.  OWNER: Person 5 (method) + Person 6 (evaluation)

CONTRACT:
    recommend(seed_track_uris: list[str], name: str | None, k: int = 500) -> list[str]
        returns k track URIs NOT in the seeds, best first.

Baselines to beat (in this order):
  1. Popularity: the k most popular tracks.
  2. Item-based CF: sum of track_similarity (Task 3) of candidates with the seeds.
  3. User-based CF / kNN: tracks of the most similar playlists (Task 4).
  4. Cold start (no seed, only the name): popular tracks of playlists with the same name_norm.
  (+ optional: matrix factorisation / ALS, hybrid of the above)
"""


def recommend(seed_track_uris: list[str], name: str | None = None, k: int = 500) -> list[str]:
    raise NotImplementedError
