"""Task 3 - Similarity between two tracks, score in [0, 1].  OWNER: Person 3

CONTRACT (used by Task 5, do not change the signature without telling the team):
    track_similarity(uri_a, uri_b) -> float in [0, 1]   (1 if uri_a == uri_b)
    most_similar_tracks(uri, k)    -> DataFrame[track_uri, score]

Suggested starting point: co-occurrence in playlists on the columns of the
playlist x track matrix (mpd.matrix.load_matrix), e.g. cosine or Jaccard:
    J(a, b) = |P(a) & P(b)| / |P(a) | P(b)|   with P(t) = playlists containing t
Possible improvements: + same artist / album bonus, + similarity of playlist
titles, MinHash/LSH to scale (avoid computing all pairs).
"""


def track_similarity(uri_a: str, uri_b: str) -> float:
    raise NotImplementedError


def most_similar_tracks(uri: str, k: int = 10):
    raise NotImplementedError
