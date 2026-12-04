"""Task 4 - Similarity between two playlists, score in [0, 1].  OWNER: Person 4

CONTRACT:
    playlist_similarity(pid_a, pid_b) -> float in [0, 1]   (1 if same content)
    most_similar_playlists(pid, k)    -> DataFrame[pid, score]

Ideas: Jaccard / cosine on the rows of the playlist x track matrix, weighted by
IDF (rare shared tracks count more), + artist-level overlap (two playlists with
different tracks of the same artists are similar), + title similarity
(name_norm), combined as a weighted average. MinHash LSH to scale.
"""


def playlist_similarity(pid_a: int, pid_b: int) -> float:
    raise NotImplementedError


def most_similar_playlists(pid: int, k: int = 10):
    raise NotImplementedError
