"""Task 1 - The same ingestion step implemented with Apache Spark (course 3.3).

Produces EXACTLY the same 3 tables (same columns, same types, same cleaning rules)
as the Python implementation in ingest.py, in the same folders, so the rest of the
project (catalogue, matrix, Tasks 2-5) works whatever engine was used.

    python scripts/run_pipeline.py --n-slices 20 --engine spark

Spark concepts used (course 3.3):
- SparkSession / driver + executors (master-slave): `local[N]` = 1 machine, N cores.
- DataFrames built from JSON, transformations (select, explode, withColumn) are LAZY;
  the action `write.parquet` triggers the job (DAG of stages).
- `explode` = flatMap on a nested list; `dropDuplicates` = wide transformation (shuffle).
"""
from __future__ import annotations

import time

from . import config


def get_spark(workers: int = 4, memory: str = "4g"):
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder
             .master(f"local[{workers}]")               # driver + `workers` local executor threads
             .appName("MPD ingestion")
             .config("spark.driver.memory", memory)
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.shuffle.partitions", str(max(workers * 2, 4)))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def normalize_name_col(col):
    """Spark version of ingest.normalize_name (same rules, Unicode-aware regex (?U))."""
    from pyspark.sql import functions as F

    raw = F.trim(F.regexp_replace(F.lower(col), r"\s+", " "))
    # Keep only letters, digits, "_" and spaces, exactly like Python's \w and \s.
    # (Java's Unicode \w also accepts some symbols, such as the emoji 🅱, so we list the classes.)
    norm = F.trim(F.regexp_replace(F.regexp_replace(raw, r"[^\p{L}\p{N}_\s]", " "), r"\s+", " "))
    return F.when(norm == "", raw).otherwise(norm)


def build_tables(spark, slice_paths):
    """Return the 3 Spark DataFrames (lazy, nothing is computed here)."""
    from pyspark.sql import functions as F

    raw = spark.read.option("multiLine", True).json([str(p) for p in slice_paths])  # 1 row / file
    pl = raw.select(F.explode("playlists").alias("p")).select("p.*")                  # 1 row / playlist

    playlists = pl.select(
        F.col("pid").cast("int"),
        "name",
        normalize_name_col(F.col("name")).alias("name_norm"),
        (F.col("description") if "description" in pl.columns else F.lit(None).cast("string")).alias("description"),
        (F.lower(F.col("collaborative").cast("string")) == "true").alias("collaborative"),
        F.to_timestamp(F.from_unixtime("modified_at")).alias("modified_at"),
        *[F.col(c).cast("int") for c in
          ["num_tracks", "num_albums", "num_artists", "num_followers", "num_edits"]],
        F.col("duration_ms").cast("long"),
    )
    occ = pl.select("pid", F.explode("tracks").alias("t"))                          # 1 row / (playlist, track)
    playlist_tracks = occ.select(F.col("pid").cast("int"), F.col("t.pos").cast("int").alias("pos"),
                                 F.col("t.track_uri").alias("track_uri"))
    tracks = (occ.select("t.track_uri", "t.track_name", "t.artist_uri", "t.artist_name",
                         "t.album_uri", "t.album_name", F.col("t.duration_ms").cast("long").alias("duration_ms"))
                 .dropDuplicates(["track_uri"]))                                    # wide transformation (shuffle)
    return playlists, playlist_tracks, tracks


def ingest_with_spark(slice_paths, workers: int = 4) -> dict:
    t0 = time.perf_counter()
    spark = get_spark(workers)
    t_start = time.perf_counter() - t0

    playlists, playlist_tracks, tracks = build_tables(spark, slice_paths)
    playlists.write.mode("overwrite").parquet(str(config.PLAYLISTS_DIR))           # ACTIONS
    playlist_tracks.write.mode("overwrite").parquet(str(config.PLAYLIST_TRACKS_DIR))
    tracks.write.mode("overwrite").parquet(str(config.TRACKS_RAW_DIR))
    spark.stop()
    return {"slices": len(slice_paths), "startup_s": round(t_start, 1),
            "total_s": round(time.perf_counter() - t0, 1)}
