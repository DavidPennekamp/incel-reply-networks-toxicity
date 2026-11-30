"""On-disk table store + step runner for the pipeline.

Every step reads only the columns it needs from parquet tables in one directory and writes its
own output tables; nothing is carried between steps in memory. All ids are UInt32 codes
(ids_users / ids_threads / ids_posts map them back to the pseudonymised hashes).

Freshness: each step writes _manifests/<step>.json with the parameters it ran with and the
finish time of every upstream step it read. A step is skipped when its outputs exist and that
record still matches, so changing a parameter or rerunning an upstream step reruns everything
downstream of it. `force` reruns a step (and therefore its dependants) regardless.

Base pipeline: a Pipeline with `base` (another pipeline directory) reads the tables and manifests
of steps it does not run itself from there. The monthly run uses this to reuse the weekly
pipeline's period-independent steps (ingest, language, BERT, ...) without copying them; the
steps whose parameters differ (the period) rerun and write only into their own directory, so
the base is never written to.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import polars as pl


class Pipeline:
    def __init__(self, root: Path | str, force: set[str] | None = None, base: Path | str | None = None):
        self.root = Path(root)
        self.force = set(force or ())
        self.base = Path(base) if base is not None else None
        self.manifest_dir = self.root / "_manifests"
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self._local: set[str] = set()  # outputs of steps run here: always read / written here

    # ----- tables --------------------------------------------------------

    def path(self, table: str) -> Path:
        own = self.root / f"{table}.parquet"
        if self.base is None or table in self._local or own.exists():
            return own
        return self.base / f"{table}.parquet"

    def scan(self, table: str) -> pl.LazyFrame:
        return pl.scan_parquet(self.path(table))

    # ----- steps ---------------------------------------------------------

    def manifest(self, step: str) -> dict | None:
        path = self.manifest_dir / f"{step}.json"
        if not path.exists() and self.base is not None:
            path = self.base / "_manifests" / f"{step}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def step(
        self,
        name: str,
        fn: Callable[[], dict | None],
        *,
        outputs: list[str],
        inputs: list[str] = (),
        params: dict | None = None,
    ) -> dict:
        """Run fn() unless its outputs are fresh. fn may return a dict of stats (row counts, ...)
        which is stored in the manifest, e.g. for the data funnel in the thesis."""
        upstream = {}
        for dep in inputs:
            dep_manifest = self.manifest(dep)
            if dep_manifest is None:
                raise RuntimeError(f"Step {name!r} needs {dep!r}, which has not run yet")
            upstream[dep] = dep_manifest["finished_at"]
        # json round trip so Paths / tuples compare equal to what was stored
        params = json.loads(json.dumps({**(params or {}), "upstream": upstream}, default=str))

        previous = self.manifest(name)
        fresh = (
            name not in self.force
            and previous is not None
            and previous["params"] == params
            and all(self.path(t).exists() for t in outputs)
        )
        if fresh:
            print(f"[{name}] up to date, skipping")
            return previous

        print(f"[{name}] running")
        self._local.update(outputs)  # write here, never into the base
        t0 = time.perf_counter()
        stats = fn() or {}
        record = {
            "params": params,
            "finished_at": time.time(),
            "seconds": round(time.perf_counter() - t0, 1),
            "stats": stats,
        }
        (self.manifest_dir / f"{name}.json").write_text(json.dumps(record, indent=2))
        print(f"[{name}] done in {record['seconds']}s")
        return record


# ---------------------------------------------------------------------------
# Event frames assembled from the tables (int ids, no text)
# ---------------------------------------------------------------------------


def reply_events(pipe: Pipeline) -> pl.LazyFrame:
    """One row per reply (quote): timestamp, user -> parent_user, comment_id of the reply."""
    posts = pipe.scan("posts").select("post", "user", "timestamp")
    parents = posts.select(pl.col("post").alias("parent"), pl.col("user").alias("parent_user"))
    return (
        pipe.scan("references")
        .join(posts, on="post")
        .join(parents, on="parent")
        .select("timestamp", "user", "parent_user", pl.col("post").alias("comment_id"))
    )


def post_events(pipe: Pipeline) -> pl.LazyFrame:
    """One row per (post, quoted parent), parent_user null for posts that quote nothing.
    Every post is included, with its Toxic-BERT scores (null when not scored)."""
    posts = pipe.scan("posts").select(pl.col("post").alias("comment_id"), "user", "timestamp")
    scores = pipe.scan("toxicity").rename({"post": "comment_id"})
    parents = reply_events(pipe).select("comment_id", "parent_user")
    return (
        posts.join(scores, on="comment_id", how="left")
        .join(parents, on="comment_id", how="left")
        .sort("timestamp")
    )
