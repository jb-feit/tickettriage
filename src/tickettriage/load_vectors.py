"""Load the dataset's vectors into Postgres (ops.samples).

This makes the vector database the training-data store: later weeks select, add and retrain
from these rows instead of from files.

    python -m tickettriage.load_vectors            # load if empty
    python -m tickettriage.load_vectors --reset    # wipe ops.samples and load again
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import psycopg

from tickettriage import db
from tickettriage.config import Settings, embedding_tag, get_settings
from tickettriage.data import SPLIT_NAMES

BATCH = 1000


def load(s: Settings, reset: bool = False) -> dict[str, int]:
    processed_dir = s.data_dir / "processed"
    embeddings_dir = s.data_dir / "embeddings" / embedding_tag(s)
    splits = {
        name: pd.read_parquet(processed_dir / f"{name}.parquet") for name in SPLIT_NAMES
    }
    vectors = {
        name: np.load(embeddings_dir / f"{name}.npy") for name in SPLIT_NAMES
    }
    dim = int(vectors["train"].shape[1])

    db.wait_for_db(s.database_url)
    db.ensure_schema(s.database_url, dim)
    pool = db.make_pool(s.database_url)
    repo = db.Repository(pool)
    try:
        existing = repo.count("ops.samples")
        if existing and not reset:
            print(f"ops.samples already has {existing} rows. Use --reset to reload.")
            return {}
        if reset:
            with psycopg.connect(s.database_url, autocommit=True, connect_timeout=5) as conn:
                conn.execute("TRUNCATE ops.samples RESTART IDENTITY")

        loaded = {}
        for name in SPLIT_NAMES:
            df = splits[name]
            rows = [
                (name, text, intent, "dataset", vec)
                for text, intent, vec in zip(df["text"], df["intent"], vectors[name], strict=True)
            ]
            for i in range(0, len(rows), BATCH):
                repo.insert_samples(rows[i : i + BATCH])
            loaded[name] = len(rows)
            print(f"  {name:7s} {len(rows):6d} rows")
        print(f"ops.samples now holds {repo.count('ops.samples')} rows")
        return loaded
    finally:
        repo.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load dataset vectors into Postgres.")
    parser.add_argument("--reset", action="store_true", help="wipe ops.samples first")
    args = parser.parse_args(argv)
    load(get_settings(), reset=args.reset)


if __name__ == "__main__":
    main()
