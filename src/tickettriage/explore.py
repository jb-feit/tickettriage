"""Read-only helpers shared by the notebooks and the Streamlit explorer (dashboard/app.py).

Nothing in here writes files or talks to the database: it only reads what `data`,
`embeddings` and `train` produced, and computes small summaries for plots.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import joblib
import numpy as np
import pandas as pd

from tickettriage.config import Settings, embedding_tag
from tickettriage.data import SPLIT_NAMES


# --- loading -------------------------------------------------------------------------------
def load_meta(s: Settings) -> dict:
    """meta.json written by `python -m tickettriage.data` (launch/future intents, row counts)."""
    return json.loads((s.data_dir / "processed" / "meta.json").read_text())


def load_splits(s: Settings) -> dict[str, pd.DataFrame]:
    """Every split as a DataFrame with columns text, intent, split."""
    out = {}
    for name in SPLIT_NAMES:
        df = pd.read_parquet(s.data_dir / "processed" / f"{name}.parquet")
        out[name] = df.assign(split=name)
    return out


def load_embeddings(s: Settings) -> dict[str, np.ndarray]:
    """Saved vectors of the current embedding tag, row-aligned with load_splits()."""
    folder = s.data_dir / "embeddings" / embedding_tag(s)
    return {name: np.load(folder / f"{name}.npy") for name in SPLIT_NAMES}


def _baseline_dir(s: Settings):
    return s.artifacts_dir / "baseline" / embedding_tag(s)


def load_metrics(s: Settings) -> dict:
    return json.loads((_baseline_dir(s) / "metrics.json").read_text())


def load_report(s: Settings) -> str:
    return (_baseline_dir(s) / "report.txt").read_text()


def load_model_bundle(s: Settings) -> dict:
    """{'model', 'labels', 'embedding_tag', 'created'} as saved by train.py."""
    return joblib.load(_baseline_dir(s) / "model.joblib")


# --- vectors -------------------------------------------------------------------------------
def stack(
    splits: dict[str, pd.DataFrame], emb: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, np.ndarray]:
    """One table of all tickets and the matching matrix of vectors (same row order)."""
    names = [n for n in splits if n in emb]
    for n in names:
        if len(splits[n]) != len(emb[n]):
            raise ValueError(f"{n}: {len(splits[n])} rows but {len(emb[n])} vectors")
    tickets = pd.concat([splits[n] for n in names], ignore_index=True)
    matrix = np.vstack([emb[n] for n in names])
    return tickets, matrix


def project_2d(
    matrix: np.ndarray, n_max: int = 4000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """PCA to two dimensions on at most n_max random rows. Returns (row indices, coordinates)."""
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(seed)
    n = len(matrix)
    idx = np.sort(rng.choice(n, size=min(n_max, n), replace=False))
    coords = PCA(n_components=2, random_state=seed).fit_transform(matrix[idx])
    return idx, coords


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


def nearest_neighbors(
    query: np.ndarray, matrix: np.ndarray, k: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """The k rows of matrix most similar (cosine) to query. Returns (indices, similarities)."""
    sims = _unit(matrix) @ _unit(query)
    k = min(k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def max_similarity(queries: np.ndarray, matrix: np.ndarray, batch: int = 512) -> np.ndarray:
    """For each query row, the cosine similarity to its closest row in matrix."""
    m = _unit(matrix)
    q = _unit(queries)
    return np.concatenate([(q[i : i + batch] @ m.T).max(axis=1) for i in range(0, len(q), batch)])


# --- model evaluation ------------------------------------------------------------------------
def top_confusions(y_true: Sequence, y_pred: Sequence, n: int = 10) -> pd.DataFrame:
    """Most frequent (true, predicted) mistakes."""
    df = pd.DataFrame({"true": np.asarray(y_true), "predicted": np.asarray(y_pred)})
    wrong = df[df["true"] != df["predicted"]]
    if wrong.empty:
        return pd.DataFrame(columns=["true", "predicted", "count"])
    return (
        wrong.groupby(["true", "predicted"]).size().rename("count")
        .sort_values(ascending=False).head(n).reset_index()
    )


def confusion_table(y_true: Sequence, y_pred: Sequence, labels: list[str]) -> pd.DataFrame:
    """Counts, rows = true intent, columns = predicted intent, in the order of labels."""
    table = pd.crosstab(
        pd.Categorical(np.asarray(y_true), categories=labels),
        pd.Categorical(np.asarray(y_pred), categories=labels),
        dropna=False,
    )
    table.index.name, table.columns.name = "true", "predicted"
    return table


def coverage_curve(
    confidence: np.ndarray, correct: np.ndarray, thresholds: Sequence[float]
) -> pd.DataFrame:
    """For each threshold: share of tickets auto-routed, and accuracy among those."""
    confidence = np.asarray(confidence)
    correct = np.asarray(correct, dtype=bool)
    rows = []
    for t in thresholds:
        routed = confidence >= t
        rows.append({
            "threshold": float(t),
            "coverage": float(routed.mean()),
            "accuracy_when_routed": float(correct[routed].mean()) if routed.any() else np.nan,
        })
    return pd.DataFrame(rows)
