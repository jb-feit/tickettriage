"""Streamlit explorer for the local data and baseline model.

    streamlit run dashboard/app.py        (or: make dashboard)

This is a development tool for looking at data/ and artifacts/. It is NOT the production
monitoring dashboard (that reads the database / Prometheus, see CLAUDE.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tickettriage import explore  # noqa: E402
from tickettriage.config import embedding_tag, get_settings  # noqa: E402
from tickettriage.data import SPLIT_NAMES  # noqa: E402

st.set_page_config(page_title="TicketTriage explorer", layout="wide")
s = get_settings()


@st.cache_data
def splits():
    return explore.load_splits(s)


@st.cache_data
def embeddings():
    return explore.load_embeddings(s)


@st.cache_resource
def bundle():
    return explore.load_model_bundle(s)


@st.cache_data
def test_predictions():
    clf = bundle()["model"]
    proba = clf.predict_proba(embeddings()["test"])
    return clf.classes_[proba.argmax(axis=1)], proba.max(axis=1)


@st.cache_resource
def embedder():
    from tickettriage.embeddings import get_embedder

    return get_embedder(s)


def page_overview():
    st.header("Overview")
    meta = explore.load_meta(s)
    c1, c2, c3 = st.columns(3)
    c1.metric("Launch intents", len(meta["launch_intents"]))
    c2.metric("Future intents (unseen)", len(meta["future_intents"]))
    c3.metric("Tickets", sum(meta["rows"].values()))
    st.write("Embedding tag:", f"`{embedding_tag(s)}`", " | seed:", meta["seed"])
    st.bar_chart(pd.Series(meta["rows"], name="rows"))
    st.subheader("Future intents")
    st.write(", ".join(meta["future_intents"]))


def page_splits():
    st.header("Splits and intents")
    allt = pd.concat(splits().values(), ignore_index=True)
    counts = allt.groupby(["intent", "split"]).size().unstack(fill_value=0)
    st.dataframe(counts[[c for c in SPLIT_NAMES if c in counts]], width="stretch")
    name = st.selectbox("Split", SPLIT_NAMES)
    intent = st.selectbox("Intent", ["(all)"] + sorted(splits()[name]["intent"].unique()))
    df = splits()[name]
    if intent != "(all)":
        df = df[df["intent"] == intent]
    st.dataframe(df.sample(min(25, len(df)), random_state=0), width="stretch")


def page_map():
    st.header("Embedding map (PCA)")
    n = st.slider("Points", 500, 8000, 3000, step=500)
    tickets, matrix = explore.stack(splits(), embeddings())
    idx, coords = explore.project_2d(matrix, n_max=n, seed=s.seed)
    plot = tickets.iloc[idx].assign(x=coords[:, 0], y=coords[:, 1])
    color = st.radio("Colour by", ["split", "intent"], horizontal=True)
    st.scatter_chart(plot, x="x", y="y", color=color, height=550)


def page_neighbours():
    st.header("Nearest training tickets")
    test = splits()["test"]
    i = st.number_input("Test ticket #", 0, len(test) - 1, 5)
    st.write("**Query:**", test.iloc[i]["text"], " — true intent:", test.iloc[i]["intent"])
    nn, sims = explore.nearest_neighbors(embeddings()["test"][i], embeddings()["train"], k=10)
    st.dataframe(
        splits()["train"].iloc[nn][["intent", "text"]].assign(similarity=sims.round(3)),
        width="stretch",
    )


def page_model():
    st.header("Baseline model")
    m = explore.load_metrics(s)
    cols = ["n", "accuracy", "macro_f1", "mean_confidence", "auto_route_rate",
            "accuracy_when_auto_routed"]
    st.dataframe(pd.DataFrame({k: {c: m[k][c] for c in cols} for k in ("val", "test")}).T)
    st.write("Unseen-intent probe:", m.get("unseen_intent_probe"))
    pred, conf = test_predictions()
    y = splits()["test"]["intent"].to_numpy()
    st.subheader("Top confusions (test)")
    st.dataframe(explore.top_confusions(y, pred, n=15), width="stretch")
    st.subheader("Threshold vs coverage")
    curve = explore.coverage_curve(conf, pred == y, np.linspace(0.3, 0.99, 15))
    st.line_chart(curve, x="threshold", y=["coverage", "accuracy_when_routed"])
    with st.expander("Per-intent report"):
        st.text(explore.load_report(s))


def page_try():
    st.header("Try a ticket")
    st.caption("Embeds with the configured backend (first call loads the model).")
    text = st.text_input("Ticket", "where is my refund, it has been two weeks")
    if text.strip():
        b = bundle()
        if b["embedding_tag"] != embedding_tag(s):
            st.error(f"Model was trained on {b['embedding_tag']}, settings say {embedding_tag(s)}")
            return
        proba = b["model"].predict_proba(embedder().embed([text]))[0]
        top = np.argsort(-proba)[:5]
        st.dataframe(pd.DataFrame({"intent": b["model"].classes_[top], "probability": proba[top]}))
        st.write("Auto-routed:", bool(proba[top[0]] >= s.auto_route_threshold))


PAGES = {
    "Overview": page_overview,
    "Splits and intents": page_splits,
    "Embedding map": page_map,
    "Nearest neighbours": page_neighbours,
    "Baseline model": page_model,
    "Try a ticket": page_try,
}

choice = st.sidebar.radio("Page", list(PAGES))
try:
    PAGES[choice]()
except FileNotFoundError as err:
    st.error(f"Missing file: {err.filename}. Run `make data embed train` first.")
