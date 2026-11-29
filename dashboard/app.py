"""Streamlit dashboard: warehouse KPIs (monitoring) and an explorer for data and model.

    streamlit run dashboard/app.py        (or: make dashboard)

"Monitoring (KPIs)" reads the warehouse (dw) in Postgres: drift per replay batch, label-free
signals vs. the model's reference, where unseen intents go. The other pages read the local
files in data/ and artifacts/.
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


# --- Monitoring: KPIs from the warehouse (dw) -------------------------------------------------
# Reference palette (dataviz skill): categorical slots 1-2, selected per light/dark mode.
PALETTE = {
    "light": {"s1": "#257de0", "s2": "#f47230", "muted": "#666666", "surface": "#ffffff"},
    "dark": {"s1": "#338ced", "s2": "#e76624", "muted": "#9c9c9c", "surface": "#0e1117"},
}


def _colors() -> dict:
    try:
        mode = st.context.theme.type or "light"
    except AttributeError:  # older streamlit
        mode = "light"
    return PALETTE["dark" if mode == "dark" else "light"]


@st.cache_data(ttl=30)
def _kpi(name: str, *args):
    from tickettriage import kpis

    return getattr(kpis, name)(s.database_url, *args)


def _line_chart(df: pd.DataFrame, series: dict[str, str], refs: dict[str, float], title: str,
                percent: bool = True, thresholds: dict[str, float] | None = None):
    """Batches on x, one shared y axis (0-100% for rates, free for scores).

    refs: dashed lines in the series colour (the model's reference value of that series).
    thresholds: dashed grey lines with a label (decision thresholds, not data).
    """
    import altair as alt

    c = _colors()
    labels = list(series.values())
    scale = alt.Scale(domain=labels, range=[c["s1"], c["s2"]][: len(labels)])
    long = df.melt(id_vars=["batch", "batch_no", "future_share", "style_level"],
                   value_vars=list(series), var_name="metric", value_name="value")
    long["metric"] = long["metric"].map(series)
    x = alt.X("batch:N", sort=alt.SortField("batch_no"), title="batch / share of unseen intents",
              axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' ')"))  # 2 lines
    y = alt.Y("value:Q", title=None,
              scale=alt.Scale(domain=[0, 1]) if percent else alt.Scale(zero=True),
              axis=alt.Axis(format="%" if percent else ".2f", gridOpacity=0.4))
    color = alt.Color("metric:N", scale=scale, legend=alt.Legend(orient="top", title=None))
    tooltip = [alt.Tooltip("batch:N"), alt.Tooltip("metric:N"),
               alt.Tooltip("value:Q", format=".1%" if percent else ".3f"),
               alt.Tooltip("style_level:Q", title="style drift", format=".1f")]

    base = alt.Chart(long).encode(x=x, y=y, color=color)
    layers = [
        base.mark_line(strokeWidth=2),
        base.mark_point(filled=True, size=70, opacity=1, stroke=c["surface"], strokeWidth=2),
        base.mark_point(size=500, opacity=0).encode(tooltip=tooltip),  # big hover target
        base.transform_filter(alt.datum.batch_no == int(long["batch_no"].max()))
            .mark_text(align="left", dx=10, fontSize=12)
            .encode(text="metric:N", color=alt.value(c["muted"])),   # direct labels, text ink
    ]
    if refs:
        ref_df = pd.DataFrame({"metric": list(refs), "value": list(refs.values())})
        rules = alt.Chart(ref_df).encode(y="value:Q", color=alt.Color("metric:N", scale=scale))
        layers.append(rules.mark_rule(strokeDash=[4, 4], strokeWidth=1.5).encode(
            tooltip=[alt.Tooltip("metric:N", title="reference for"),
                     alt.Tooltip("value:Q", format=".1%")]))
    if thresholds:
        th_df = pd.DataFrame({"label": list(thresholds), "value": list(thresholds.values())})
        th = alt.Chart(th_df)
        layers.append(th.mark_rule(strokeDash=[2, 3], strokeWidth=1, color=c["muted"])
                      .encode(y="value:Q", tooltip=["label:N", alt.Tooltip("value:Q")]))
        layers.append(th.mark_text(align="left", baseline="bottom", x=4, dy=-2, fontSize=11,
                                   color=c["muted"]).encode(y="value:Q", text="label:N"))
    chart = (alt.layer(*layers)
             .properties(title=title, height=300, padding={"right": 170})  # room for labels
             .configure_view(stroke=None))
    st.altair_chart(chart, width="stretch")


def _pp(new, old) -> str | None:
    """Delta in percentage points, for st.metric."""
    if new is None or old is None or pd.isna(new) or pd.isna(old):
        return None
    return f"{(new - old) * 100:+.1f} pp"


def page_monitoring():
    from tickettriage import kpis, warehouse

    st.header("Monitoring (warehouse KPIs)")
    st.caption("Reads the dw star schema. Replayed traffic is **simulated drift**; "
               "accuracy exists only there, because live tickets have no ground truth.")

    left, right, _ = st.columns([2, 1, 4])
    if left.button("Run ETL + drift check"):
        from tickettriage import monitoring

        n = warehouse.run_etl(s.database_url, warehouse.intent_roles(s))
        checked = monitoring.run(s)
        st.cache_data.clear()
        st.toast(f"ETL loaded {n} new predictions; checked {len(checked)} batch(es)")
    if right.button("Refresh"):
        st.cache_data.clear()

    try:
        if not kpis.warehouse_exists(s.database_url):
            st.info("The warehouse is empty. Run `make etl` (or press Run ETL now).")
            return
        batches = _kpi("batch_kpis")
    except Exception as err:  # noqa: BLE001 - show the reason instead of a stack trace
        st.error(f"Cannot read the warehouse at {s.database_url.split('@')[-1]}: {err}. "
                 "Is the database running? (make db-up)")
        return

    replays = batches[batches["source"] == "replay"]
    if replays.empty:
        st.info("No replayed traffic yet. Start the api (`make api`), then run `make replay`.")
    else:
        runs = list(dict.fromkeys(replays.sort_values("started", ascending=False)["run"]))
        run = st.selectbox("Replay run", runs, help="newest first")
        df = replays[replays["run"] == run].sort_values("batch_no").copy()
        df["batch_no"] = df["batch_no"].astype(int)  # float in the full table (live row = NaN)
        df["batch"] = [f"b{n:02d} {u:.0%}" for n, u in zip(df["batch_no"], df["future_share"],
                                                           strict=True)]
        first, last = df.iloc[0], df.iloc[-1]

        st.subheader(f"Last batch ({last['batch_id']}) vs. reference")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{last['accuracy']:.1%}", _pp(last["accuracy"], first["accuracy"]),
                  help="vs. the first batch of this run (no drift)")
        k2.metric("Accuracy on known intents", f"{last['accuracy_known_intents']:.1%}",
                  _pp(last["accuracy_known_intents"], first["accuracy_known_intents"]),
                  help="vs. the first batch; isolates the effect of wording drift")
        ref_conf = last["reference_mean_confidence"]
        k3.metric("Mean confidence", f"{last['mean_confidence']:.3f}",
                  None if pd.isna(ref_conf) else f"{last['mean_confidence'] - ref_conf:+.3f}",
                  help="vs. the model's frozen test set")
        k4.metric("Auto-route rate", f"{last['auto_route_rate']:.1%}",
                  _pp(last["auto_route_rate"], last["reference_auto_route_rate"]),
                  help="vs. the model's frozen test set")

        c1, c2 = st.columns(2)
        with c1:
            _line_chart(df, {"accuracy": "accuracy (all)",
                             "accuracy_known_intents": "accuracy (known intents)"},
                        {}, "Quality: needs ground truth")
        with c2:
            refs = {}
            if pd.notna(last["reference_mean_confidence"]):
                refs["mean confidence"] = float(last["reference_mean_confidence"])
            if pd.notna(last["reference_auto_route_rate"]):
                refs["auto-route rate"] = float(last["reference_auto_route_rate"])
            _line_chart(df, {"mean_confidence": "mean confidence",
                             "auto_route_rate": "auto-route rate"},
                        refs, "Label-free signals: available on live traffic")
        st.caption("Dashed lines: the model's values on its frozen test set. If the label-free "
                   "signals fall together with accuracy, drift can be detected without labels.")

        _drift_section(df)

        st.subheader("Where tickets of unseen intents end up")
        routing = _kpi("unseen_routing", run)
        if routing.empty:
            st.write("No unseen-intent tickets in this run.")
        else:
            _routing_chart(routing)
            with st.expander("True unseen intent -> predicted intent"):
                st.dataframe(routing, width="stretch", hide_index=True)

        with st.expander("All batches of this run (table)"):
            cols = ["batch_id", "tickets", "future_share", "share_unseen_intents", "style_level",
                    "accuracy", "accuracy_known_intents", "accuracy_when_auto_routed",
                    "mean_confidence", "auto_route_rate", "model_version"]
            st.dataframe(df[cols], width="stretch", hide_index=True)

    _retraining_section()

    with st.expander("Daily KPIs (live and replayed traffic)"):
        st.dataframe(_kpi("daily_kpis"), width="stretch", hide_index=True)
    with st.expander("Model versions"):
        st.dataframe(_kpi("model_versions"), width="stretch", hide_index=True)
    with st.expander("ETL runs (data freshness)"):
        st.dataframe(_kpi("etl_runs"), width="stretch", hide_index=True)


STATUS_LABEL = {  # icon + word: status is never shown by colour alone
    "ok": "✅ ok",
    "warning": "⚠️ warning",
    "retrain": "🔴 retrain",
    "insufficient_data": "⏳ too few tickets",
    "no_reference": "❔ no reference",
}


def _drift_section(df: pd.DataFrame):
    """Drift score (PSI) per batch and the trigger decision, from dw.fact_drift_check."""
    st.subheader("Drift detection (label-free)")
    checks = _kpi("drift_checks")
    if checks.empty:
        st.info("No drift checks yet. Press **Run ETL + drift check**, or run "
                "`make drift-check`.")
        return
    merged = df.merge(checks[["batch_id", "confidence_psi", "intent_psi", "status", "reasons"]],
                      on="batch_id", how="inner")
    if merged.empty:
        st.info("This run has not been checked yet. Press **Run ETL + drift check**.")
        return

    latest = merged.iloc[-1]
    retrain_from = merged.loc[merged["status"] == "retrain", "batch"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Status of the last batch", STATUS_LABEL.get(latest["status"], latest["status"]))
    k2.metric("First batch that triggers retraining",
              retrain_from.iloc[0].replace(" ", " · ") if len(retrain_from) else "none")
    k3.metric("Confidence PSI (last batch)",
              "-" if pd.isna(latest["confidence_psi"]) else f"{latest['confidence_psi']:.3f}")

    if merged["confidence_psi"].notna().any():
        _line_chart(merged, {"confidence_psi": "confidence PSI", "intent_psi": "intent-mix PSI"},
                    {}, "Drift score per batch (PSI vs. the frozen test set)", percent=False,
                    thresholds={"warning 0.1": 0.1, "retrain 0.2": 0.2})
        st.caption("PSI = Σ (actual% − expected%) · ln(actual% / expected%) over buckets. "
                   "Below 0.1 stable, 0.1–0.2 moderate shift, above 0.2 significant shift.")

    table = merged[["batch_id", "tickets", "confidence_psi", "intent_psi", "status", "reasons"]]
    table = table.assign(status=table["status"].map(lambda v: STATUS_LABEL.get(v, v)))
    st.dataframe(table, width="stretch", hide_index=True)


def _retraining_section():
    """Evaluation-gate decisions (dw.fact_model_eval): what each retraining round achieved."""
    st.subheader("Retraining rounds (evaluation gate)")
    evals = _kpi("model_evals")
    if evals.empty:
        st.info("No retraining round yet. After a drift check says retrain: `make retrain`.")
        return
    last = evals.iloc[-1]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Last decision", "✅ promoted" if last["decision"] == "promoted" else "⛔ rejected")
    k2.metric("Unseen-intent holdout accuracy", f"{last['candidate_holdout_accuracy']:.1%}",
              _pp(last["candidate_holdout_accuracy"], last["current_holdout_accuracy"]),
              help="candidate vs. the model it would replace; ground truth, never labeled")
    k3.metric("Frozen test macro-F1", f"{last['candidate_test_macro_f1']:.4f}",
              f"{last['candidate_test_macro_f1'] - last['current_test_macro_f1']:+.4f}",
              help="known intents; must not get worse")
    k4.metric("Label accuracy", "-" if pd.isna(last["label_accuracy"])
              else f"{last['label_accuracy']:.1%}",
              help=f"share of labels equal to the truth; labeler: {last['labeler']}")
    st.caption(f"Reasons: {last['reasons']}")
    table = evals.assign(decision=evals["decision"].map(
        {"promoted": "✅ promoted", "rejected": "⛔ rejected"}))
    st.dataframe(table, width="stretch", hide_index=True)


def _routing_chart(routing: pd.DataFrame, top: int = 10):
    """Single series: which known intent the unseen tickets were forced into."""
    import altair as alt

    c = _colors()
    agg = (routing.groupby("predicted_intent", as_index=False)
           .agg(tickets=("tickets", "sum")).nlargest(top, "tickets"))
    agg["share"] = agg["tickets"] / routing["tickets"].sum()
    bars = alt.Chart(agg).mark_bar(color=c["s1"], cornerRadiusEnd=4, height=14).encode(
        x=alt.X("tickets:Q", title="unseen-intent tickets", axis=alt.Axis(gridOpacity=0.4)),
        y=alt.Y("predicted_intent:N", sort="-x", title=None),
        tooltip=[alt.Tooltip("predicted_intent:N", title="predicted as"),
                 alt.Tooltip("tickets:Q"), alt.Tooltip("share:Q", format=".1%")],
    )
    labels = bars.mark_text(align="left", dx=4, color=c["muted"]).encode(
        text=alt.Text("share:Q", format=".0%"))
    st.altair_chart((bars + labels).properties(
        title=f"Top {min(top, len(agg))} predicted intents for tickets the model never learned",
        height=32 * len(agg) + 40).configure_view(stroke=None), width="stretch")


PAGES = {
    "Monitoring (KPIs)": page_monitoring,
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
