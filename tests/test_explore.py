import numpy as np
import pytest
from conftest import FakeEmbedder

from tickettriage import explore
from tickettriage.data import SPLIT_NAMES, make_splits, save_splits, split_intents
from tickettriage.embeddings import embed_all
from tickettriage.train import train_baseline


@pytest.fixture
def prepared(settings, synthetic_df):
    launch, future = split_intents(synthetic_df["intent"].unique(), 0.75, settings.seed)
    save_splits(make_splits(synthetic_df, launch, settings.seed), settings, launch, future)
    embed_all(settings, FakeEmbedder())
    train_baseline(settings)
    return settings


def test_loaders_read_what_the_pipeline_wrote(prepared):
    meta = explore.load_meta(prepared)
    splits = explore.load_splits(prepared)
    emb = explore.load_embeddings(prepared)

    assert set(splits) == set(emb) == set(SPLIT_NAMES)
    for name in SPLIT_NAMES:
        assert len(splits[name]) == len(emb[name])
        assert (splits[name]["split"] == name).all()
    assert set(splits["future"]["intent"]) == set(meta["future_intents"])
    assert "test" in explore.load_metrics(prepared)
    assert "precision" in explore.load_report(prepared)
    assert "model" in explore.load_model_bundle(prepared)


def test_stack_and_project(prepared):
    tickets, matrix = explore.stack(
        explore.load_splits(prepared), explore.load_embeddings(prepared)
    )
    assert len(tickets) == len(matrix)
    idx, coords = explore.project_2d(matrix, n_max=50, seed=1)
    assert len(idx) == 50 and coords.shape == (50, 2)


def test_nearest_neighbors_finds_itself_first():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(30, 8))
    idx, sims = explore.nearest_neighbors(m[7], m, k=3)
    assert idx[0] == 7 and sims[0] == pytest.approx(1.0, abs=1e-5)
    assert list(sims) == sorted(sims, reverse=True)
    best = explore.max_similarity(m[:5], m)
    assert np.allclose(best, 1.0, atol=1e-5)


def test_confusions_and_table():
    y = ["a", "a", "b", "b", "c"]
    p = ["a", "b", "b", "a", "a"]
    top = explore.top_confusions(y, p, n=5)
    assert top["count"].sum() == 3
    cm = explore.confusion_table(y, p, ["a", "b", "c"])
    assert cm.loc["a", "b"] == 1 and cm.loc["c", "a"] == 1 and cm.to_numpy().sum() == 5
    assert explore.top_confusions(y, y).empty


def test_coverage_curve():
    conf = np.array([0.9, 0.8, 0.5, 0.2])
    correct = np.array([True, True, False, False])
    curve = explore.coverage_curve(conf, correct, [0.0, 0.7, 0.95])
    assert list(curve["coverage"]) == [1.0, 0.5, 0.0]
    assert curve.loc[1, "accuracy_when_routed"] == 1.0
    assert np.isnan(curve.loc[2, "accuracy_when_routed"])
