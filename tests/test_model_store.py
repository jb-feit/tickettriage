import io
import json
from dataclasses import replace

import joblib
import pytest

from tickettriage import model_store
from tickettriage.config import embedding_tag


class FakeS3:
    """Just enough of the boto3 S3 client for publish/resolve."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(self, Filename, Bucket, Key):  # noqa: N803 - boto3 argument names
        self.objects[(Bucket, Key)] = open(Filename, "rb").read()

    def put_object(self, Bucket, Key, Body, **_):  # noqa: N803
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):  # noqa: N803
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def download_file(self, Bucket, Key, Filename):  # noqa: N803
        open(Filename, "wb").write(self.objects[(Bucket, Key)])


@pytest.fixture
def trained(settings):
    path = model_store.local_model_path(settings)
    path.parent.mkdir(parents=True)
    joblib.dump({"model": "stub", "labels": ["a"], "embedding_tag": embedding_tag(settings)}, path)
    (path.parent / "metrics.json").write_text(json.dumps({"test": {"accuracy": 0.99}}))
    return path


def test_local_resolve_gives_stable_version(settings, trained):
    a = model_store.resolve(settings)
    b = model_store.resolve(settings)
    assert a.version == b.version and a.version.startswith("baseline-")
    assert a.metrics == {"test": {"accuracy": 0.99}}
    assert model_store.load_bundle(a)["labels"] == ["a"]


def test_missing_local_model_says_what_to_run(settings):
    with pytest.raises(model_store.ModelNotFound, match="tickettriage.train"):
        model_store.resolve(settings)


def test_publish_then_resolve_through_s3(settings, trained, tmp_path):
    s3 = FakeS3()
    cfg = replace(settings, s3_bucket="my-bucket", model_source="s3")
    version = model_store.publish(cfg, client=s3)

    ref = model_store.resolve(cfg, client=s3, cache_dir=tmp_path / "cache")
    assert ref.version == version
    assert ref.metrics == {"test": {"accuracy": 0.99}}
    assert model_store.load_bundle(ref)["labels"] == ["a"]
    # the pointer and the versioned object both exist
    keys = {k for _, k in s3.objects}
    assert any(k.endswith("current.json") for k in keys)
    assert any(k.endswith(f"{version}/model.joblib") for k in keys)


def test_s3_without_published_model_gives_clear_error(settings):
    cfg = replace(settings, s3_bucket="my-bucket", model_source="s3")
    with pytest.raises(model_store.ModelNotFound, match="publish"):
        model_store.resolve(cfg, client=FakeS3())


def test_publish_requires_bucket(settings, trained):
    with pytest.raises(ValueError, match="S3_BUCKET"):
        model_store.publish(settings, client=FakeS3())


def test_registry_candidate_is_not_served_until_promoted(settings, trained):
    baseline = model_store.resolve(settings)
    cand = model_store.save_candidate(
        settings, {"model": "fake", "embedding_tag": embedding_tag(settings)}, {"test": {}}
    )
    assert cand.version.startswith("retrain-") and cand.path.exists()
    assert model_store.resolve(settings).version == baseline.version   # still the baseline

    model_store.promote_local(settings, cand.version)
    served = model_store.resolve(settings)
    assert served.version == cand.version and served.metrics == {"test": {}}
    assert joblib.load(served.path)["model"] == "fake"


def test_promote_unknown_version_fails(settings, trained):
    with pytest.raises(model_store.ModelNotFound):
        model_store.promote_local(settings, "retrain-nope")
