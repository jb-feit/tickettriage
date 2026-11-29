"""Where trained models live: the local artifacts/ folder for development, S3 for deployment.

Flow: `train` writes a model locally -> `publish` uploads it to S3 and moves a small
"current" pointer -> the API on EC2 reads the pointer at start-up and downloads that model.

S3 layout:
  <prefix>/<embedding-tag>/<version>/model.joblib
  <prefix>/<embedding-tag>/current.json        {"version", "key", "metrics"}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib

from tickettriage.config import Settings, embedding_tag, get_settings


class ModelNotFound(FileNotFoundError):
    pass


@dataclass(frozen=True)
class ModelRef:
    version: str
    path: Path
    embedding_tag: str
    metrics: dict | None = None


def file_version(path: Path, prefix: str = "baseline") -> str:
    """Stable id derived from the model file's content: same file, same version."""
    return f"{prefix}-" + hashlib.sha1(path.read_bytes()).hexdigest()[:8]


def local_model_path(s: Settings) -> Path:
    return s.artifacts_dir / "baseline" / embedding_tag(s) / "model.joblib"


# --- local registry: retrained models ------------------------------------------------------
# artifacts/registry/<embedding-tag>/<version>/model.joblib + metrics.json
# artifacts/registry/<embedding-tag>/current.json     {"version", "metrics"}
# Same shape as the S3 layout, so promoting to S3 later is the same idea with a bucket.
def registry_dir(s: Settings) -> Path:
    return s.artifacts_dir / "registry" / embedding_tag(s)


def save_candidate(s: Settings, bundle: dict, metrics: dict, prefix: str = "retrain") -> ModelRef:
    """Store a newly trained model in the registry (not yet serving). Returns its ref."""
    tmp = registry_dir(s) / "_incoming" / "model.joblib"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, tmp)
    version = file_version(tmp, prefix)
    target = registry_dir(s) / version / "model.joblib"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp.replace(target)
    (target.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return ModelRef(version, target, embedding_tag(s), metrics)


def promote_local(s: Settings, version: str) -> None:
    """Make a registry version the one the api serves (atomic pointer swap)."""
    model_dir = registry_dir(s) / version
    if not (model_dir / "model.joblib").exists():
        raise ModelNotFound(f"{version} is not in {registry_dir(s)}")
    metrics_file = model_dir / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None
    pointer = registry_dir(s) / "current.json"
    tmp = pointer.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": version, "metrics": metrics}))
    tmp.replace(pointer)  # readers see the old or the new pointer, never half a file


def _local_ref(s: Settings) -> ModelRef:
    """The registry's current model if one was promoted, otherwise the week-1 baseline."""
    tag = embedding_tag(s)
    pointer = registry_dir(s) / "current.json"
    if pointer.exists():
        current = json.loads(pointer.read_text())
        path = registry_dir(s) / current["version"] / "model.joblib"
        return ModelRef(current["version"], path, tag, current.get("metrics"))
    path = local_model_path(s)
    if not path.exists():
        raise ModelNotFound(f"{path} not found. Run: python -m tickettriage.train")
    metrics_file = path.parent / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None
    return ModelRef(file_version(path), path, tag, metrics)


def _client(s: Settings):
    import boto3

    return boto3.client("s3", region_name=s.aws_region)


def _pointer_key(s: Settings) -> str:
    return f"{s.s3_prefix}/{embedding_tag(s)}/current.json"


def publish(s: Settings, path: Path | None = None, client=None) -> str:
    """Upload the local model to S3 and make it the current one. Returns its version."""
    if not s.s3_bucket:
        raise ValueError("Set S3_BUCKET in .env before publishing.")
    path = path or local_model_path(s)
    if not path.exists():
        raise ModelNotFound(f"{path} not found. Run: python -m tickettriage.train")
    client = client or _client(s)

    version = file_version(path)
    key = f"{s.s3_prefix}/{embedding_tag(s)}/{version}/model.joblib"
    metrics_file = path.parent / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None

    client.upload_file(Filename=str(path), Bucket=s.s3_bucket, Key=key)
    client.put_object(
        Bucket=s.s3_bucket,
        Key=_pointer_key(s),
        Body=json.dumps({"version": version, "key": key, "metrics": metrics}).encode(),
        ContentType="application/json",
    )
    return version


def resolve(s: Settings, client=None, cache_dir: Path | None = None) -> ModelRef:
    """Find the model this service should run, downloading it first when it is in S3."""
    tag = embedding_tag(s)
    if s.model_source == "local":
        return _local_ref(s)

    if s.model_source != "s3":
        raise ValueError(f"MODEL_SOURCE must be 'local' or 's3', got {s.model_source!r}")
    if not s.s3_bucket:
        raise ValueError("MODEL_SOURCE=s3 needs S3_BUCKET to be set.")
    client = client or _client(s)
    try:
        body = client.get_object(Bucket=s.s3_bucket, Key=_pointer_key(s))["Body"].read()
    except Exception as err:  # noqa: BLE001 - boto raises several different error types
        raise ModelNotFound(
            f"No published model at s3://{s.s3_bucket}/{_pointer_key(s)} ({type(err).__name__}). "
            "Run `python -m tickettriage.model_store publish` first."
        ) from err
    pointer = json.loads(body)

    cache_dir = cache_dir or Path(tempfile.gettempdir()) / "tickettriage-models"
    target = cache_dir / pointer["version"] / "model.joblib"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(Bucket=s.s3_bucket, Key=pointer["key"], Filename=str(target))
    return ModelRef(pointer["version"], target, tag, pointer.get("metrics"))


def load_bundle(ref: ModelRef) -> dict:
    return joblib.load(ref.path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Publish the local baseline model to S3.")
    parser.add_argument("command", choices=["publish"])
    parser.parse_args(argv)
    s = get_settings()
    version = publish(s)
    print(f"Published {version} to s3://{s.s3_bucket}/{_pointer_key(s)}")


if __name__ == "__main__":
    main()
