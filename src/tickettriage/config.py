"""Central configuration, read from environment variables (a .env file is loaded if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is only a convenience
    pass

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    artifacts_dir: Path
    seed: int
    dataset_name: str
    text_col: str
    label_col: str
    launch_fraction: float
    embedding_backend: str
    local_embed_model: str
    bedrock_embed_model_id: str
    bedrock_embed_dims: int
    aws_region: str
    database_url: str = "postgresql://tickettriage:change-me-locally@localhost:5432/tickettriage"
    model_source: str = "local"
    auto_route_threshold: float = 0.7
    api_key: str = ""
    s3_bucket: str = ""
    s3_prefix: str = "models"


def get_settings() -> Settings:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        user = quote(os.getenv("POSTGRES_USER", "tickettriage"), safe="")
        password = quote(os.getenv("POSTGRES_PASSWORD", "change-me-locally"), safe="")
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        database = quote(os.getenv("POSTGRES_DB", "tickettriage"), safe="")
        database_url = f"postgresql://{user}:{password}@{host}:{port}/{database}"

    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", ROOT / "data")),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts")),
        seed=int(os.getenv("SEED", "42")),
        dataset_name=os.getenv(
            "DATASET_NAME", "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
        ),
        text_col=os.getenv("TEXT_COL", "instruction"),
        label_col=os.getenv("LABEL_COL", "intent"),
        launch_fraction=float(os.getenv("LAUNCH_FRACTION", "0.75")),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "local").lower(),
        local_embed_model=os.getenv(
            "LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        bedrock_embed_model_id=os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
        bedrock_embed_dims=int(os.getenv("BEDROCK_EMBED_DIMS", "512")),
        aws_region=os.getenv("AWS_REGION", "eu-central-1"),
        database_url=database_url,
        model_source=os.getenv("MODEL_SOURCE", "local").lower(),
        auto_route_threshold=float(os.getenv("AUTO_ROUTE_THRESHOLD", "0.7")),
        api_key=os.getenv("API_KEY", ""),
        s3_bucket=os.getenv("S3_BUCKET", ""),
        s3_prefix=os.getenv("S3_PREFIX", "models").strip("/"),
    )


def embedding_tag(s: Settings) -> str:
    """Folder-safe name that identifies the embedding model.

    Embeddings from different models live in different folders, so they can never be mixed.
    """
    if s.embedding_backend == "bedrock":
        model = s.bedrock_embed_model_id.replace(":", "-")
        return f"bedrock__{model}__{s.bedrock_embed_dims}"
    if s.embedding_backend == "local":
        return "local__" + s.local_embed_model.replace("/", "_")
    raise ValueError(f"EMBEDDING_BACKEND must be 'local' or 'bedrock', got {s.embedding_backend!r}")
