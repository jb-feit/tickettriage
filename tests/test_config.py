from tickettriage.config import get_settings


def test_database_url_is_built_from_postgres_variables(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_USER", "me")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/word")  # special characters must be escaped
    monkeypatch.setenv("POSTGRES_HOST", "db")
    monkeypatch.setenv("POSTGRES_DB", "tt")
    assert get_settings().database_url == "postgresql://me:p%40ss%2Fword@db:5432/tt"


def test_explicit_database_url_wins(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://x:y@host/db")
    assert get_settings().database_url == "postgresql://x:y@host/db"


def test_week2_defaults(monkeypatch):
    for name in ("MODEL_SOURCE", "AUTO_ROUTE_THRESHOLD", "API_KEY", "S3_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    s = get_settings()
    assert s.model_source == "local" and s.auto_route_threshold == 0.7 and s.api_key == ""
