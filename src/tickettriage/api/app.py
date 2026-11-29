"""The TicketTriage prediction service (FastAPI).

Endpoints
  GET  /health   process is up
  GET  /ready    model loaded and database reachable (what a load balancer should check)
  GET  /model    which model version is serving
  POST /predict  classify a ticket, log it, return intent + confidence
  POST /admin/reload  switch to the model the registry points to (no restart)

Run locally:  python -m uvicorn --factory tickettriage.api.app:create_app --reload
"""

from __future__ import annotations

import hmac
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from tickettriage.config import Settings, get_settings

log = logging.getLogger("tickettriage.api")


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000, examples=["Where is my refund?"])
    # Optional tag for simulated traffic (the replay job); live tickets leave it out.
    batch_id: str | None = Field(
        default=None, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$", examples=[None]
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be blank")
        return v


class Candidate(BaseModel):
    intent: str
    probability: float


class PredictResponse(BaseModel):
    prediction_id: int | None
    intent: str
    confidence: float
    auto_routed: bool
    threshold: float
    model_version: str
    top: list[Candidate]
    logged: bool


def build_runtime(s: Settings):
    """Real predictor + database repository (not used in unit tests)."""
    from tickettriage import db
    from tickettriage.api.predictor import build_predictor

    predictor = build_predictor(s)
    db.wait_for_db(s.database_url)
    db.ensure_schema(s.database_url, predictor.dim)
    repo = db.Repository(db.make_pool(s.database_url))
    repo.register_model(predictor.version, predictor.embedding_tag, predictor.metrics)
    return predictor, repo


def create_app(
    settings: Settings | None = None, predictor=None, repo=None, loader=None
) -> FastAPI:
    """loader(current_predictor) -> predictor: how /admin/reload loads the current model."""
    s = settings or get_settings()
    if loader is None:
        def loader(current):
            from tickettriage.api.predictor import build_predictor

            return build_predictor(s, embedder=current.embedder)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO)
        if predictor is None or repo is None:
            app.state.predictor, app.state.repo = build_runtime(s)
        else:
            app.state.predictor, app.state.repo = predictor, repo
        log.info("serving model %s", app.state.predictor.version)
        yield
        close = getattr(app.state.repo, "close", None)
        if close:
            close()

    app = FastAPI(title="TicketTriage", version="0.2.0", lifespan=lifespan)

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if s.api_key and not (x_api_key and hmac.compare_digest(x_api_key, s.api_key)):
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(response: Response) -> dict:
        db_ok = app.state.repo.ping()
        if not db_ok:
            response.status_code = 503
        return {"ready": db_ok, "model_version": app.state.predictor.version, "database": db_ok}

    @app.get("/model")
    def model() -> dict:
        p = app.state.predictor
        return {
            "version": p.version,
            "embedding_tag": p.embedding_tag,
            "intents": p.n_labels,
            "auto_route_threshold": p.threshold,
        }

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
    def predict(req: PredictRequest) -> PredictResponse:
        started = time.perf_counter()
        p = app.state.predictor
        pred = p.predict(req.text)
        auto_routed = pred.confidence >= p.threshold
        latency = time.perf_counter() - started

        prediction_id, logged = None, False
        try:
            prediction_id = app.state.repo.log_prediction(
                text=req.text,
                embedding=pred.embedding,
                intent=pred.intent,
                confidence=pred.confidence,
                auto_routed=auto_routed,
                model_version=p.version,
                latency_ms=latency * 1000,
                batch_id=req.batch_id,
            )
            logged = True
        except Exception:  # noqa: BLE001 - a logging problem must not break the answer
            log.exception("could not log prediction")

        return PredictResponse(
            prediction_id=prediction_id,
            intent=pred.intent,
            confidence=round(pred.confidence, 4),
            auto_routed=auto_routed,
            threshold=p.threshold,
            model_version=p.version,
            top=[Candidate(intent=i, probability=round(pr, 4)) for i, pr in pred.top],
            logged=logged,
        )

    @app.post("/admin/reload", dependencies=[Depends(require_api_key)])
    def reload_model() -> dict:
        """Load the model the registry currently points to, without a restart.

        Called by the retraining job after a promotion. Requests in flight keep the old model;
        the swap is a single assignment, so every request sees one complete model.
        """
        old = app.state.predictor
        new = loader(old)
        if new.version == old.version:
            return {"reloaded": False, "version": old.version}
        app.state.repo.register_model(new.version, new.embedding_tag, new.metrics)
        app.state.predictor = new
        log.info("reloaded: %s -> %s", old.version, new.version)
        return {"reloaded": True, "previous": old.version, "version": new.version}

    return app
