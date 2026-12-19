"""FastAPI service: GET /health and POST /predict (DEP-01, owner: Chaima).

Run locally:   uvicorn api.main:app --reload
In Docker:     docker build -t tunis-heat-api . && docker run -p 8000:8000 tunis-heat-api
Docs:          http://localhost:8000/docs
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src import serving

app = FastAPI(
    title="Tunis heat forecast API",
    version="0.1.0",
    description="Next-day maximum temperature and heat-alert probability for Tunis "
    "(Open-Meteo reanalysis; not an official weather service).",
)

_MODEL = serving.load_models()


def get_model():
    return _MODEL


def get_history_provider():
    """Dependency so tests can replace the network call with fake data."""
    return serving.get_history


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: Literal["tunis", "tozeur", "sfax"] = Field(examples=["tunis"])
    as_of_date: date | None = Field(
        default=None,
        description="Last observed day used. The forecast is for as_of_date + 1. "
        "Default: latest complete day.",
        examples=["2026-07-15"],
    )


class PredictResponse(BaseModel):
    city: str
    as_of_date: date
    target_date: date
    tmax_pred_c: float
    climatology_c: float | None = Field(description="null while the dummy model is served")
    heat_alert_prob: float = Field(ge=0, le=1)
    heat_alert: bool
    alert_threshold_c: float
    model_version: str
    generated_at: str


class HealthResponse(BaseModel):
    status: str
    model_version: str


@app.get("/health", response_model=HealthResponse)
def health(model: Annotated[object, Depends(get_model)]):
    return {"status": "ok", "model_version": model.version}


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={422: {"description": "Invalid city or date"}, 503: {"description": "Data source unreachable"}},
)
def predict(
    req: PredictRequest,
    model: Annotated[object, Depends(get_model)],
    history_provider: Annotated[object, Depends(get_history_provider)],
):
    try:
        city, as_of = serving.validate_request(req.city, req.as_of_date)
        history = history_provider(city, as_of)
        return serving.make_prediction(city, as_of, history, model)
    except serving.InvalidRequest as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except serving.DataUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Data source unavailable: {str(exc)[:200]}") from exc
