import pickle
from pathlib import Path
from typing import List

import fastapi
import pandas as pd
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, validator

from challenge.model import DelayModel


VALID_OPERAS = {
    "Aerolineas Argentinas", "Aeromexico", "Air Canada", "Air France",
    "Alitalia", "American Airlines", "Austral", "Avianca",
    "British Airways", "Copa Air", "Delta Air", "Gol Trans",
    "Grupo LATAM", "Iberia", "JetSmart SPA", "K.L.M.", "Lacsa",
    "Latin American Wings", "Oceanair Linhas Aereas",
    "Plus Ultra Lineas Aereas", "Qantas Airways", "Sky Airline",
    "United Airlines",
}

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "data.csv"
MODEL_CACHE = ROOT / "model.pkl"


class Flight(BaseModel):
    OPERA: str
    TIPOVUELO: str
    MES: int

    @validator("OPERA")
    def _opera(cls, v):
        if v not in VALID_OPERAS:
            raise ValueError(v)
        return v

    @validator("TIPOVUELO")
    def _tipovuelo(cls, v):
        if v not in ("I", "N"):
            raise ValueError(v)
        return v

    @validator("MES")
    def _mes(cls, v):
        if not 1 <= v <= 12:
            raise ValueError(v)
        return v


class FlightsRequest(BaseModel):
    flights: List[Flight]


def _load_model():
    m = DelayModel()
    if MODEL_CACHE.exists():
        with open(MODEL_CACHE, "rb") as f:
            m._model = pickle.load(f)
        return m

    data = pd.read_csv(DATA_PATH, low_memory=False)
    features, target = m.preprocess(data, target_column="delay")
    m.fit(features, target)
    try:
        with open(MODEL_CACHE, "wb") as f:
            pickle.dump(m._model, f)
    except OSError:
        pass
    return m


app = fastapi.FastAPI()
model = _load_model()


@app.exception_handler(RequestValidationError)
async def _bad_request(request, exc):
    return JSONResponse(status_code=400, content={"detail": exc.errors()})


@app.get("/health", status_code=200)
async def get_health() -> dict:
    return {"status": "OK"}


@app.post("/predict", status_code=200)
async def post_predict(payload: FlightsRequest) -> dict:
    df = pd.DataFrame([f.dict() for f in payload.flights])
    features = model.preprocess(df)
    return {"predict": model.predict(features)}
