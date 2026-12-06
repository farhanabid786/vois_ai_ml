from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "water_potability_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "model_metrics.json"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
DISCLAIMER = (
    "Educational screening estimate only. This model is not a laboratory test "
    "and cannot establish that water is safe to drink."
)

app = FastAPI(title="AquaLens Water Quality API", version="1.0.0")
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]
allowed_origin_regex = os.getenv("CORS_ORIGIN_REGEX") or None
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=allowed_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class WaterSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ph: float = Field(ge=0, le=14, description="pH (0–14)")
    Hardness: float = Field(ge=0)
    Solids: float = Field(ge=0)
    Chloramines: float = Field(ge=0)
    Sulfate: float = Field(ge=0)
    Conductivity: float = Field(ge=0)
    Organic_carbon: float = Field(ge=0)
    Trihalomethanes: float = Field(ge=0)
    Turbidity: float = Field(ge=0)


@app.get("/")
def root() -> dict:
    return {
        "service": app.title,
        "status": "online",
        "message": "The AquaLens water-quality prediction API is running.",
        "model_available": MODEL_PATH.exists(),
        "links": {
            "health": "/health",
            "api_docs": "/docs",
            "project_summary": "/api/summary",
            "prediction": {"method": "POST", "path": "/api/predict"},
        },
    }


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="The trained model is not available yet.")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/api/summary")
def summary() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Train the model before requesting project results.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
def predict(sample: WaterSample) -> dict:
    model = load_model()
    row = pd.DataFrame([sample.model_dump()], columns=FEATURES)
    probabilities = model.predict_proba(row)[0]
    selected_model = "Random Forest"
    decision_threshold = 0.5
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        selected_model = metrics.get("selected_model", selected_model)
        decision_threshold = float(metrics.get("cv", {}).get("decision_threshold", 0.5))
    prediction = int(probabilities[1] >= decision_threshold)
    return {
        "prediction": prediction,
        "label": "Likely potable" if prediction == 1 else "Likely non-potable",
        "probability": float(probabilities[prediction]),
        "decision_threshold": decision_threshold,
        "model": selected_model,
        "disclaimer": DISCLAIMER,
    }
