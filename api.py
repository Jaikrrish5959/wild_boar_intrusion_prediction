"""
api.py — Wild Boar Intrusion Prediction API
============================================
Run:  uvicorn api:app --reload --port 8000

Endpoints:
  POST /predict          → pass feature JSON, get probability + alert flag
  GET  /trigger-alert    → manual simulation with current time
  GET  /health           → liveness check
  GET  /docs             → interactive Swagger UI (auto-generated)

Environment variables required for SMS:
  TWILIO_ACCOUNT_SID
  TWILIO_AUTH_TOKEN
  TWILIO_FROM_NUMBER

Copy .env.example to .env and fill in your credentials, or export them
directly in your shell before running uvicorn.
"""

from __future__ import annotations

import logging
import os
import random
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

# ── env & logging ─────────────────────────────────────────────────────────────
load_dotenv()   # reads .env if present; silently ignored if file absent
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("boar_api")

# ── constants ─────────────────────────────────────────────────────────────────
MODEL_PATH          = "boar_model.pkl"
ALERT_THRESHOLD     = 0.70
ALERT_RECIPIENT     = "+916382820132"   # user's verified number
SCHEDULER_INTERVAL  = 3600             # seconds (1 hour)

# ── global state ──────────────────────────────────────────────────────────────
_model: Any = None   # loaded on startup


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — Pydantic schema                                        ║
# ╚══════════════════════════════════════════════════════════════════════╝

class IntrusionFeatures(BaseModel):
    """Input schema matching the training dataset exactly."""

    time_of_day: int = Field(
        ..., ge=0, le=23, description="Hour of the day (0–23)"
    )
    forest_proximity_km: float = Field(
        ..., ge=0.0, le=5.0, description="Distance to nearest forest edge in km"
    )
    crop_type: str = Field(
        ..., description="One of: Paddy, Corn, Cotton"
    )
    crop_stage: str = Field(
        ..., description="One of: Seedling, Vegetative, Milky, Harvest"
    )
    water_usage_level: str = Field(
        ..., description="One of: Low, Medium, High"
    )
    temperature_c: float = Field(
        ..., ge=10.0, le=45.0, description="Ambient temperature in °C"
    )

    # ── validators ────────────────────────────────────────────────────────
    @field_validator("crop_type")
    @classmethod
    def validate_crop_type(cls, v: str) -> str:
        allowed = {"Paddy", "Corn", "Cotton"}
        if v not in allowed:
            raise ValueError(f"crop_type must be one of {allowed}, got '{v}'")
        return v

    @field_validator("crop_stage")
    @classmethod
    def validate_crop_stage(cls, v: str) -> str:
        allowed = {"Seedling", "Vegetative", "Milky", "Harvest"}
        if v not in allowed:
            raise ValueError(f"crop_stage must be one of {allowed}, got '{v}'")
        return v

    @field_validator("water_usage_level")
    @classmethod
    def validate_water_level(cls, v: str) -> str:
        allowed = {"Low", "Medium", "High"}
        if v not in allowed:
            raise ValueError(f"water_usage_level must be one of {allowed}, got '{v}'")
        return v

    model_config = {"json_schema_extra": {
        "example": {
            "time_of_day": 22,
            "forest_proximity_km": 0.4,
            "crop_type": "Corn",
            "crop_stage": "Harvest",
            "water_usage_level": "High",
            "temperature_c": 34.5,
        }
    }}


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — Twilio SMS alert                                       ║
# ╚══════════════════════════════════════════════════════════════════════╝

def send_sms_alert(probability: float, crop: str, proximity: float) -> bool:
    """
    Sends a Twilio SMS alert if probability > ALERT_THRESHOLD.
    Credentials are loaded from environment variables.
    Returns True if the SMS was dispatched, False otherwise.
    """
    if probability <= ALERT_THRESHOLD:
        log.info("SMS skipped — probability %.2f ≤ threshold %.2f", probability, ALERT_THRESHOLD)
        return False

    account_sid  = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token   = os.getenv("TWILIO_AUTH_TOKEN")
    from_number  = os.getenv("TWILIO_FROM_NUMBER")

    if not all([account_sid, auth_token, from_number]):
        log.warning("Twilio credentials not set — SMS cannot be sent. "
                    "Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER.")
        return False

    try:
        from twilio.rest import Client  # lazy import; avoids hard dep if creds absent

        pct_str = f"{probability * 100:.1f}"
        message_body = (
            f"URGENT: Wild Boar Intrusion Risk is High ({pct_str}%). "
            f"Crop: {crop}, Forest Proximity: {proximity}km. "
            f"Deploy deterrents."
        )

        client = Client(account_sid, auth_token)
        msg = client.messages.create(
            body=message_body,
            from_=from_number,
            to=ALERT_RECIPIENT,      # hardcoded per REQUIREMENTS
        )
        log.info("📲  SMS sent → SID: %s | To: %s | Body: %s",
                 msg.sid, ALERT_RECIPIENT, message_body)
        return True

    except Exception as exc:
        log.error("Twilio error: %s", exc, exc_info=True)
        return False


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — Model helpers                                          ║
# ╚══════════════════════════════════════════════════════════════════════╝

def _load_model(path: str = MODEL_PATH) -> Any:
    """Load the joblib-persisted sklearn Pipeline from disk."""
    log.info("Loading model from '%s' …", path)
    pipeline = joblib.load(path)
    log.info("✅  Model loaded successfully.")
    return pipeline


def _predict(features: IntrusionFeatures) -> float:
    """Run the sklearn pipeline and return P(intrusion=1)."""
    if _model is None:
        raise RuntimeError("Model not loaded.")
    row = pd.DataFrame([features.model_dump()])
    proba: float = _model.predict_proba(row)[0][1]
    return float(np.clip(proba, 0.0, 1.0))


# ── simulation helper ─────────────────────────────────────────────────────────
_HIGH_RISK_CROP_STAGES = ["Harvest", "Seedling"]
_CROP_TYPES            = ["Paddy", "Corn", "Cotton"]


def _build_simulation_features(hour: int | None = None) -> IntrusionFeatures:
    """
    Build a realistic high-risk feature set for the simulation endpoint.
    Uses the *current* system hour and randomises other fields within
    high-risk ranges so the model still has to earn its result.
    """
    if hour is None:
        hour = datetime.now().hour

    return IntrusionFeatures(
        time_of_day          = hour,
        forest_proximity_km  = round(random.uniform(0.1, 0.8), 2),   # near forest
        crop_type            = random.choice(_CROP_TYPES),
        crop_stage           = random.choice(_HIGH_RISK_CROP_STAGES),
        water_usage_level    = "High",
        temperature_c        = round(random.uniform(28.0, 40.0), 1), # warm night
    )


def _run_simulation(label: str = "scheduled") -> dict:
    """Core simulation logic used by both GET /trigger-alert and the scheduler."""
    features  = _build_simulation_features()
    prob      = _predict(features)
    triggered = prob > ALERT_THRESHOLD

    log.info("[%s] Simulation → hour=%d, crop=%s, stage=%s, prox=%.2f, prob=%.4f, alert=%s",
             label,
             features.time_of_day,
             features.crop_type,
             features.crop_stage,
             features.forest_proximity_km,
             prob,
             triggered)

    sms_sent = False
    if triggered:
        sms_sent = send_sms_alert(prob, features.crop_type, features.forest_proximity_km)

    return {
        "simulated_features":       features.model_dump(),
        "probability_of_intrusion": round(prob, 4),
        "alert_triggered":          triggered,
        "sms_sent":                 sms_sent,
        "threshold":                ALERT_THRESHOLD,
        "timestamp":                datetime.now().isoformat(),
    }


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — Scheduler                                              ║
# ╚══════════════════════════════════════════════════════════════════════╝

scheduler = BackgroundScheduler(timezone="UTC")


def _hourly_job() -> None:
    """Runs on the APScheduler background thread every SCHEDULER_INTERVAL seconds."""
    log.info("⏰  Hourly scheduler tick — running farm simulation …")
    try:
        result = _run_simulation(label="scheduler")
        log.info("⏰  Scheduler result: prob=%.4f alert=%s sms=%s",
                 result["probability_of_intrusion"],
                 result["alert_triggered"],
                 result["sms_sent"])
    except Exception as exc:
        log.error("Scheduler job failed: %s", exc, exc_info=True)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 5 — FastAPI app                                            ║
# ╚══════════════════════════════════════════════════════════════════════╝

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model + start scheduler.  Shutdown: stop scheduler."""
    global _model

    # ── startup ──────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found. "
            "Run `python data_generation.py` then `python train_model.py` first."
        )
    _model = _load_model(MODEL_PATH)

    scheduler.add_job(
        _hourly_job,
        trigger="interval",
        seconds=SCHEDULER_INTERVAL,
        id="hourly_simulation",
        replace_existing=True,
    )
    scheduler.start()
    log.info("⏰  APScheduler started — interval: %ds", SCHEDULER_INTERVAL)

    yield

    # ── shutdown ─────────────────────────────────────────────────────────
    scheduler.shutdown(wait=False)
    log.info("APScheduler stopped.")


app = FastAPI(
    title="🐗 Wild Boar Intrusion Prediction API",
    description=(
        "Predicts the likelihood of wild boar intrusion into farmland based on "
        "ethological features (time, crop type/stage, forest proximity, water "
        "usage, temperature). Triggers a Twilio SMS alert when risk exceeds 70%."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health() -> dict:
    """Liveness check."""
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", tags=["Prediction"])
def predict(features: IntrusionFeatures) -> dict:
    """
    **POST /predict**

    Accepts a JSON body matching `IntrusionFeatures` and returns:
    - `probability_of_intrusion`: float in [0, 1]
    - `alert_triggered`: true if probability > 0.70
    - `sms_sent`: true if Twilio credentials are present and SMS was dispatched

    Example curl:

    ```bash
    curl -X POST http://localhost:8000/predict \\
      -H "Content-Type: application/json" \\
      -d '{"time_of_day":22,"forest_proximity_km":0.4,"crop_type":"Corn",
           "crop_stage":"Harvest","water_usage_level":"High","temperature_c":34.5}'
    ```
    """
    try:
        prob      = _predict(features)
        triggered = prob > ALERT_THRESHOLD

        log.info("POST /predict → prob=%.4f alert=%s", prob, triggered)

        sms_sent = False
        if triggered:
            sms_sent = send_sms_alert(prob, features.crop_type, features.forest_proximity_km)

        return {
            "probability_of_intrusion": round(prob, 4),
            "alert_triggered":          triggered,
            "sms_sent":                 sms_sent,
            "threshold":                ALERT_THRESHOLD,
        }

    except Exception as exc:
        log.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/trigger-alert", tags=["Simulation"])
def trigger_alert() -> dict:
    """
    **GET /trigger-alert**

    Real-time simulation endpoint. Captures the current system hour,
    generates a realistic high-risk farm scenario, runs it through the
    model, and fires an SMS if probability > 0.70.

    Useful for manual testing without crafting a full JSON payload.
    """
    try:
        return _run_simulation(label="manual")
    except Exception as exc:
        log.error("Simulation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/", tags=["System"])
def root() -> FileResponse:
    """Serve the dashboard UI."""
    return FileResponse("dashboard.html")


@app.get("/api-info", tags=["System"])
def api_info() -> dict:
    """API info and documentation links."""
    return {
        "message": "🐗 Wild Boar Intrusion API is running.",
        "docs":    "/docs",
        "predict": "POST /predict",
        "simulate":"GET  /trigger-alert",
    }
