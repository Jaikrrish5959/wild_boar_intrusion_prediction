import logging
import os
import random
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd

from schemas import IntrusionFeatures

log = logging.getLogger("boar_api.ml")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "boar_model.pkl")

# Global state
_model: Any = None

def load_model() -> None:
    """Load the joblib-persisted sklearn Pipeline from disk."""
    global _model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found. "
            "Run `python train_model.py` to regenerate it and ensure it's in the ml/ folder."
        )
    log.info("Loading model from '%s' \u2026", MODEL_PATH)
    _model = joblib.load(MODEL_PATH)
    log.info("\u2705  Model loaded successfully.")

def is_model_loaded() -> bool:
    return _model is not None

def predict(features: IntrusionFeatures) -> float:
    """Run the sklearn pipeline and return P(intrusion=1)."""
    if _model is None:
        raise RuntimeError("Model not loaded.")
    row = pd.DataFrame([features.model_dump()])
    proba: float = _model.predict_proba(row)[0][1]
    return float(np.clip(proba, 0.0, 1.0))

_HIGH_RISK_CROP_STAGES = ["Harvest", "Seedling"]
_CROP_TYPES            = ["Paddy", "Corn", "Cotton"]

def build_simulation_features(hour: int | None = None) -> IntrusionFeatures:
    """
    Build a realistic high-risk feature set for the simulation endpoint.
    Uses the *current* system hour and randomises other fields.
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
