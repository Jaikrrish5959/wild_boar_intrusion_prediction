import logging
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from db.connection import get_db
from ml.predictor import build_simulation_features, predict
from utils.geo import generate_intrusion_point, find_parcels_in_radius
from utils.sms import notify_affected_farmers

router = APIRouter(tags=["Simulation"])
log = logging.getLogger("boar_api.simulate")

ALERT_THRESHOLD = 0.70
VILLAGE_CENTER_LAT = 11.0168
VILLAGE_CENTER_LON = 76.9558
SIMULATION_SPREAD_KM = 2.0  # Simulate intrusions within 2km of center
INTRUSION_RADIUS_KM = 0.8  # The affected area radius

def run_geo_simulation(db: Session, label: str = "manual"):
    """Core geo-aware simulation logic."""
    features = build_simulation_features()
    prob = predict(features)
    triggered = prob > ALERT_THRESHOLD

    # Always generate a point to show in simulation
    intrus_lat, intrus_lon = generate_intrusion_point(VILLAGE_CENTER_LAT, VILLAGE_CENTER_LON, SIMULATION_SPREAD_KM)

    log.info("[%s] Geo-Simulation -> prob=%.4f, alert=%s", label, prob, triggered)

    affected_parcels = []
    notified_farmers = {}

    if triggered:
        affected_parcels = find_parcels_in_radius(db, intrus_lat, intrus_lon, INTRUSION_RADIUS_KM)
        log.info("[%s] Found %d affected land parcels in zone.", label, len(affected_parcels))
        if affected_parcels:
            notified_farmers = notify_affected_farmers(db, affected_parcels, prob, intrus_lat, intrus_lon)

    return {
        "simulated_features": features.model_dump(),
        "probability_of_intrusion": round(prob, 4),
        "alert_triggered": triggered,
        "intrusion_location": {"latitude": intrus_lat, "longitude": intrus_lon, "radius_km": INTRUSION_RADIUS_KM},
        "affected_parcels_count": len(affected_parcels),
        "notified_farmers": notified_farmers,
        "threshold": ALERT_THRESHOLD,
        "timestamp": datetime.now().isoformat(),
    }

@router.get("/trigger-alert")
def trigger_alert(db: Session = Depends(get_db)):
    """
    Real-time geo-aware simulation endpoint.
    Generates realistic high-risk features and a synthetic location.
    If risk > 70%, it finds nearby farms and texts those specific farmers.
    """
    try:
        return run_geo_simulation(db, label="manual")
    except Exception as exc:
        log.error("Simulation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
