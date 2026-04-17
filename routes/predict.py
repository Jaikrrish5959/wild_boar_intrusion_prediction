import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from db.connection import get_db
import schemas
from ml.predictor import predict, IntrusionFeatures
from utils.geo import find_parcels_in_radius
from utils.sms import notify_affected_farmers

router = APIRouter(tags=["Prediction"])
log = logging.getLogger("boar_api.predict")

ALERT_THRESHOLD = 0.70
INTRUSION_RADIUS_KM = 1.0  # 1km radius for manual geo-predictions

@router.post("/predict")
def predict_intrusion(request: schemas.EnhancedPredictionRequest, db: Session = Depends(get_db)):
    """
    Predict intrusion risk. If latitude/longitude are provided and risk > 0.70,
    it automatically triggers a geo-aware SMS alert pipeline to affected farmers.
    """
    try:
        # Extract ML features safely
        ml_features = IntrusionFeatures(**request.model_dump(exclude={"latitude", "longitude"}))
        prob = predict(ml_features)
        triggered = prob > ALERT_THRESHOLD

        log.info("POST /predict -> prob=%.4f alert=%s", prob, triggered)

        response = {
            "probability_of_intrusion": round(prob, 4),
            "alert_triggered": triggered,
            "threshold": ALERT_THRESHOLD,
            "geo_aware_mode": False
        }

        # If geo-coordinates are provided and an alert is triggered
        if request.latitude is not None and request.longitude is not None:
            response["geo_aware_mode"] = True
            affected_parcels = []
            notified_farmers = {}
            
            if triggered:
                affected_parcels = find_parcels_in_radius(db, request.latitude, request.longitude, INTRUSION_RADIUS_KM)
                if affected_parcels:
                    notified_farmers = notify_affected_farmers(
                        db, affected_parcels, prob, request.latitude, request.longitude
                    )
            
            response["affected_parcels_count"] = len(affected_parcels)
            response["notified_farmers"] = notified_farmers

        return response
    except Exception as exc:
        log.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
