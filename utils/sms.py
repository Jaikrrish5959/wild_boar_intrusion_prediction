import logging
import os
from typing import List

from sqlalchemy.orm import Session

from db.models import AlertLog, LandParcel

log = logging.getLogger("boar_api.sms")

def send_targeted_alert(phone: str, zone_name: str, probability: float) -> bool:
    """
    Sends a Twilio SMS to a specific farmer notifying them of intrusion risk in their zone.
    """
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_FROM_NUMBER")

    if not all([account_sid, auth_token, from_number]):
        log.warning("Twilio credentials not set. SMS to %s skipped.", phone)
        return False

    try:
        from twilio.rest import Client

        pct_str = f"{probability * 100:.1f}"
        message_body = (
            f"\u26a0\ufe0f Wild boar intrusion risk detected near your land (Zone: {zone_name}). "
            f"Risk: {pct_str}%. Take precautions."
        )

        client = Client(account_sid, auth_token)
        msg = client.messages.create(
            body=message_body,
            from_=from_number,
            to=phone,
        )
        log.info("\ud83d\udcf2  Targeted SMS sent -> SID: %s | To: %s | Zone: %s", msg.sid, phone, zone_name)
        return True
    except Exception as exc:
        log.error("Twilio error sending to %s: %s", phone, exc)
        return False

def notify_affected_farmers(db: Session, affected_parcels: List[LandParcel], probability: float, intrusion_lat: float, intrusion_lon: float) -> dict:
    """
    Given a list of affected parcels, find unique farmers, send SMS, and log to DB.
    """
    notified_farmers = {}
    
    for parcel in affected_parcels:
        farmer = parcel.farmer
        # Only notify each farmer once per intrusion event, taking the first affected zone found
        if farmer.id not in notified_farmers:
            sms_sent = send_targeted_alert(farmer.phone_number, parcel.zone_name, probability)
            notified_farmers[farmer.id] = {
                "name": farmer.name,
                "phone": farmer.phone_number,
                "zone_name": parcel.zone_name,
                "sms_sent": sms_sent
            }
            
            # Log the alert
            alert_log = AlertLog(
                farmer_id=farmer.id,
                land_parcel_id=parcel.id,
                probability=probability,
                intrusion_lat=intrusion_lat,
                intrusion_lon=intrusion_lon,
                sms_sent=sms_sent
            )
            db.add(alert_log)
            
    db.commit()
    return notified_farmers
