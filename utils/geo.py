import math
import random
from typing import List, Tuple

from sqlalchemy.orm import Session

from db.models import LandParcel

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance in kilometers between two points
    on the earth (specified in decimal degrees).
    """
    # convert decimal degrees to radians
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])

    # haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    r = 6371  # Radius of earth in kilometers
    return c * r

def find_parcels_in_radius(db: Session, center_lat: float, center_lon: float, radius_km: float) -> List[LandParcel]:
    """
    Find all land parcels within a given radius (km) of a center coordinate.
    """
    all_parcels = db.query(LandParcel).all()
    affected_parcels = []
    
    for parcel in all_parcels:
        dist = haversine(center_lat, center_lon, parcel.latitude, parcel.longitude)
        if dist <= radius_km:
            affected_parcels.append(parcel)
            
    return affected_parcels

def generate_intrusion_point(center_lat: float, center_lon: float, spread_km: float = 2.0) -> Tuple[float, float]:
    """
    Generate a random coordinate near a given center point (village center)
    within an approximate spread radius.
    """
    # 1 degree of latitude is ~111 km
    lat_offset = (random.uniform(-1, 1) * spread_km) / 111.0
    lon_offset = (random.uniform(-1, 1) * spread_km) / (111.0 * math.cos(math.radians(center_lat)))
    
    return center_lat + lat_offset, center_lon + lon_offset
