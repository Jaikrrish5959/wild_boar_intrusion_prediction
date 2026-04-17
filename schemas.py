from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --- ML Schemas ---

class IntrusionFeatures(BaseModel):
    """Input schema for machine learning prediction."""

    time_of_day: int = Field(..., ge=0, le=23)
    forest_proximity_km: float = Field(..., ge=0.0, le=5.0)
    crop_type: str = Field(...)
    crop_stage: str = Field(...)
    water_usage_level: str = Field(...)
    temperature_c: float = Field(..., ge=10.0, le=45.0)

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

class EnhancedPredictionRequest(IntrusionFeatures):
    """Prediction request that optionally includes geospatial data."""
    latitude: Optional[float] = None
    longitude: Optional[float] = None


# --- DB Schemas ---

class FarmerBase(BaseModel):
    name: str
    phone_number: str
    land_size_acres: float

class FarmerCreate(FarmerBase):
    pass

class FarmerOut(FarmerBase):
    id: int
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class LandParcelBase(BaseModel):
    latitude: float
    longitude: float
    zone_name: str
    crop_type: str
    crop_stage: str

class LandParcelCreate(LandParcelBase):
    farmer_id: int

class LandParcelUpdate(BaseModel):
    crop_type: Optional[str] = None
    crop_stage: Optional[str] = None

class LandParcelOut(LandParcelBase):
    id: int
    farmer_id: int
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)
