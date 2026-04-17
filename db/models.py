from datetime import datetime
from typing import Optional

from sqlalchemy import Float, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class Farmer(Base):
    __tablename__ = "farmers"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String, index=True)
    phone_number: Mapped[str] = mapped_column(String, unique=True, index=True)
    land_size_acres: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    land_parcels: Mapped[list["LandParcel"]] = relationship(back_populates="farmer")
    alert_logs: Mapped[list["AlertLog"]] = relationship(back_populates="farmer")


class LandParcel(Base):
    __tablename__ = "land_parcels"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    farmer_id: Mapped[int] = mapped_column(ForeignKey("farmers.id"))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    zone_name: Mapped[str] = mapped_column(String)
    crop_type: Mapped[str] = mapped_column(String)
    crop_stage: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    farmer: Mapped["Farmer"] = relationship(back_populates="land_parcels")
    alert_logs: Mapped[list["AlertLog"]] = relationship(back_populates="land_parcel")


class AlertLog(Base):
    __tablename__ = "alert_logs"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    farmer_id: Mapped[int] = mapped_column(ForeignKey("farmers.id"))
    land_parcel_id: Mapped[int] = mapped_column(ForeignKey("land_parcels.id"))
    probability: Mapped[float] = mapped_column(Float)
    intrusion_lat: Mapped[float] = mapped_column(Float)
    intrusion_lon: Mapped[float] = mapped_column(Float)
    sms_sent: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    farmer: Mapped["Farmer"] = relationship(back_populates="alert_logs")
    land_parcel: Mapped["LandParcel"] = relationship(back_populates="alert_logs")
