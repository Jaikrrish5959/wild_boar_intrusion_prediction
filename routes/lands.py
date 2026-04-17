from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List

from db.connection import get_db
from db import models
import schemas

router = APIRouter(prefix="/lands", tags=["Land Parcels"])

@router.post("/", response_model=schemas.LandParcelOut)
def add_land(land: schemas.LandParcelCreate, db: Session = Depends(get_db)):
    # Check if farmer exists
    farmer = db.query(models.Farmer).filter(models.Farmer.id == land.farmer_id).first()
    if not farmer:
        raise HTTPException(status_code=404, detail="Farmer not found")
        
    db_land = models.LandParcel(**land.model_dump())
    db.add(db_land)
    db.commit()
    db.refresh(db_land)
    return db_land

@router.get("/", response_model=List[schemas.LandParcelOut])
def get_lands(db: Session = Depends(get_db)):
    return db.query(models.LandParcel).all()

@router.put("/{land_id}", response_model=schemas.LandParcelOut)
def update_land(land_id: int, updates: schemas.LandParcelUpdate, db: Session = Depends(get_db)):
    db_land = db.query(models.LandParcel).filter(models.LandParcel.id == land_id).first()
    if not db_land:
        raise HTTPException(status_code=404, detail="Land parcel not found")
        
    update_data = updates.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(db_land, key, value)
        
    db.commit()
    db.refresh(db_land)
    return db_land
