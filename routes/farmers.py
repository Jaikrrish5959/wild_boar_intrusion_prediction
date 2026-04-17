from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List

from db.connection import get_db
from db import models
import schemas

router = APIRouter(prefix="/farmers", tags=["Farmers"])

@router.post("/", response_model=schemas.FarmerOut)
def register_farmer(farmer: schemas.FarmerCreate, db: Session = Depends(get_db)):
    db_farmer = models.Farmer(**farmer.model_dump())
    db.add(db_farmer)
    db.commit()
    db.refresh(db_farmer)
    return db_farmer

@router.get("/", response_model=List[schemas.FarmerOut])
def get_farmers(db: Session = Depends(get_db)):
    return db.query(models.Farmer).all()
