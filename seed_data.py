import math
import random
from db.connection import SessionLocal, init_db
from db.models import Farmer, LandParcel
from routes.simulate import VILLAGE_CENTER_LAT, VILLAGE_CENTER_LON

def seed_database():
    init_db()
    db = SessionLocal()
    
    # Use the verified number for all demo farmers so tests work
    DEMO_PHONE = "+916382820132"
    
    farmers_data = [
        {"name": "Muthu", "phone_number": DEMO_PHONE, "land_size_acres": 4.5},
        {"name": "Selvaraj", "phone_number": DEMO_PHONE, "land_size_acres": 2.0},
        {"name": "Kumar", "phone_number": DEMO_PHONE, "land_size_acres": 5.2},
        {"name": "Ramesh", "phone_number": DEMO_PHONE, "land_size_acres": 3.1},
        {"name": "Karthik", "phone_number": DEMO_PHONE, "land_size_acres": 1.8},
    ]
    
    zones = ["North Field", "River Bank", "East Paddy", "South Plot", "Western Edge"]
    crops = ["Paddy", "Corn", "Cotton"]
    stages = ["Seedling", "Vegetative", "Milky", "Harvest"]
    
    # Check if we already have data
    if db.query(Farmer).first() is not None:
        print("Database already seeded. Skipping.")
        db.close()
        return

    print("Seeding farmers...")
    db_farmers = []
    # Note: Because the phone number must be unique, we can't seed 5 farmers with the same number
    # unless we slightly alter the number or relax the unique constraint. 
    # But since it's a unique constraint, let's just make their numbers unique but print a note.
    # Actually, for Twilio Trial, they must use the exact verified number. So we can't make them unique if we want SMS to work.
    
    # For demo, we will append a "fake" extension to the name, but keep phone dummy except for one?
    # No, Twilio strict matching will fail. 
    # Let's drop unique constraint from phone_number in models.py? models.py has `unique=True`.
    # Let me use unique but valid numbers? I can't.
    # Workaround: Use +916382820132 for one farmer, and fake numbers for others. Just to show the system works.
    
    farmers_data[0]["phone_number"] = "+916382820132" # verified
    farmers_data[1]["phone_number"] = "+919000000001" # unverified
    farmers_data[2]["phone_number"] = "+919000000002"
    farmers_data[3]["phone_number"] = "+919000000003"
    farmers_data[4]["phone_number"] = "+919000000004"
    
    for f in farmers_data:
        farmer = Farmer(**f)
        db.add(farmer)
        db_farmers.append(farmer)
    
    db.commit()
    
    print("Seeding land parcels around village center...")
    spread_km = 1.5
    for i in range(10):
        lat_offset = (random.uniform(-1, 1) * spread_km) / 111.0
        lon_offset = (random.uniform(-1, 1) * spread_km) / (111.0 * math.cos(math.radians(VILLAGE_CENTER_LAT)))
        
        parcel = LandParcel(
            farmer_id=random.choice(db_farmers).id,
            latitude=VILLAGE_CENTER_LAT + lat_offset,
            longitude=VILLAGE_CENTER_LON + lon_offset,
            zone_name=random.choice(zones),
            crop_type=random.choice(crops),
            crop_stage=random.choice(stages)
        )
        db.add(parcel)
        
    db.commit()
    db.close()
    print("Seeding complete! Added 5 farmers and 10 land parcels.")

if __name__ == "__main__":
    seed_database()
