# Wild Boar Intrusion Prediction System - Geo-Aware Edition 🐗🌍

An end-to-end Machine Learning pipeline and FastAPI backend designed to predict wild boar intrusions into farmland and dispatch **targeted, geo-aware SMS alerts** via Twilio.

## Project Overview

This village-scale upgrade transforms the system from generic farm-level alerts to a dynamic spatial alerting system. 

A **Random Forest Classifier** evaluates environmental risk features. Instead of assuming one farm is at risk, the system generates a geo-spatial intrusion zone (center coordinates + radius). Using the **Haversine formula**, it queries a local SQLite database to find all registered land parcels within the affected radius and sends **targeted SMS alerts** strictly to affected farmers.

---

## Technical Stack
- **Machine Learning**: `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Backend Architecture**: `FastAPI`, `SQLAlchemy`, `SQLite`
- **Geospatial & Backgrounding**: `Haversine formula`, `apscheduler`
- **Integrations**: `twilio`
- **Frontend**: Vanilla HTML/JS Dashboard featuring interactive **Leaflet.js** maps

---

## Architecture & Database

The system uses SQLAlchemy ORM with SQLite for portability:
- **`farmers`**: Tracks registered farmers and their contact details.
- **`land_parcels`**: Links GPS coordinates (latitude, longitude) and current crop data to a specific farmer.
- **`alert_logs`**: Historical tracking of dispersed SMS alerts per farm.

---

## Setup & Installation

### 1. Requirements
Ensure you have Python 3.9+ installed. Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Copy `.env.example` to `.env` and configure your Twilio credentials:
```env
TWILIO_ACCOUNT_SID=AC...
TWILIO_AUTH_TOKEN=your_token
TWILIO_FROM_NUMBER=+1234567890
```

### 3. Initialize & Seed Database
Wait to run this until you've successfully trained your ML model (if starting fresh).
```bash
# Seed the SQLite DB with 5 test farmers and 10 land parcels
python seed_data.py
```

---

## Usage

### Training the Model
```bash
python data_generation.py
python train_model.py
```
*Note: Make sure the generated `boar_model.pkl` is moved inside the `ml/` folder if you train from scratch.*

### Running the API Server
Start the backend using Uvicorn:
```bash
uvicorn main:app --reload
```

## Dashboard Interaction
Open `dashboard.html` in your browser. 
- You will see a live Leaflet map showing the generated demo land parcels.
- Click **Trigger Geo-Simulation** to simulate an animal intrusion event nearby.
- If the risk > 70%, the map will draw a red threat radius and automatically identify affected parcels.
