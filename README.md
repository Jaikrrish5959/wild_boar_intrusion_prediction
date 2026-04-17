# Wild Boar Intrusion Prediction System 🐗

An end-to-end Machine Learning pipeline and FastAPI backend designed to predict wild boar intrusions into farmland and dispatch automated SMS alerts via Twilio.

## Project Overview

Wild boar intrusions cause significant crop damage. Because real-world intrusion data can take months to curate, this project utilizes a **synthetic ethological dataset** based on known wild boar behavior (nocturnal activity, heat avoidance, crop preference). 

A **Random Forest Classifier** evaluates these features to establish a real-time risk percentage. If an active simulation or manual prediction observes a threat level above `70%`, the FastAPI server automatically triggers a Twilio SMS alert to the farmer.

---

## Technical Stack
- **Machine Learning**: `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Backend**: `FastAPI`, `uvicorn`, `apscheduler`
- **Integrations**: `twilio`
- **Frontend**: Vanilla HTML/JS Dashboard (`dashboard.html`)

---

## File Structure

| File | Purpose |
|------|---------|
| `data_generation.py` | Generates `boar_dataset.csv` with synthetic ethological logic & 5% noise. |
| `train_model.py` | Trains the Random Forest pipeline and saves it as `boar_model.pkl`. |
| `api.py` | FastAPI server that hosts the `/predict` endpoint and an hourly scheduling loop. |
| `test_twilio.py` | A quick standalone script to verify your Twilio credentials. |
| `dashboard.html` | Frontend interface to visualize risk and interact with the backend. |
| `.env.example` | Template for required Twilio environment variables. |

---

## Setup & Installation

### 1. Requirements
Ensure you have Python 3.9+ installed. Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables (Twilio SMS)
To enable SMS alerts, you need to configure your Twilio credentials. 
1. Copy `.env.example` to a new file named `.env`.
2. Grab your Twilio Account SID, Auth Token, and Sender Number from your [Twilio Console](https://console.twilio.com).
```env
TWILIO_ACCOUNT_SID=AC...
TWILIO_AUTH_TOKEN=your_auth_token_here
TWILIO_FROM_NUMBER=+1234567890
```

---

## Usage

### Training the Model
If you'd like to rebuild the dataset and retrain the model from scratch:
```bash
# 1. Generate new 3,000 row dataset -> boar_dataset.csv
python data_generation.py

# 2. Train the Random Forest Pipeline -> boar_model.pkl
python train_model.py
```

### Running the API Server
Start the backend using Uvicorn:
```bash
uvicorn api:app --reload
```
Once running, you can access the interactive Swagger Documentation at `http://127.0.0.1:8000/docs`. By default, starting the server will initialize a background scheduler that runs a farm simulation every 1 hour.

### Endpoints
* **`POST /predict`**: Accepts JSON containing crop and weather data. Returns the probability of intrusion and whether an alert was triggered.
* **`GET /trigger-alert`**: Instantly triggers the internal simulation logic for testing the SMS alerts without a custom payload.
* **`GET /health`**: Verifies if the API is online and the ML model is loaded. 

### Testing SMS
To verify your API tokens work completely independently from the FastAPI server:
```bash
python test_twilio.py
```

---

## ML Model Features
The Random Forest model predicts risk based on the following input JSON schema: 
```json
{
  "time_of_day": 22,
  "forest_proximity_km": 0.4,
  "crop_type": "Corn",
  "crop_stage": "Harvest",
  "water_usage_level": "High",
  "temperature_c": 34.5
}
```
*Intrusion risk heavily scales with nocturnal hours, proximity ≤ 0.6km, high water usage with temperatures >30°C, and Harvest stage crops like Corn and Paddy.*
