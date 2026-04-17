import logging
from contextlib import asynccontextmanager

from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from db.connection import init_db, SessionLocal
from ml.predictor import load_model, is_model_loaded
from routes import farmers, lands, predict, simulate
from routes.simulate import run_geo_simulation

# Load .env variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("boar_api.main")

SCHEDULER_INTERVAL = 3600  # seconds (1 hour)
scheduler = BackgroundScheduler(timezone="UTC")

def _hourly_job() -> None:
    """Runs on the APScheduler background thread."""
    log.info("\u23f0  Hourly scheduler tick \u2014 running geo-aware simulation \u2026")
    try:
        db = SessionLocal()
        try:
            result = run_geo_simulation(db, label="scheduler")
            log.info("\u23f0  Scheduler result: prob=%.4f alert=%s affected_parcels=%d",
                     result["probability_of_intrusion"],
                     result["alert_triggered"],
                     result["affected_parcels_count"])
        finally:
            db.close()
    except Exception as exc:
        log.error("Scheduler job failed: %s", exc, exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model, init db, start scheduler. Shutdown: stop scheduler."""
    # 1. Init Database
    log.info("Initializing database...")
    init_db()
    
    # 2. Load ML Model
    load_model()

    # 3. Start Scheduler
    scheduler.add_job(
        _hourly_job,
        trigger="interval",
        seconds=SCHEDULER_INTERVAL,
        id="hourly_geo_simulation",
        replace_existing=True,
    )
    scheduler.start()
    log.info("\u23f0  APScheduler started \u2014 interval: %ds", SCHEDULER_INTERVAL)

    yield

    # Shutdown
    scheduler.shutdown(wait=False)
    log.info("APScheduler stopped.")


app = FastAPI(
    title="\ud83d\udc17 Geo-Aware Wild Boar Intrusion Prediction API",
    description="Predicts wild boar intrusion and sends targeted SMS to affected farmers.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(farmers.router)
app.include_router(lands.router)
app.include_router(predict.router)
app.include_router(simulate.router)


@app.get("/health", tags=["System"])
def health() -> dict:
    """Liveness check."""
    return {"status": "ok", "model_loaded": is_model_loaded()}

@app.get("/", tags=["System"])
def root() -> dict:
    """Root redirect hint."""
    return {
        "message": "\ud83d\udc17 Geo-Aware Wild Boar Intrusion API is running.",
        "docs": "/docs",
    }
