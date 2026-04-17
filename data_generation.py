"""
data_generation.py — Synthetic Wild Boar Intrusion Dataset Generator
=====================================================================
Run:  python data_generation.py
Output: boar_dataset.csv  (3 000 rows by default)

The intrusion label is built from ethological risk factors:
  • Nocturnal activity  (+0.5 / -0.4)
  • Forest proximity    (+0.4 if ≤ 0.6 km)
  • Crop vulnerability  (+0.3 for Harvest/Seedling combos)
  • Water + heat stress (+0.2)
  5% random noise flips the label to prevent a perfect split.
"""

import numpy as np
import pandas as pd

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 42
RNG  = np.random.default_rng(SEED)
N    = 3_000          # number of synthetic samples

# ── categorical option pools ─────────────────────────────────────────────────
CROP_TYPES  = ["Paddy", "Corn", "Cotton"]
CROP_STAGES = ["Seedling", "Vegetative", "Milky", "Harvest"]
WATER_LEVELS = ["Low", "Medium", "High"]


# ── helpers ───────────────────────────────────────────────────────────────────
def _nocturnal_weight(hour: np.ndarray) -> np.ndarray:
    """
    Wild boars are strongly crepuscular / nocturnal.
    19:00–04:00 → +0.5  |  08:00–16:00 → -0.4  |  otherwise → 0
    """
    weight = np.zeros(len(hour), dtype=float)
    # night window wraps midnight: 19 ≤ h OR h ≤ 4
    night_mask = (hour >= 19) | (hour <= 4)
    day_mask   = (hour >= 8)  & (hour <= 16)
    weight[night_mask] += 0.5
    weight[day_mask]   -= 0.4
    return weight


def _proximity_weight(prox: np.ndarray) -> np.ndarray:
    """Forests are daytime refuges; close proximity raises night-time risk."""
    return np.where(prox <= 0.6, 0.4, 0.0)


def _crop_weight(crop_type: np.ndarray, crop_stage: np.ndarray) -> np.ndarray:
    """
    Harvest stage is most attractive for Corn and Paddy.
    Seedling stage is attractive for Cotton (tender shoots).
    """
    weight = np.zeros(len(crop_type), dtype=float)
    harvest_vulnerable = (crop_stage == "Harvest") & (
        (crop_type == "Corn") | (crop_type == "Paddy")
    )
    seedling_cotton = (crop_stage == "Seedling") & (crop_type == "Cotton")
    weight[harvest_vulnerable] += 0.3
    weight[seedling_cotton]    += 0.3
    return weight


def _water_heat_weight(water: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """
    Boars lack sweat glands → seek irrigated/muddy areas in heat.
    High water + temp > 30°C adds +0.2.
    """
    return np.where((water == "High") & (temp > 30.0), 0.2, 0.0)


# ── main generation function ─────────────────────────────────────────────────
def generate_dataset(n: int = N) -> pd.DataFrame:
    # --- raw feature sampling -------------------------------------------
    time_of_day          = RNG.integers(0, 24, size=n)
    forest_proximity_km  = RNG.uniform(0.0, 5.0, size=n).round(2)
    crop_type            = RNG.choice(CROP_TYPES, size=n)
    crop_stage           = RNG.choice(CROP_STAGES, size=n)
    water_usage_level    = RNG.choice(WATER_LEVELS, size=n)
    temperature_c        = RNG.uniform(10.0, 45.0, size=n).round(1)

    # --- risk scoring ---------------------------------------------------
    score = (
        _nocturnal_weight(time_of_day)
        + _proximity_weight(forest_proximity_km)
        + _crop_weight(crop_type, crop_stage)
        + _water_heat_weight(water_usage_level, temperature_c)
    )

    # deterministic label from threshold
    intrusion = (score > 0.7).astype(int)

    # introduce ~5% random noise
    noise_mask = RNG.random(n) < 0.05
    intrusion[noise_mask] = 1 - intrusion[noise_mask]   # flip

    df = pd.DataFrame(
        {
            "time_of_day":         time_of_day,
            "forest_proximity_km": forest_proximity_km,
            "crop_type":           crop_type,
            "crop_stage":          crop_stage,
            "water_usage_level":   water_usage_level,
            "temperature_c":       temperature_c,
            "intrusion":           intrusion,
        }
    )
    return df


if __name__ == "__main__":
    dataset = generate_dataset()
    out_path = "boar_dataset.csv"
    dataset.to_csv(out_path, index=False)

    pos = dataset["intrusion"].sum()
    print(f"[OK] Dataset saved -> {out_path}")
    print(f"   Rows        : {len(dataset):,}")
    print(f"   Intrusions  : {pos:,}  ({pos/len(dataset)*100:.1f}%)")
    print(f"   No-intrusion: {len(dataset)-pos:,}  ({(len(dataset)-pos)/len(dataset)*100:.1f}%)")
    print(dataset.head(5).to_string(index=False))
