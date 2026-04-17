"""
train_model.py — Wild Boar Intrusion Model Training
=====================================================
Run:  python train_model.py
Input:  boar_dataset.csv  (created by data_generation.py)
Output: boar_model.pkl    (scikit-learn Pipeline with encoder + classifier)

Pipeline:
  1. OneHotEncoder  →  categorical cols (crop_type, crop_stage, water_usage_level)
  2. Passthrough    →  numeric cols (time_of_day, forest_proximity_km, temperature_c)
  3. RandomForestClassifier(n_estimators=100, random_state=42)
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ── column definitions ────────────────────────────────────────────────────────
CAT_COLS = ["crop_type", "crop_stage", "water_usage_level"]
NUM_COLS = ["time_of_day", "forest_proximity_km", "temperature_c"]
TARGET   = "intrusion"
CSV_PATH = "boar_dataset.csv"
PKL_PATH = "boar_model.pkl"


def load_data(path: str = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(CAT_COLS + NUM_COLS + [TARGET])
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    return df


def build_pipeline() -> Pipeline:
    """
    ColumnTransformer applies:
      • OneHotEncoder (drop='first') to the 3 categorical columns
      • 'passthrough' to the 3 numeric columns
    Then feeds into RandomForestClassifier.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,           # use all CPU cores
        class_weight="balanced",  # handles moderate class imbalance
    )
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    return pipeline


def train(csv_path: str = CSV_PATH, pkl_path: str = PKL_PATH) -> None:
    # ── 1. Load ──────────────────────────────────────────────────────────────
    print(f"[DATA] Loading data from '{csv_path}' ...")
    df = load_data(csv_path)
    X  = df[CAT_COLS + NUM_COLS]
    y  = df[TARGET]

    print(f"   Total rows  : {len(df):,}")
    print(f"   Intrusion % : {y.mean()*100:.1f}%")

    # ── 2. Split ─────────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[SPLIT] Train / Test split -> {len(X_train):,} / {len(X_test):,}")

    # ── 3. Train ─────────────────────────────────────────────────────────────
    print("\n[TRAIN] Training RandomForestClassifier (100 trees) ...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # ── 4. Evaluate ──────────────────────────────────────────────────────────
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n[RESULTS] Test Results:")
    print(f"   Accuracy : {acc*100:.2f}%")
    print(f"   ROC-AUC  : {auc:.4f}")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Intrusion", "Intrusion"]))

    # ── 5. Save ──────────────────────────────────────────────────────────────
    joblib.dump(pipeline, pkl_path)
    print(f"[SAVE] Model saved -> '{pkl_path}'")


if __name__ == "__main__":
    train()
