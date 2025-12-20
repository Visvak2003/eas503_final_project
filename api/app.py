"""
FastAPI service for Telco Customer Churn prediction.
Loads the trained model and exposes a /predict endpoint.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/best_model.pkl"))
DATASET_PATH = Path(
    os.getenv("DATASET_PATH", "/app/data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
)
SCALER_PATH = Path(os.getenv("SCALER_PATH", "/app/models/scaler.pkl"))

RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_VALUES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

NUMERICAL_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

app = FastAPI(
    title="Telco Customer Churn API",
    description="FastAPI service for predicting customer churn",
    version="1.0.0",
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_reference_data(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)

    df["TotalCharges"] = df["TotalCharges"].replace(" ", pd.NA)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    total_charges_median = float(df["TotalCharges"].median())
    df["TotalCharges"] = df["TotalCharges"].fillna(total_charges_median)

    df = df.drop(columns=["customerID"])
    X = df.drop(columns=["Churn"])
    X = pd.get_dummies(X, drop_first=True)
    return X, total_charges_median


def _load_scaler(path: Path) -> StandardScaler:
    if not path.exists():
        raise FileNotFoundError(f"Scaler file not found: {path}")
    with open(path, "rb") as f:
        scaler = pickle.load(f)
    if not hasattr(scaler, "transform"):
        raise ValueError("Loaded scaler does not support transform().")
    return scaler


def _validate_categories(df: pd.DataFrame):
    for col, allowed in CATEGORICAL_VALUES.items():
        if col not in df.columns:
            continue
        bad = df[~df[col].isin(allowed)][col].unique().tolist()
        if bad:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid value(s) for {col}: {bad}. Allowed: {allowed}",
            )


def _preprocess(
    instances: List[Dict[str, Any]],
    feature_columns: List[str],
    total_charges_median: float,
    scaler: StandardScaler,
) -> pd.DataFrame:
    X_raw = pd.DataFrame(instances)
    missing = set(RAW_FEATURES) - set(X_raw.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required fields: {sorted(missing)}",
        )

    X_raw = X_raw[RAW_FEATURES]
    _validate_categories(X_raw)

    for col in NUMERICAL_FEATURES:
        X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce")

    X_raw["TotalCharges"] = X_raw["TotalCharges"].fillna(total_charges_median)

    X_encoded = pd.get_dummies(X_raw, drop_first=True)
    X_encoded = X_encoded.reindex(columns=feature_columns, fill_value=0)

    X_scaled = scaler.transform(X_encoded)
    return X_scaled


# -----------------------------------------------------------------------------
# Load model and reference data at startup
# -----------------------------------------------------------------------------
try:
    model = _load_model(MODEL_PATH)
    reference_X, total_charges_median = _load_reference_data(DATASET_PATH)
    if SCALER_PATH.exists():
        scaler = _load_scaler(SCALER_PATH)
        if hasattr(scaler, "feature_names_in_"):
            feature_columns = list(scaler.feature_names_in_)
        else:
            feature_columns = list(reference_X.columns)
        if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != len(feature_columns):
            raise ValueError(
                f"Scaler expects {scaler.n_features_in_} features, but got {len(feature_columns)}."
            )
    else:
        scaler = StandardScaler().fit(reference_X)
        feature_columns = list(reference_X.columns)
except Exception as e:
    raise RuntimeError(f"Failed to initialize model or data: {e}") from e


# -----------------------------------------------------------------------------
# Request / Response Schemas
# -----------------------------------------------------------------------------
class PredictRequest(BaseModel):
    instances: List[Dict[str, Any]]


class PredictResponse(BaseModel):
    predictions: List[int]
    probabilities: List[float]
    count: int


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "name": "Telco Customer Churn API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
        },
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "healthy",
        "model_loaded": str(model is not None),
        "model_path": str(MODEL_PATH),
        "dataset_path": str(DATASET_PATH),
        "scaler_path": str(SCALER_PATH),
        "scaler_from_file": str(SCALER_PATH.exists()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not request.instances:
        raise HTTPException(
            status_code=400,
            detail="No instances provided. Please provide at least one instance.",
        )

    X_scaled = _preprocess(
        request.instances, feature_columns, total_charges_median, scaler
    )

    try:
        preds = model.predict(X_scaled)
        probas = None
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(X_scaled)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_scaled)
            probas = 1.0 / (1.0 + np.exp(-scores))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    preds_list = [int(p) for p in preds]

    if probas is None:
        probas_list = [float(p) for p in preds_list]
    else:
        probas_arr = np.asarray(probas, dtype=float)
        probas_arr = np.clip(probas_arr, 0.0, 1.0)
        if not np.isfinite(probas_arr).all():
            fallback = np.asarray(preds_list, dtype=float)
            probas_arr = np.where(np.isfinite(probas_arr), probas_arr, fallback)
        probas_list = probas_arr.tolist()

    return PredictResponse(
        predictions=preds_list,
        probabilities=probas_list,
        count=len(preds_list),
    )


@app.on_event("startup")
async def startup_event():
    print("\n" + "=" * 80)
    print("Telco Customer Churn API - Starting Up")
    print("=" * 80)
    print(f"Model path: {MODEL_PATH}")
    print(f"Dataset path: {DATASET_PATH}")
    print(f"Model loaded: {model is not None}")
    print("API is ready to accept requests!")
    print("=" * 80 + "\n")
