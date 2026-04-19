# ==============================================================================
# REST API for Model Serving using FastAPI
# File: main.py
# Description: FastAPI service that serves a trained ML model (Titanic survival
#              predictor). Includes multiple endpoints, input validation,
#              error handling, and interactive Swagger docs.
# ==============================================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
import os
from datetime import datetime

# ─────────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────────
app = FastAPI(
    title="🚢 Titanic Survival Predictor API",
    description=(
        "**REST API for Model Serving with FastAPI**\n\n"
        "This API predicts whether a Titanic passenger would have survived, "
        "based on their demographic and ticket information.\n\n"
        "**Steps to use:**\n"
        "1. `POST /train` — Train the model (first time only)\n"
        "2. `POST /predict` — Submit passenger data and get a prediction\n"
        "3. `GET /model-info` — View model details\n"
        "4. `GET /health` — Check API health\n"
    ),
    version="1.0.0",
    contact={"name": "fastapi-model-api"},
)

# Allow all origins (useful for Postman / frontend testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Model Path
# ─────────────────────────────────────────────
MODEL_PATH = "titanic_model.pkl"
model      = None   # Loaded at startup if exists

# ─────────────────────────────────────────────
# Load Model at Startup (if already trained)
# ─────────────────────────────────────────────
@app.on_event("startup")
def load_model_on_startup():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print("ℹ No model found. Call POST /train to train one.")

# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────
class PassengerFeatures(BaseModel):
    """Input features for survival prediction."""
    pclass:    int   = Field(..., ge=1, le=3,   example=1,    description="Ticket class (1=First, 2=Second, 3=Third)")
    sex:       str   = Field(...,               example="female", description="Gender: 'male' or 'female'")
    age:       float = Field(..., ge=0, le=120, example=29.0,  description="Age in years")
    sibsp:     int   = Field(..., ge=0, le=10,  example=0,    description="# of siblings/spouses aboard")
    parch:     int   = Field(..., ge=0, le=10,  example=0,    description="# of parents/children aboard")
    fare:      float = Field(..., ge=0,         example=211.3, description="Passenger fare (USD)")
    embarked:  str   = Field(...,               example="S",  description="Port of embarkation: C=Cherbourg, Q=Queenstown, S=Southampton")

    @validator("sex")
    def validate_sex(cls, v):
        if v.lower() not in ["male", "female"]:
            raise ValueError("sex must be 'male' or 'female'")
        return v.lower()

    @validator("embarked")
    def validate_embarked(cls, v):
        if v.upper() not in ["C", "Q", "S"]:
            raise ValueError("embarked must be 'C', 'Q', or 'S'")
        return v.upper()

class PredictionResponse(BaseModel):
    survived:        bool
    survival_label:  str
    confidence:      float
    probability_survived:    float
    probability_not_survived: float
    timestamp:       str

class TrainResponse(BaseModel):
    message:    str
    accuracy:   float
    model_type: str
    trained_on: int   # number of samples

# ─────────────────────────────────────────────
# Helper: Feature Engineering
# ─────────────────────────────────────────────
def build_features(p: PassengerFeatures) -> np.ndarray:
    """Convert PassengerFeatures into a numeric feature array."""
    sex_encoded      = 1 if p.sex == "female" else 0
    embarked_C       = 1 if p.embarked == "C" else 0
    embarked_Q       = 1 if p.embarked == "Q" else 0
    embarked_S       = 1 if p.embarked == "S" else 0
    family_size      = p.sibsp + p.parch + 1
    is_alone         = 1 if family_size == 1 else 0

    return np.array([[
        p.pclass, sex_encoded, p.age, p.sibsp,
        p.parch, p.fare, embarked_C, embarked_Q,
        embarked_S, family_size, is_alone
    ]])

# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

# ── GET / ─────────────────────────────────────
@app.get("/", summary="Welcome")
def root():
    return {
        "service":  "Titanic Survival Predictor",
        "project": "fastapi-model-api",
        "status":   "running",
        "docs":     "/docs",
        "endpoints": [
            "GET  /health",
            "POST /train",
            "POST /predict",
            "GET  /model-info",
            "POST /predict-batch",
        ]
    }

# ── GET /health ───────────────────────────────
@app.get("/health", summary="Health Check")
def health():
    """Check if the API and model are ready."""
    return {
        "status":       "healthy",
        "model_loaded": model is not None,
        "timestamp":    datetime.now().isoformat()
    }

# ── POST /train ───────────────────────────────
@app.post("/train", response_model=TrainResponse, summary="Train the Model")
def train_model():
    """
    Train a RandomForest classifier on the Titanic dataset.
    Saves the model to disk. Call this once before predicting.
    """
    global model

    # Inline training (no external file needed)
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    # Load Titanic dataset from seaborn (downloads once, cached)
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")
    except Exception:
        raise HTTPException(status_code=500,
            detail="Could not load Titanic dataset. Ensure internet or run train.py.")

    # Feature engineering
    df = df[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].dropna()
    df["sex"]      = (df["sex"] == "female").astype(int)
    df["embarked_C"] = (df["embarked"] == "C").astype(int)
    df["embarked_Q"] = (df["embarked"] == "Q").astype(int)
    df["embarked_S"] = (df["embarked"] == "S").astype(int)
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"]   = (df["family_size"] == 1).astype(int)

    feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare",
                    "embarked_C", "embarked_Q", "embarked_S",
                    "family_size", "is_alone"]
    X = df[feature_cols].values
    y = df["survived"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)

    accuracy = float(accuracy_score(y_test, clf.predict(X_test)))
    joblib.dump(clf, MODEL_PATH)
    model = clf

    return TrainResponse(
        message=f"Model trained and saved to '{MODEL_PATH}'",
        accuracy=round(accuracy, 4),
        model_type=type(clf).__name__,
        trained_on=len(X_train)
    )

# ── POST /predict ─────────────────────────────
@app.post("/predict", response_model=PredictionResponse, summary="Predict Survival")
def predict(passenger: PassengerFeatures):
    """
    Predict whether a Titanic passenger would survive.

    **Sample — Likely Survivor (1st class female):**
    ```json
    { "pclass": 1, "sex": "female", "age": 29, "sibsp": 0,
      "parch": 0, "fare": 211.3, "embarked": "S" }
    ```

    **Sample — Likely Not Survived (3rd class male):**
    ```json
    { "pclass": 3, "sex": "male", "age": 22, "sibsp": 1,
      "parch": 0, "fare": 7.25, "embarked": "S" }
    ```
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please call POST /train first."
        )

    features = build_features(passenger)
    pred     = int(model.predict(features)[0])
    proba    = model.predict_proba(features)[0]

    return PredictionResponse(
        survived=bool(pred),
        survival_label="Survived" if pred == 1 else "Did Not Survive",
        confidence=round(float(max(proba)), 4),
        probability_survived=round(float(proba[1]), 4),
        probability_not_survived=round(float(proba[0]), 4),
        timestamp=datetime.now().isoformat()
    )

# ── POST /predict-batch ───────────────────────
class BatchRequest(BaseModel):
    passengers: list[PassengerFeatures]

@app.post("/predict-batch", summary="Batch Predictions")
def predict_batch(batch: BatchRequest):
    """Submit multiple passengers at once and get all predictions."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Call POST /train first.")
    if len(batch.passengers) > 50:
        raise HTTPException(status_code=400, detail="Max 50 passengers per batch request.")

    results = []
    for i, passenger in enumerate(batch.passengers):
        features = build_features(passenger)
        pred     = int(model.predict(features)[0])
        proba    = model.predict_proba(features)[0]
        results.append({
            "passenger_index": i,
            "survived": bool(pred),
            "survival_label": "Survived" if pred == 1 else "Did Not Survive",
            "confidence": round(float(max(proba)), 4),
        })

    survived_count = sum(1 for r in results if r["survived"])
    return {
        "total_passengers": len(results),
        "survived":         survived_count,
        "not_survived":     len(results) - survived_count,
        "predictions":      results
    }

# ── GET /model-info ───────────────────────────
@app.get("/model-info", summary="Model Information")
def model_info():
    """Returns information about the currently loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Call POST /train first.")

    return {
        "model_type":    type(model).__name__,
        "n_estimators":  getattr(model, "n_estimators", "N/A"),
        "max_depth":     getattr(model, "max_depth",    "N/A"),
        "n_features":    getattr(model, "n_features_in_", "N/A"),
        "feature_names": [
            "pclass", "sex (encoded)", "age", "sibsp", "parch",
            "fare", "embarked_C", "embarked_Q", "embarked_S",
            "family_size", "is_alone"
        ],
        "classes": ["0 = Did Not Survive", "1 = Survived"],
        "model_file": MODEL_PATH
    }

# ─────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("\nStarting Titanic Survival Predictor API...")
    print("   Swagger UI : http://localhost:8000/docs")
    print("   ReDoc      : http://localhost:8000/redoc\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
