# ==============================================================================
# REST API for Model Serving using FastAPI
# File: train.py
# Description: Trains the Titanic survival model and saves it to disk.
#              Run this ONCE before starting the API server.
#              Also works offline (uses a bundled CSV fallback).
# ==============================================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
import joblib
import os

print("=" * 60)
print("  RTAI-242P | Practical 8 — Model Training")
print("=" * 60)

# ─────────────────────────────────────────────
# STEP 1: Load Dataset
# ─────────────────────────────────────────────
print("\n[1/5] Loading Titanic Dataset...")

try:
    import seaborn as sns
    df = sns.load_dataset("titanic")
    print("      Source: seaborn built-in dataset")
except Exception:
    # Fallback: generate synthetic Titanic-like data
    print("      ⚠️  seaborn unavailable — generating synthetic data")
    np.random.seed(42)
    n = 800
    df = pd.DataFrame({
        "survived": np.random.randint(0, 2, n),
        "pclass":   np.random.choice([1, 2, 3], n, p=[0.2, 0.3, 0.5]),
        "sex":      np.random.choice(["male", "female"], n),
        "age":      np.random.uniform(1, 80, n),
        "sibsp":    np.random.choice([0,1,2,3], n, p=[0.6,0.2,0.1,0.1]),
        "parch":    np.random.choice([0,1,2],   n, p=[0.7,0.2,0.1]),
        "fare":     np.random.uniform(5, 500, n),
        "embarked": np.random.choice(["C","Q","S"], n, p=[0.2,0.1,0.7]),
    })

print(f"      Rows: {len(df)} | Columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# STEP 2: Preprocessing & Feature Engineering
# ─────────────────────────────────────────────
print("\n[2/5] Preprocessing...")

df = df[["survived","pclass","sex","age","sibsp","parch","fare","embarked"]].dropna()
print(f"      After dropping NaN: {len(df)} rows")

# Encode categorical columns
df["sex"]        = (df["sex"] == "female").astype(int)
df["embarked_C"] = (df["embarked"] == "C").astype(int)
df["embarked_Q"] = (df["embarked"] == "Q").astype(int)
df["embarked_S"] = (df["embarked"] == "S").astype(int)
df["family_size"]= df["sibsp"] + df["parch"] + 1
df["is_alone"]   = (df["family_size"] == 1).astype(int)

FEATURES = ["pclass","sex","age","sibsp","parch","fare",
            "embarked_C","embarked_Q","embarked_S",
            "family_size","is_alone"]
X = df[FEATURES].values
y = df["survived"].values

print(f"      Feature count : {len(FEATURES)}")
print(f"      Survived      : {y.sum()} / {len(y)}  ({y.mean()*100:.1f}%)")

# ─────────────────────────────────────────────
# STEP 3: Train/Test Split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[3/5] Split → Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────
# STEP 4: Train Model
# ─────────────────────────────────────────────
print("\n[4/5] Training RandomForestClassifier...")
clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
clf.fit(X_train, y_train)

y_pred   = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n      ✅ Accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print("\n      Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Survived","Survived"]))

# ─────────────────────────────────────────────
# STEP 5: Save Model
# ─────────────────────────────────────────────
MODEL_PATH = "titanic_model.pkl"
joblib.dump(clf, MODEL_PATH)
print(f"[5/5] Model saved → {MODEL_PATH}")

print("\n" + "=" * 60)
print("  Training complete! Now run: python main.py")
print("  Then open: http://localhost:8000/docs")
print("=" * 60 + "\n")
