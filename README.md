# REST API for Model Serving using FastAPI

> **Build and test a FastAPI REST service that serves an ML model**

---

## Table of Contents
1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Execution Steps](#execution-steps)
5. [API Endpoints](#api-endpoints)
6. [Testing with Postman](#testing-with-postman)
7. [Expected Output](#expected-output)
8. [Troubleshooting](#troubleshooting)

---

## Overview

This project builds a **production-style REST API** that:

| Component | Tool |
|-----------|------|
| ML Model | RandomForest (scikit-learn) on Titanic dataset |
| API Framework | **FastAPI** |
| Input Validation | **Pydantic** (automatic JSON schema + error messages) |
| Interactive Docs | **Swagger UI** (auto-generated at `/docs`) |
| Server | **Uvicorn** (ASGI) |
| Testing | Python `requests`, Postman, curl |

---

## Project Structure

```
fastapi-model-api/
│
├── main.py                  ← FastAPI application (all endpoints)
├── train.py                 ← Standalone model training script
├── test_api.py              ← Automated API tests (7 tests)
├── notebook.ipynb           ← Jupyter classroom demo
│
├── requirements.txt         ← pip dependencies
├── environment.yml          ← conda environment
│
├── Dockerfile               ← Optional containerization
├── postman_collection.json  ← Import this into Postman
└── README.md
```

---

## Quick Start

### 1. Create Conda Environment

```bash
# From environment.yml
conda env create -f environment.yml
conda activate fastapi-model-api

# OR manually
conda create -n fastapi-model-api python=3.10 -y
conda activate fastapi-model-api
pip install -r requirements.txt
```

---

## Execution Steps

### Step 1 — Train the Model
```bash
python train.py
```
Output: `titanic_model.pkl` saved in the project folder.

### Step 2 — Start the API Server
```bash
python main.py
```
Server starts at **http://localhost:8000**

### Step 3 — Open Swagger UI (Browser)
Visit: **http://localhost:8000/docs**

You'll see an interactive page where you can test every endpoint directly in the browser.

### Step 4 — Run Automated Tests
In a **new terminal** (keep the server running):
```bash
python test_api.py
```

### Step 5 (Optional) — Docker
```bash
docker build -t titanic-api .
docker run -p 8000:8000 titanic-api
```

---

## API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/` | Welcome message + endpoint list |
| GET | `/health` | API health check |
| POST | `/train` | Train model on Titanic dataset |
| POST | `/predict` | Predict survival for one passenger |
| POST | `/predict-batch` | Predict for up to 50 passengers |
| GET | `/model-info` | Show model parameters |
| GET | `/docs` | Swagger interactive UI |
| GET | `/redoc` | ReDoc documentation |

---

## Testing with Postman

1. Open **Postman**
2. Click **Import** → select `postman_collection.json`
3. You'll see 7 pre-built requests ready to send
4. Make sure the server is running (`python main.py`)
5. Click **Send** on any request

### Quick curl Test (Windows PowerShell)
```powershell
# Health check
curl http://localhost:8000/health

# Predict
curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"pclass":1,"sex":"female","age":29,"sibsp":0,"parch":0,"fare":211.3,"embarked":"S"}'
```

---

## Expected Output

### POST /predict — 1st class female
**Request:**
```json
{ "pclass": 1, "sex": "female", "age": 29, "sibsp": 0,
  "parch": 0, "fare": 211.3, "embarked": "S" }
```
**Response:**
```json
{
  "survived": true,
  "survival_label": "Survived",
  "confidence": 0.98,
  "probability_survived": 0.98,
  "probability_not_survived": 0.02,
  "timestamp": "2025-..."
}
```

### POST /predict — 3rd class male
**Response:**
```json
{
  "survived": false,
  "survival_label": "Did Not Survive",
  "confidence": 0.87
}
```

### Validation Error (invalid input)
**Status: 422 Unprocessable Entity**
```json
{
  "detail": [
    { "loc": ["body", "pclass"], "msg": "ensure this value is less than or equal to 3" },
    { "loc": ["body", "sex"],    "msg": "sex must be 'male' or 'female'" }
  ]
}
```

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError` | Env not activated | `conda activate fastapi-model-api` |
| `Model not loaded` (503) | train.py not run | `python train.py` first |
| `Address already in use` | Port 8000 busy | Change port in main.py or kill old process |
| `Connection refused` in test | Server not started | Run `python main.py` in another terminal |
| `422 Unprocessable Entity` | Bad JSON input | Check field names and value ranges |
| seaborn dataset fails | No internet | Script auto-generates synthetic data |

---

## Key FastAPI Concepts Illustrated

```
Request JSON  →  Pydantic validates  →  Python function  →  Response JSON
     │                  │                      │                   │
{"pclass":1}    checks types & ranges    model.predict()    {"survived":true}
                returns 422 if bad
```

---

