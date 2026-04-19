# ==============================================================================
# test_api.py
# Description: Tests all FastAPI endpoints using Python requests.
#              Equivalent to running curl or Postman tests.
#              Run AFTER starting the server with: python main.py
# ==============================================================================

import requests
import json

BASE = "http://localhost:8000"

def section(title):
    print("\n" + "╔" + "═"*56 + "╗")
    print(f"║  {title:<54}║")
    print("╚" + "═"*56 + "╝")

def show(resp):
    print(f"  Status : {resp.status_code}")
    try:
        print(f"  Body   :\n{json.dumps(resp.json(), indent=4)}")
    except Exception:
        print(f"  Body   : {resp.text}")

# ──────────────────────────────────────────────
# 1. Health Check
# ──────────────────────────────────────────────
section("Test 1: GET /health  (Health Check)")
show(requests.get(f"{BASE}/health"))

# ──────────────────────────────────────────────
# 2. Train Model
# ──────────────────────────────────────────────
section("Test 2: POST /train  (Train the model)")
show(requests.post(f"{BASE}/train"))

# ──────────────────────────────────────────────
# 3. Model Info
# ──────────────────────────────────────────────
section("Test 3: GET /model-info")
show(requests.get(f"{BASE}/model-info"))

# ──────────────────────────────────────────────
# 4. Single Prediction — Likely Survivor
# ──────────────────────────────────────────────
section("Test 4: POST /predict  — 1st class female (likely survived)")
payload = {
    "pclass": 1, "sex": "female", "age": 29.0,
    "sibsp": 0, "parch": 0, "fare": 211.3, "embarked": "S"
}
print(f"  Input  : {payload}")
show(requests.post(f"{BASE}/predict", json=payload))

# ──────────────────────────────────────────────
# 5. Single Prediction — Likely Not Survived
# ──────────────────────────────────────────────
section("Test 5: POST /predict  — 3rd class male (likely didn't survive)")
payload = {
    "pclass": 3, "sex": "male", "age": 22.0,
    "sibsp": 1, "parch": 0, "fare": 7.25, "embarked": "S"
}
print(f"  Input  : {payload}")
show(requests.post(f"{BASE}/predict", json=payload))

# ──────────────────────────────────────────────
# 6. Batch Prediction
# ──────────────────────────────────────────────
section("Test 6: POST /predict-batch  — 3 passengers")
batch_payload = {
    "passengers": [
        {"pclass": 1, "sex": "female", "age": 35, "sibsp": 1, "parch": 0, "fare": 83.5,  "embarked": "S"},
        {"pclass": 3, "sex": "male",   "age": 20, "sibsp": 0, "parch": 0, "fare": 7.8,   "embarked": "Q"},
        {"pclass": 2, "sex": "female", "age": 27, "sibsp": 0, "parch": 2, "fare": 26.25, "embarked": "S"},
    ]
}
show(requests.post(f"{BASE}/predict-batch", json=batch_payload))

# ──────────────────────────────────────────────
# 7. Validation Error Test
# ──────────────────────────────────────────────
section("Test 7: POST /predict  — Invalid input (validation error demo)")
bad_payload = {
    "pclass": 5,       # ← invalid: must be 1-3
    "sex": "unknown",  # ← invalid: must be male/female
    "age": 25, "sibsp": 0, "parch": 0, "fare": 50, "embarked": "S"
}
print(f"  Input  : {bad_payload}")
show(requests.post(f"{BASE}/predict", json=bad_payload))

# ──────────────────────────────────────────────
print("\n" + "═"*58)
print(" All tests complete!")
print(" Swagger UI  → http://localhost:8000/docs")
print(" ReDoc       → http://localhost:8000/redoc")
print("═"*58 + "\n")
