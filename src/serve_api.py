# src/serve_api.py
import os, sys, json, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
from fastapi import FastAPI
from pydantic import BaseModel

# Make project root importable (works no matter where uvicorn is launched)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local imports
try:
    from src.preprocess import load_telco  # optional used in /sample endpoint
except Exception:
    pass

MODELS_DIR = ROOT / "models"
PIPE_PATH  = MODELS_DIR / "pipeline.joblib"
THR_PATH   = MODELS_DIR / "threshold.json"
FEAT_PATH  = MODELS_DIR / "feature_names.json"
XGB_PATH   = MODELS_DIR / "model_xgb.json"

app = FastAPI(title="Telco Churn Scoring API")

# ---- Load artifacts ----
if not PIPE_PATH.exists():
    raise FileNotFoundError(f"Missing model: {PIPE_PATH}. Train with `python -m src.train`.")
pipe = joblib.load(PIPE_PATH)
pre  = pipe.named_steps["pre"]
clf  = pipe.named_steps["clf"]

if THR_PATH.exists():
    with open(THR_PATH, "r", encoding="utf-8") as f:
        THRESHOLD = float(json.load(f)["threshold"])
else:
    THRESHOLD = 0.5

try:
    with open(FEAT_PATH, "r", encoding="utf-8") as f:
        FEATURE_NAMES: List[str] = json.load(f)
except Exception:
    FEATURE_NAMES = []

# Optional XGB SHAP
xgb_explainer = None
if XGB_PATH.exists():
    try:
        from xgboost import Booster
        import shap
        booster = Booster()
        booster.load_model(str(XGB_PATH))
        xgb_explainer = shap.TreeExplainer(booster)
    except Exception:
        xgb_explainer = None

# ---- Schemas ----
class ScorePayload(BaseModel):
    record: Dict[str, Any]

class BatchScorePayload(BaseModel):
    records: List[Dict[str, Any]]

# ---- Reason code helpers ----
def _names_for(Xt: np.ndarray) -> List[str]:
    # Ensure feature name count matches transformed width
    if FEATURE_NAMES and len(FEATURE_NAMES) >= Xt.shape[1]:
        return FEATURE_NAMES[: Xt.shape[1]]
    return [f"f{i}" for i in range(Xt.shape[1])]

def _reasons_lr(Xt: np.ndarray, topk: int = 5):
    coef = getattr(clf, "coef_", None)
    if coef is None:
        return []
    contrib = coef[0] * Xt[0]  # log-odds contributions
    names = _names_for(Xt)
    idx = np.argsort(np.abs(contrib))[::-1][:topk]
    return [{"feature": names[i], "impact": float(contrib[i])} for i in idx]

def _reasons_xgb(Xt: np.ndarray, topk: int = 5):
    if xgb_explainer is None:
        return []
    import shap
    vals = xgb_explainer.shap_values(Xt)[0]
    names = _names_for(Xt)
    idx = np.argsort(np.abs(vals))[::-1][:topk]
    return [{"feature": names[i], "impact": float(vals[i])} for i in idx]

def explain_row(X_row: pd.DataFrame, topk: int = 5):
    Xt = pre.transform(X_row)  # 1 x d
    if xgb_explainer is not None:
        return _reasons_xgb(Xt, topk)
    return _reasons_lr(Xt, topk)

# ---- Core scoring ----
def score_one(d: Dict[str, Any]):
    X = pd.DataFrame([d])
    proba = float(pipe.predict_proba(X)[:, 1][0])
    label = int(proba >= THRESHOLD)
    reasons = explain_row(X, topk=5)
    return {"prob": proba, "label": label, "threshold": THRESHOLD, "reasons": reasons}

# ---- Endpoints ----
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": type(clf).__name__,
        "threshold": THRESHOLD,
    }

@app.post("/score")
def score(payload: ScorePayload):
    return score_one(payload.record)

@app.post("/score_batch")
def score_batch(payload: BatchScorePayload):
    return [score_one(r) for r in payload.records]

# Convenience: return a valid sample record from your CSV (excluding ID/target)
@app.get("/sample")
def sample():
    data_path = ROOT / "data" / "telco.csv"
    if not data_path.exists():
        return {"error": f"Missing {data_path}"}
    df = pd.read_csv(data_path)
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    return {"record": df.sample(1, random_state=42).to_dict(orient="records")[0]}


# python -m uvicorn src.serve_api:app --host 0.0.0.0 --port 8000 

# # grab a valid schema row
# $sample = iwr http://127.0.0.1:8000/sample | ConvertFrom-Json
# $body   = @{ record = $sample.record } | ConvertTo-Json -Depth 6
# irm http://127.0.0.1:8000/score -Method POST -ContentType "application/json" -Body $body
