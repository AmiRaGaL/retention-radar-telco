from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any, List
import os, json, joblib, numpy as np, pandas as pd

PIPE_PATH = "models/pipeline.joblib"
THR_PATH  = "models/threshold.json"
XGB_PATH  = "models/model_xgb.json"  # may not exist if LR is best
FEAT_PATH = "models/feature_names.json"

app = FastAPI(title="Telco Churn Scoring API")

pipe = joblib.load(PIPE_PATH)
clf = pipe.named_steps["clf"]
pre = pipe.named_steps["pre"]

with open(THR_PATH) as f:
    THRESHOLD = json.load(f)["threshold"]

try:
    with open(FEAT_PATH) as f:
        FEAT_NAMES = json.load(f)
except Exception:
    # fallback generic names
    FEAT_NAMES = [f"f{i}" for i in range(len(getattr(pre, "transformers_", [])))]

# Try to load XGB booster if present
xgb_booster = None
if os.path.exists(XGB_PATH):
    try:
        from xgboost import Booster
        xgb_booster = Booster()
        xgb_booster.load_model(XGB_PATH)
        import shap
        xgb_explainer = shap.TreeExplainer(xgb_booster)
    except Exception:
        xgb_booster = None

class Payload(BaseModel):
    record: Dict[str, Any]

def _reasons_from_xgb(X_trans: np.ndarray, topk: int = 5):
    import shap
    vals = xgb_explainer.shap_values(X_trans)[0]
    pairs = sorted(zip(FEAT_NAMES, vals), key=lambda x: abs(x[1]), reverse=True)[:topk]
    return [{"feature": n, "impact": float(v)} for n, v in pairs]

def _reasons_from_lr(X_trans: np.ndarray, topk: int = 5):
    # contributions ≈ coef * feature_value (log-odds space)
    coef = getattr(clf, "coef_", None)
    if coef is None:
        return []
    contrib = (coef[0] * X_trans[0])
    pairs = sorted(zip(FEAT_NAMES, contrib), key=lambda x: abs(x[1]), reverse=True)[:topk]
    return [{"feature": n, "impact": float(v)} for n, v in pairs]

def _score_row(d: Dict[str, Any]) -> Dict[str, Any]:
    X = pd.DataFrame([d])
    proba = pipe.predict_proba(X)[:, 1][0]
    label = int(proba >= THRESHOLD)
    # transform once for explanations
    X_trans = pre.transform(X)

    if xgb_booster is not None:
        reasons = _reasons_from_xgb(X_trans)
    else:
        reasons = _reasons_from_lr(X_trans)

    return {"prob": float(proba), "label": label, "threshold": THRESHOLD, "reasons": reasons}

@app.post("/score")
def score(p: Payload):
    return _score_row(p.record)

@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD, "model": type(clf).__name__}
