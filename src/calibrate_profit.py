# src/calibrate_profit.py
import json, argparse
import numpy as np, pandas as pd, joblib
from pathlib import Path

from src.preprocess import load_telco, split_X_y

MODELS = Path("models")
PIPE_PATH = MODELS / "pipeline.joblib"
THR_PATH  = MODELS / "threshold.json"

def expected_profit_threshold(y_true, y_score, thr, clv, save_rate, offer_cost):
    sel = y_score >= thr
    n_sel = int(sel.sum())
    if n_sel == 0:
        return 0.0, 0
    # Expected profit per contacted user: p(churn)*save_rate*CLV - cost
    profit = (y_score[sel] * save_rate * clv - offer_cost).sum()
    return float(profit), n_sel

def expected_profit_topk(y_score, k, clv, save_rate, offer_cost):
    n = len(y_score)
    k = max(1, min(int(k), n))
    order = np.argsort(-y_score)[:k]
    profit = (y_score[order] * save_rate * clv - offer_cost).sum()
    cutoff = float(y_score[order][-1])
    return float(profit), cutoff, k

def main(offer_cost, save_rate, clv, capacity):
    if not PIPE_PATH.exists():
        raise FileNotFoundError(f"Missing model {PIPE_PATH}. Train first.")
    pipe = joblib.load(PIPE_PATH)

    df = load_telco("data/telco.csv").sort_values("tenure").copy()
    df["__split"] = (df["tenure"] >= df["tenure"].quantile(0.8)).astype(int)
    ref = df[df["__split"] == 0].drop(columns=["__split"])
    cur = df[df["__split"] == 1].drop(columns=["__split"])

    X_val, y_val = split_X_y(cur)
    proba = pipe.predict_proba(X_val)[:, 1]
    y_val = y_val.values.astype(int)
    proba = proba.astype(float)

    meta = {
        "note": "profit-opt",
        "offer_cost": offer_cost,
        "save_rate": save_rate,
        "clv": clv,
        "capacity": int(capacity),
    }

    if capacity > 0:
        profit, cutoff, k = expected_profit_topk(proba, capacity, clv, save_rate, offer_cost)
        thr = cutoff
        meta.update({"selected": k, "expected_profit": profit, "rule": "top_k"})
    else:
        # try all unique thresholds
        uniq = np.unique(proba)
        best_thr, best_profit, best_sel = 0.5, -1e18, 0
        for t in uniq:
            p, nsel = expected_profit_threshold(y_val, proba, t, clv, save_rate, offer_cost)
            if p > best_profit:
                best_profit, best_thr, best_sel = p, float(t), int(nsel)
        thr = best_thr
        meta.update({"selected": best_sel, "expected_profit": best_profit, "rule": "threshold"})

    MODELS.mkdir(parents=True, exist_ok=True)
    with open(THR_PATH, "w", encoding="utf-8") as f:
        json.dump({"threshold": float(thr), **meta}, f, indent=2)

    print(f"[profit-opt] threshold={thr:.4f}  rule={meta['rule']}  "
          f"selected={meta['selected']}  expected_profit=${meta['expected_profit']:.2f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offer_cost", type=float, default=10.0, help="Cost per retention contact ($)")
    ap.add_argument("--save_rate",  type=float, default=0.20, help="Probability a contacted churner is saved")
    ap.add_argument("--clv",        type=float, default=1200.0, help="Avg remaining CLV for a saved customer ($)")
    ap.add_argument("--capacity",   type=int,   default=0, help="Daily capacity; 0 = use threshold rule")
    args = ap.parse_args()
    main(args.offer_cost, args.save_rate, args.clv, args.capacity)

# # $10 contact cost, 20% save rate, $1200 CLV, capacity capped at 50
# python -m src.calibrate_profit --offer_cost 10 --save_rate 0.2 --clv 1200 --capacity 50
# # or threshold-only optimization (no capacity cap):
# python -m src.calibrate_profit --offer_cost 10 --save_rate 0.2 --clv 1200
