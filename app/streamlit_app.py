# app/streamlit_app.py
import os, sys, json, joblib, pandas as pd, streamlit as st
from pathlib import Path

# --- Make project root importable & use absolute paths ---
ROOT = Path(__file__).resolve().parents[1]   # .../retention-radar-telco
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "pipeline.joblib"
THR_PATH   = ROOT / "models" / "threshold.json"
DATA_PATH  = ROOT / "data"   / "telco.csv"

st.set_page_config(page_title="Telco Churn Triage", layout="wide")
st.title("Save 50 Customers Today")

from src.preprocess import load_telco, split_X_y
# --- Load model + threshold ---
if not MODEL_PATH.exists():
    st.error(f"Missing model at {MODEL_PATH}. Train first: `python -m src.train`.")
    st.stop()
if not THR_PATH.exists():
    st.error(f"Missing threshold at {THR_PATH}. Train first: `python -m src.train`.")
    st.stop()

pipe = joblib.load(MODEL_PATH)
with open(THR_PATH, "r", encoding="utf-8") as f:
    THR = json.load(f)["threshold"]

# --- Load data and score ---
if not DATA_PATH.exists():
    st.error(f"Missing data at {DATA_PATH}. Put Kaggle CSV there as 'telco.csv'.")
    st.stop()

df = load_telco(str(DATA_PATH))
if "split" in df.columns:
    df = df.drop(columns=["split"])
X, y = split_X_y(df)
proba = pipe.predict_proba(X)[:, 1]

scores = df[["customerID"]].copy()
scores["churn_prob"]   = proba
scores["actual_churn"] = y.values

# --- UI ---
col1, col2, col3 = st.columns(3)
with col1:
    capacity = st.number_input("Retention capacity", min_value=10, max_value=500, value=50, step=10)
with col2:
    st.metric("Decision threshold (PR-F2)", f"{THR:.3f}")
with col3:
    st.metric("Top-10% cutoff", f"{scores['churn_prob'].quantile(0.90):.3f}")

top = scores.sort_values("churn_prob", ascending=False).head(int(capacity))

st.subheader("Triage List")
top_display = top.copy()
top_display["churn_prob"] = (top_display["churn_prob"] * 100).round(1).astype(str) + "%"
st.dataframe(top_display, width="stretch")

st.download_button(
    "Download triage CSV",
    top.to_csv(index=False).encode(),
    "triage_today.csv",
    "text/csv",
)
