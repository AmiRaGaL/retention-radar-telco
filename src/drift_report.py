# src/drift_report.py — Evidently 0.7.x
from pathlib import Path
import pandas as pd
from src.preprocess import load_telco

# 0.7.x API
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from evidently.metrics import ValueDrift   # column-level drift

TARGET = "Churn"

# Load and create pseudo “next month” split (last 20% by tenure)
df = load_telco("data/telco.csv").sort_values("tenure").copy()
df["__split"] = (df["tenure"] >= df["tenure"].quantile(0.8)).astype(int)

ref_df = df[df["__split"] == 0].drop(columns=["__split", "split"], errors="ignore")
cur_df = df[df["__split"] == 1].drop(columns=["__split", "split"], errors="ignore")

# Build a DataDefinition (numeric vs categorical). Roles are optional here.
num_cols = ref_df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in ref_df.columns if c not in num_cols]

schema = DataDefinition(
    numerical_columns=num_cols,
    categorical_columns=cat_cols,
)

ref_ds = Dataset.from_pandas(ref_df, data_definition=schema)
cur_ds = Dataset.from_pandas(cur_df, data_definition=schema)

# Report: dataset drift + explicit target-column drift
report = Report([
    DataDriftPreset(),              # full dataset drift
    ValueDrift(column=TARGET),      # explicit drift on the target column
])

result = report.run(cur_ds, ref_ds)  # run(current, reference)
Path("reports").mkdir(parents=True, exist_ok=True)
# report.save_html("reports/drift_report.html")
result.save_html("reports/drift_report.html")
print("saved reports/drift_report.html")
