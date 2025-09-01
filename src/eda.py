import pandas as pd, numpy as np
from pathlib import Path
from src.preprocess import load_telco
from src.data_contract import validate_contract

def safe_markdown(df: pd.DataFrame) -> str:
    """Prefer nice markdown; fall back to a code block if 'tabulate' is missing."""
    try:
        return df.to_markdown()
    except Exception:
        return "```\n" + df.to_csv(index=True) + "```\n"

df = load_telco("data/telco.csv")
validate_contract(df)

n = len(df)
churn_rate = (df["Churn"] == "Yes").mean()

missing = df.isna().mean().sort_values(ascending=False).head(10)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_summary = df[num_cols].describe().T

def rate(col: str) -> pd.Series:
    # observed=False keeps current behavior and silences the FutureWarning
    tab = (
        df.groupby(col, observed=False)["Churn"]
          .apply(lambda s: (s == "Yes").mean())
          .sort_values(ascending=False)
    )
    return tab

pivots = {
    "Contract": rate("Contract"),
    "InternetService": rate("InternetService"),
    "PaymentMethod": rate("PaymentMethod"),
    "TechSupport": rate("TechSupport"),
}

# Tenure buckets for readability
bins = [0, 6, 12, 24, 48, 120]
df["tenure_bin"] = pd.cut(df["tenure"], bins=bins, right=False)
tenure_rate = rate("tenure_bin")

out = Path("reports/eda.md")
out.parent.mkdir(parents=True, exist_ok=True)

with open(out, "w", encoding="utf-8") as f:
    f.write("# Telco Churn — EDA (Day-1)\n\n")
    f.write(f"- Rows: **{n}**\n")
    f.write(f"- Churn rate: **{churn_rate:.2%}**\n\n")

    f.write("## Missingness (top 10)\n\n")
    f.write(safe_markdown(missing.to_frame("missing_frac")) + "\n")

    f.write("## Numeric Summary\n\n")
    f.write(safe_markdown(num_summary) + "\n")

    for k, tab in pivots.items():
        f.write(f"## Churn by {k}\n\n")
        f.write(safe_markdown(tab.to_frame("churn_rate")) + "\n")

    f.write("## Churn by tenure bucket\n\n")
    f.write(safe_markdown(tenure_rate.to_frame("churn_rate")) + "\n")

print("Wrote reports/eda.md")
