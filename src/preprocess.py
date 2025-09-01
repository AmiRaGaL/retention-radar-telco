import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DROP = ["customerID", "split"] 
TARGET = "Churn"

def load_telco(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # strip whitespace and coerce TotalCharges
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df

def split_X_y(df: pd.DataFrame):
    y = (df[TARGET] == "Yes").astype(int)
    drop_cols = [c for c in [TARGET] + DROP if c in df.columns]
    X = df.drop(columns=drop_cols)
    return X, y

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=["int64","float64","int32","float32"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object","bool"]).columns.tolist()

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median"))
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

def get_feature_names(preproc: ColumnTransformer) -> list[str]:
    num_cols = preproc.transformers_[0][2]
    cat_cols = preproc.transformers_[1][2]
    ohe = preproc.named_transformers_["cat"].named_steps["ohe"]
    cat_names = ohe.get_feature_names_out(cat_cols).tolist()
    return list(num_cols) + cat_names
