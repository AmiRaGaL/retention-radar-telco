# src/train.py
import os
import json
import joblib
import mlflow
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from mlflow.models.signature import infer_signature

from src.preprocess import load_telco, split_X_y, build_preprocessor
from src.eval_calibrate import fbeta_threshold, recall_at_top_k
from src.data_contract import validate_contract


DATA = "data/telco.csv"
MODELS = "models"
os.makedirs(MODELS, exist_ok=True)

def _to_signature_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Cast integer-like columns to float64 so MLflow schema tolerates missing values at inference."""
    X_sig = X.copy()
    int_like = X_sig.select_dtypes(include=["int8","int16","int32","int64","Int64"]).columns
    if len(int_like) > 0:
        X_sig[int_like] = X_sig[int_like].astype("float64")
    return X_sig

def build_lr():
    # Higher max_iter to avoid convergence warnings on OHE features
    return LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        n_jobs=None,
        random_state=42,
    )


def build_xgb(scale_pos_weight=1.0):
    # Slightly stronger defaults; scale_pos_weight combats class imbalance
    return XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=1.5,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        reg_alpha=0.0,
        gamma=0.0,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )


def _save_feature_names(preproc, path):
    """
    Try to extract readable feature names from the ColumnTransformer.
    Falls back to generic names if unavailable.
    """
    names = None
    try:
        # sklearn >= 1.1
        names = list(preproc.get_feature_names_out())
    except Exception:
        try:
            # if you have a helper in preprocess.py
            from preprocess import get_feature_names  # type: ignore
            names = list(get_feature_names(preproc))
        except Exception:
            pass

    if names is None:
        # As a last resort, write generic names after a sample transform
        names = [f"f{i}" for i in range(1, 1 + 1_000)]  # placeholder; will be trimmed on use

    with open(path, "w", encoding="utf-8") as f:
        json.dump(names, f)


def train():
    # ---------- Load & validate ----------
    df = load_telco(DATA)
    validate_contract(df)

    # Pseudo-"next month" split via tenure (last 20% as test)
    df = df.sort_values("tenure")
    df["split"] = (df["tenure"] >= df["tenure"].quantile(0.8)).astype(int)
    train_df = df[df["split"] == 0].copy().reset_index(drop=True)
    test_df = df[df["split"] == 1].copy().reset_index(drop=True)

    X_train, y_train = split_X_y(train_df)
    X_test, y_test = split_X_y(test_df)

    preproc = build_preprocessor(X_train)

    # Class imbalance for XGB
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    spw = (neg / pos) if pos > 0 else 1.0

    runs = {
        "lr": Pipeline([("pre", preproc), ("clf", build_lr())]),
        "xgb": Pipeline([("pre", preproc), ("clf", build_xgb(scale_pos_weight=spw))]),
    }

    # ---------- Train & log ----------
    mlflow.set_experiment("telco-churn")
    best_name, best_pipe, best_auc = None, None, -1.0

    for name, pipe in runs.items():
        with mlflow.start_run(run_name=name):
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            roc = roc_auc_score(y_test, proba)
            prauc = average_precision_score(y_test, proba)

            thr, p, r, f2, ap = fbeta_threshold(y_test, proba, beta=2.0)
            rec10, topk_thr = recall_at_top_k(y_test, proba, k=0.10)

            # MLflow metric names cannot contain '@'
            mlflow.log_metrics(
                {
                    "roc_auc": float(roc),
                    "pr_auc": float(prauc),
                    "f2_pr_threshold": float(f2),
                    "precision_f2_thr": float(p),
                    "recall_f2_thr": float(r),
                    "recall_top10pct": float(rec10),
                    "top10pct_score_cutoff": float(topk_thr),
                }
            )

            # right after computing `proba` on X_test
            X_sig = _to_signature_frame(X_test)
            sig = infer_signature(X_sig, proba)

            try:
                # Newer MLflow
                mlflow.sklearn.log_model(
                    pipe,
                    name="model",
                    signature=sig,
                    input_example=X_sig.head(5),
                )
            except TypeError:
                # Backward compatibility
                mlflow.sklearn.log_model(
                    pipe,
                    artifact_path="model",
                    signature=sig,
                    input_example=X_sig.head(5),
                )

            # Track best by ROC-AUC (you could switch to PR-AUC if preferred)
            if roc > best_auc:
                best_name, best_pipe, best_auc = name, pipe, roc

                # Save decision threshold (PR-F2-optimal by default)
                with open(os.path.join(MODELS, "threshold.json"), "w", encoding="utf-8") as f:
                    json.dump({"threshold": float(thr), "note": "F2-opt on PR curve"}, f)

                # Save the full sklearn pipeline
                joblib.dump(best_pipe, os.path.join(MODELS, "pipeline.joblib"))

                # Save feature names for explanations
                _save_feature_names(
                    best_pipe.named_steps["pre"],
                    os.path.join(MODELS, "feature_names.json"),
                )

                # If best is XGB, also save raw booster for fast SHAP
                try:
                    xgb = best_pipe.named_steps["clf"]
                    if hasattr(xgb, "save_model"):
                        xgb.save_model(os.path.join(MODELS, "model_xgb.json"))
                except Exception:
                    pass

                # Log artifacts folder for convenience
                mlflow.log_artifacts("models", artifact_path="artifacts")

    print(f"Best: {best_name} AUC={best_auc:.3f}")


if __name__ == "__main__":
    train()
