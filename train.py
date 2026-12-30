"""Train binary flight delay classifier (DepDelay > 15 min) without train/test leakage.

Notes:
- Train/test split is performed BEFORE oversampling the minority class so test metrics
  reflect untouched real-world distribution.
- Use --mode preflight (default) to exclude TaxiOut (unavailable before pushback and
  a source of target leakage for pre-departure prediction).
- Use --mode post-pushback only to reproduce compatibility with legacy models that
  expect TaxiOut as an input feature.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import time

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from xgboost import XGBClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

FEATURE_SETS = {
    "preflight": ["Month", "DayofMonth", "DayOfWeek", "Distance"],
    "post-pushback": ["Month", "DayofMonth", "DayOfWeek", "TaxiOut", "Distance"],
}


def load_flight_data(data_dir: str, start_year: int, end_year: int, nrows: int) -> pd.DataFrame:
    pattern = os.path.join(data_dir, "*.csv")
    files = sorted(glob.glob(pattern))
    years = {str(y) for y in range(start_year, end_year + 1)}
    selected = [f for f in files if any(y in os.path.basename(f) for y in years)]
    if not selected:
        raise FileNotFoundError(
            f"No CSV files matching years {start_year}-{end_year} found in '{data_dir}'."
        )

    logger.info("Loading %d CSV files: %s", len(selected), selected)
    dfs: list[pd.DataFrame] = []
    for path in selected:
        try:
            df_temp = pd.read_csv(path, nrows=nrows, low_memory=False, encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning("UTF-8 decode failed for %s; retrying with latin1", path)
            df_temp = pd.read_csv(path, nrows=nrows, low_memory=False, encoding="latin1")
        dfs.append(df_temp)

    combined = pd.concat(dfs, ignore_index=True)
    logger.info("Combined dataset shape: %s", combined.shape)
    return combined


def oversample_training_set(
    X_train: pd.DataFrame, y_train: pd.Series, ratio: float = 0.5, random_state: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """Oversample minority class on the training split only."""
    train_df = X_train.copy()
    train_df["_target"] = y_train.values

    majority = train_df[train_df["_target"] == 0]
    minority = train_df[train_df["_target"] == 1]
    if majority.empty or minority.empty:
        logger.warning("One class missing in training split; skipping oversampling.")
        return X_train, y_train

    target_count = max(len(minority), int(len(majority) * ratio))
    minority_up = resample(
        minority,
        replace=True,
        n_samples=target_count,
        random_state=random_state,
    )
    balanced = pd.concat([majority, minority_up], ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return balanced.drop(columns=["_target"]), balanced["_target"]


def build_model(use_gpu: bool, random_state: int) -> XGBClassifier:
    params = {
        "n_estimators": 250,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 2,
        "eval_metric": "logloss",
        "random_state": random_state,
        "tree_method": "hist",
        "device": "cuda" if use_gpu else "cpu",
    }
    return XGBClassifier(**params)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flight delay XGBoost classifier.")
    parser.add_argument("--data-dir", default="data", help="Directory containing flight CSVs.")
    parser.add_argument("--output-dir", default="hdfs_web", help="Where to save model and metrics.")
    parser.add_argument("--mode", choices=sorted(FEATURE_SETS.keys()), default="preflight")
    parser.add_argument("--start-year", type=int, default=2002)
    parser.add_argument("--end-year", type=int, default=2008)
    parser.add_argument("--nrows-per-file", type=int, default=1_000_000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    start = time.time()
    features = FEATURE_SETS[args.mode]
    logger.info("Training delay classifier in mode='%s' with features=%s", args.mode, features)

    df = load_flight_data(args.data_dir, args.start_year, args.end_year, args.nrows_per_file)
    required_cols = list(dict.fromkeys(features + ["DepDelay", "Cancelled"]))
    df = df[required_cols].dropna()
    df["Delayed"] = (df["DepDelay"] > 15).astype(int)
    logger.info("Usable rows: %d | Delay rate: %.4f", len(df), df["Delayed"].mean())

    X = df[features]
    y = df["Delayed"]

    # Split BEFORE oversampling to avoid train/test data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )
    X_train_bal, y_train_bal = oversample_training_set(
        X_train, y_train, ratio=0.5, random_state=args.random_state
    )
    logger.info(
        "Split complete | Train (balanced): %s | Test (untouched): %s",
        y_train_bal.value_counts().to_dict(),
        y_test.value_counts().to_dict(),
    )

    try:
        model = build_model(use_gpu=True, random_state=args.random_state)
        model.fit(X_train_bal, y_train_bal)
        device_used = "cuda"
    except Exception as exc:  # noqa: BLE001 — fall back cleanly when CUDA/GPU is unavailable
        logger.warning("GPU unavailable (%s). Falling back to CPU.", exc)
        model = build_model(use_gpu=False, random_state=args.random_state)
        model.fit(X_train_bal, y_train_bal)
        device_used = "cpu"

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, output_dict=True)
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred).tolist()

    logger.info("\n%s", classification_report(y_test, y_pred))
    logger.info("ROC-AUC (untouched test set): %.4f", roc_auc)

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "flight_delay_model.json")
    metrics_path = os.path.join(args.output_dir, "delay_metrics.json")
    model.save_model(model_path)

    metrics_payload = {
        "mode": args.mode,
        "features": features,
        "device": device_used,
        "rows_used": len(df),
        "delay_rate": float(df["Delayed"].mean()),
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "training_seconds": round(time.time() - start, 2),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    logger.info("Saved model to %s and metrics to %s", model_path, metrics_path)


if __name__ == "__main__":
    main()
