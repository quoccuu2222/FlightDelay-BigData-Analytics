"""Train multi-class flight delay cause classifier with stratified evaluation."""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import time

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CAUSE_COLS = [
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

FEATURE_SETS = {
    "preflight": ["Month", "DayofMonth", "DayOfWeek", "Distance"],
    "post-pushback": ["Month", "DayofMonth", "DayOfWeek", "TaxiOut", "Distance"],
}


def load_flight_data(data_dir: str, start_year: int, end_year: int, nrows: int) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    years = {str(y) for y in range(start_year, end_year + 1)}
    selected = [f for f in files if any(y in os.path.basename(f) for y in years)]
    if not selected:
        raise FileNotFoundError(
            f"No CSV files matching years {start_year}-{end_year} found in '{data_dir}'."
        )

    dfs: list[pd.DataFrame] = []
    for path in selected:
        logger.info("Reading %s", path)
        try:
            df_temp = pd.read_csv(path, nrows=nrows, low_memory=False, encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning("UTF-8 decode failed for %s; retrying with latin1", path)
            df_temp = pd.read_csv(path, nrows=nrows, low_memory=False, encoding="latin1")
        dfs.append(df_temp)
    return pd.concat(dfs, ignore_index=True)


def build_model(num_classes: int, use_gpu: bool, random_state: int) -> XGBClassifier:
    return XGBClassifier(
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        objective="multi:softprob",
        num_class=num_classes,
        n_estimators=250,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=random_state,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flight delay cause classifier.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="hdfs_web")
    parser.add_argument("--mode", choices=sorted(FEATURE_SETS.keys()), default="preflight")
    parser.add_argument("--start-year", type=int, default=2002)
    parser.add_argument("--end-year", type=int, default=2008)
    parser.add_argument("--nrows-per-file", type=int, default=1_000_000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    start = time.time()
    features = FEATURE_SETS[args.mode]
    logger.info("Training delay cause classifier in mode='%s'", args.mode)

    df = load_flight_data(args.data_dir, args.start_year, args.end_year, args.nrows_per_file)
    df = df[features + CAUSE_COLS].dropna()
    df["MainCause"] = df[CAUSE_COLS].idxmax(axis=1)

    encoder = LabelEncoder()
    df["MainCauseCode"] = encoder.fit_transform(df["MainCause"])

    X = df[features]
    y = df["MainCauseCode"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    try:
        model = build_model(len(encoder.classes_), use_gpu=True, random_state=args.random_state)
        model.fit(X_train, y_train)
        device_used = "cuda"
    except Exception as exc:  # noqa: BLE001 — fall back cleanly when CUDA/GPU is unavailable
        logger.warning("GPU unavailable (%s). Falling back to CPU.", exc)
        model = build_model(len(encoder.classes_), use_gpu=False, random_state=args.random_state)
        model.fit(X_train, y_train)
        device_used = "cpu"

    y_pred = model.predict(X_test)
    report_str = classification_report(y_test, y_pred, target_names=encoder.classes_)
    report_dict = classification_report(
        y_test, y_pred, target_names=encoder.classes_, output_dict=True
    )
    logger.info("\n%s", report_str)

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "flight_cause_model.json")
    encoder_path = os.path.join(args.output_dir, "label_encoder.pkl")
    metrics_path = os.path.join(args.output_dir, "cause_metrics.json")

    model.save_model(model_path)
    joblib.dump(encoder, encoder_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "features": features,
                "device": device_used,
                "classes": encoder.classes_.tolist(),
                "rows_used": len(df),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                "classification_report": report_dict,
                "training_seconds": round(time.time() - start, 2),
            },
            f,
            indent=2,
        )

    logger.info("Saved model to %s, encoder to %s, metrics to %s", model_path, encoder_path, metrics_path)


if __name__ == "__main__":
    main()
