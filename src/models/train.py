"""Model training module for Real-Time Glycemic Drift & Risk Monitoring."""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("models.train")


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def get_model(params: dict):
    model_name = params["train"]["model"]
    random_state = params["train"]["random_state"]

    if model_name == "linear_regression":
        logger.info("Model: LinearRegression")
        return LinearRegression(), {}

    if model_name == "random_forest":
        rf = params["train"]["random_forest"]
        logger.info(
            f"Model: RandomForestRegressor | "
            f"n_estimators={rf['n_estimators']} | max_depth={rf['max_depth']}"
        )
        return RandomForestRegressor(
            n_estimators=rf["n_estimators"],
            max_depth=rf["max_depth"],
            min_samples_split=rf["min_samples_split"],
            random_state=random_state,
        ), rf

    raise ValueError(f"Unknown model type: '{model_name}'")


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }
    logger.info(
        f"Test metrics -> MAE: {metrics['mae']:.2f} | "
        f"RMSE: {metrics['rmse']:.2f} | R2: {metrics['r2']:.4f}"
    )
    return metrics


def save_metrics(metrics: dict, output_path: str = "metrics.json") -> None:
    with open(output_path, "w") as f:
        json.dump({k: round(v, 4) for k, v in metrics.items()}, f, indent=2)
    logger.info(f"Metrics saved -> {output_path}")


def main():
    params = load_params()

    features_path = params["data"]["features_path"]
    target_col = params["features"]["target"]
    test_size = params["data"]["test_size"]
    random_state = params["train"]["random_state"]
    artifact_path = params["model"]["artifact_path"]

    Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    model, _ = get_model(params)
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)
    save_metrics(metrics, "metrics.json")

    joblib.dump(model, artifact_path)
    logger.info(f"Saved model -> {artifact_path}")


if __name__ == "__main__":
    main()
