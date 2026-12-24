"""Data processing module for Real-Time Glycemic Drift & Risk Monitoring."""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("data.process")


def load_params(params_path: str = "params.yaml") -> dict:
    """Load pipeline parameters from params.yaml."""
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    logger.info(f"Loaded parameters from {params_path}")
    return params


def load_data(raw_path: str) -> pd.DataFrame:
    """Load raw CGM telemetry CSV data."""
    path = Path(raw_path)
    if not path.exists():
        logger.error(f"Raw data file not found: {raw_path}")
        sys.exit(1)

    df = pd.read_csv(path)
    logger.info(f"Loaded raw data: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def remove_duplicates_and_glitches(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and impossible sensor readings."""
    df_clean = df.copy()

    n_dups = df_clean.duplicated().sum()
    if n_dups > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)
        logger.info(f"Removed {n_dups} duplicate rows.")

    # Replace impossible physiological/sensor sentinel values with NaN so they get imputed
    glitch_glucose = (df_clean["glucose_mg_dl"] < 20) | (df_clean["glucose_mg_dl"] > 600)
    if glitch_glucose.sum() > 0:
        logger.info(f"Replaced {glitch_glucose.sum()} impossible glucose values with NaN.")
        df_clean.loc[glitch_glucose, "glucose_mg_dl"] = np.nan

    glitch_hr = (df_clean["heart_rate_bpm"] < 30) | (df_clean["heart_rate_bpm"] > 230)
    if glitch_hr.sum() > 0:
        logger.info(f"Replaced {glitch_hr.sum()} impossible heart_rate values with NaN.")
        df_clean.loc[glitch_hr, "heart_rate_bpm"] = np.nan

    return df_clean


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numerical, mode for categorical."""
    df_clean = df.copy()
    missing_summary = df_clean.isnull().sum()
    missing_cols = missing_summary[missing_summary > 0]

    if missing_cols.empty:
        logger.info("No missing values detected.")
        return df_clean

    for col in missing_cols.index:
        n_missing = missing_cols[col]
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            fill_value = df_clean[col].median()
            strategy = "median"
        else:
            fill_value = df_clean[col].mode()[0]
            strategy = "mode"

        df_clean[col] = df_clean[col].fillna(fill_value)
        logger.info(f"  Imputed {n_missing} missing values in '{col}' using {strategy} = {fill_value}")

    return df_clean


def remove_outliers(df: pd.DataFrame, target_col: str = "risk_score") -> pd.DataFrame:
    """Remove impossible/corrupted target values outside the valid [0, 100] risk_score range.

    Note: A naive 1.5*IQR filter would mistakenly remove legitimate high-risk
    hypoglycemia/hyperglycemia events (scores 45-98). Domain bounds [0, 100]
    preserve real clinical emergencies while removing corrupted values (e.g., 185.0).
    """
    df_clean = df.copy()
    n_before = len(df_clean)

    df_clean = df_clean[df_clean[target_col].between(0.0, 100.0)].reset_index(drop=True)
    n_removed = n_before - len(df_clean)
    logger.info(f"Removed {n_removed} out-of-range '{target_col}' rows (valid: [0, 100]). Remaining: {len(df_clean)}")
    return df_clean


def validate_output(df: pd.DataFrame, target_col: str) -> None:
    """Basic validation of the cleaned dataframe before saving."""
    assert len(df) > 0, "Cleaned dataframe is empty."
    assert target_col in df.columns, f"Target column '{target_col}' missing."
    assert df.isnull().sum().sum() == 0, "Cleaned dataframe still has missing values."
    logger.info(f"Validation passed. Final shape: {df.shape}")


def main():
    params = load_params()
    raw_path = params["data"]["raw_path"]
    cleaned_path = params["data"]["cleaned_path"]
    target_col = params["features"]["target"]

    Path(cleaned_path).parent.mkdir(parents=True, exist_ok=True)

    df = load_data(raw_path)
    df = remove_duplicates_and_glitches(df)
    df = handle_missing_values(df)
    df = remove_outliers(df, target_col=target_col)
    validate_output(df, target_col=target_col)

    df.to_csv(cleaned_path, index=False)
    logger.info(f"Saved cleaned data -> {cleaned_path}")


if __name__ == "__main__":
    main()
