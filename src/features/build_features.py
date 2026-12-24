"""Feature engineering module for Real-Time Glycemic Drift & Risk Monitoring."""

import logging
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("features.build")


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive glucose_drift (15-min glycemic change in mg/dL) from CGM readings."""
    df_out = df.copy()
    df_out["glucose_drift"] = df_out["glucose_mg_dl"] - df_out["prev_glucose_mg_dl"]
    logger.info(
        f"Created 'glucose_drift' feature "
        f"(range: {df_out['glucose_drift'].min():.1f} to {df_out['glucose_drift'].max():.1f} mg/dL)"
    )
    return df_out


def build_preprocessor(numerical_features: list, categorical_features: list) -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numerical scaling and categorical encoding."""
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    logger.info(f"Built preprocessor | numerical: {numerical_features}")
    logger.info(f"                   | categorical: {categorical_features}")
    return preprocessor


def main():
    params = load_params()

    cleaned_path = params["data"]["cleaned_path"]
    target_col = params["features"]["target"]
    numerical_features = params["features"]["numerical"]
    categorical_features = params["features"]["categorical"]

    preprocessor_path = params["model"]["preprocessor_path"]
    features_path = params["data"]["features_path"]

    Path(preprocessor_path).parent.mkdir(parents=True, exist_ok=True)
    Path(features_path).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path)
    logger.info(f"Loaded cleaned data: {df.shape}")

    df = create_features(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    preprocessor = build_preprocessor(numerical_features, categorical_features)
    X_transformed = preprocessor.fit_transform(X)

    feature_names = preprocessor.get_feature_names_out()
    logger.info(f"Output features ({len(feature_names)}): {list(feature_names)}")

    joblib.dump(preprocessor, preprocessor_path)
    logger.info(f"Saved preprocessor -> {preprocessor_path}")

    df_features = pd.DataFrame(X_transformed, columns=feature_names)
    df_features[target_col] = y.values
    df_features.to_csv(features_path, index=False)
    logger.info(f"Saved features dataset -> {features_path}")


if __name__ == "__main__":
    main()
