from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "species"

NUMERICAL_FEATURES = [
    "culmen_length_mm",
    "culmen_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]

CATEGORICAL_FEATURES = [
    "island",
    "sex",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

TARGET_CLASSES = {
    "Adelie",
    "Chinstrap",
    "Gentoo",
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the Penguins dataset."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    required_columns = set(FEATURES + [TARGET])
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data.empty:
        raise ValueError("Dataset is empty.")

    # Replace the known ambiguous categorical value.
    data["sex"] = data["sex"].replace(".", np.nan)

    # Validate numerical feature types.
    for column in NUMERICAL_FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

    # Validate target labels.
    if data[TARGET].isna().any():
        raise ValueError("Dataset contains missing target labels.")

    unexpected_classes = set(data[TARGET].unique()) - TARGET_CLASSES

    if unexpected_classes:
        raise ValueError(f"Unexpected target classes: {sorted(unexpected_classes)}")

    return data


def split_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features from target labels."""

    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    return X, y
