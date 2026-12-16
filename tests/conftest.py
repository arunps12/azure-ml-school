from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Return a small synthetic Penguins dataset."""

    return pd.DataFrame(
        {
            "species": [
                "Adelie",
                "Adelie",
                "Chinstrap",
                "Chinstrap",
                "Gentoo",
                "Gentoo",
            ],
            "island": [
                "Torgersen",
                "Torgersen",
                "Dream",
                "Dream",
                "Biscoe",
                "Biscoe",
            ],
            "culmen_length_mm": [39.1, 40.2, 46.5, 48.7, 49.2, 50.1],
            "culmen_depth_mm": [18.7, 17.9, 17.9, 18.5, 15.2, 15.8],
            "flipper_length_mm": [181, 190, 192, 198, 215, 220],
            "body_mass_g": [3750, 3800, 3500, 3900, 5000, 5200],
            "sex": [
                "MALE",
                "FEMALE",
                "FEMALE",
                "MALE",
                "MALE",
                "FEMALE",
            ],
        }
    )


@pytest.fixture
def sample_data_with_missing(
    sample_data: pd.DataFrame,
) -> pd.DataFrame:
    """Return synthetic data containing missing values."""

    data = sample_data.copy()

    data.loc[0, "culmen_length_mm"] = np.nan
    data.loc[1, "culmen_depth_mm"] = np.nan
    data.loc[2, "flipper_length_mm"] = np.nan
    data.loc[3, "body_mass_g"] = np.nan
    data.loc[4, "sex"] = np.nan
    data.loc[5, "island"] = np.nan

    return data


@pytest.fixture
def sample_csv(
    tmp_path: Path,
    sample_data: pd.DataFrame,
) -> Path:
    """Create a temporary CSV file for testing."""

    path = tmp_path / "penguins.csv"
    sample_data.to_csv(path, index=False)

    return path
