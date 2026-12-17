# Phase 3 — Data loading and preprocessing

[Back to project README](../../README.md)

Run Bash commands from the repository root unless otherwise noted.

## Data Preparation

Data loading and validation are implemented in:

```text
src/azure_ml_school/common/data.py
```

### Data loading

The data loading function performs the following operations:

- Checks whether the dataset exists.
- Loads the CSV file.
- Checks whether required columns are available.
- Checks whether the dataset is empty.
- Replaces invalid sex values represented by a dot with missing values.
- Validates numerical columns.
- Checks for missing target labels.
- Checks for unknown target classes.

The dataset is then separated into:

- `X`: input features.
- `y`: target labels.

### Data preprocessing

Preprocessing is implemented in:

```text
src/azure_ml_school/common/preprocessing.py
```

The numerical features are:

```text
culmen_length_mm
culmen_depth_mm
flipper_length_mm
body_mass_g
```

The categorical features are:

```text
island
sex
```

Numerical preprocessing includes:

1. Missing-value imputation using the mean.
2. Feature standardization using StandardScaler.

Categorical preprocessing includes:

1. Missing-value imputation using the most frequent value.
2. One-hot encoding.
3. Handling previously unseen categories.

The numerical and categorical transformations are combined using a Scikit-learn `ColumnTransformer`.

### Preventing data leakage

The preprocessing pipeline is fitted separately within each cross-validation fold.

The validation data is transformed using preprocessing parameters learned only from the training data.

This prevents information from the validation data from leaking into model training.

After evaluation, the final preprocessing pipeline and model are fitted on the complete dataset.

## Verify data loading and preprocessing

```bash
uv run pytest tests/common/test_data.py tests/common/test_preprocessing.py -v
```

The tests use sample or synthetic data and check schema validation, missing values, numerical and categorical transformations, and unseen categories.

## References

- [Scikit-learn](https://scikit-learn.org/stable/)
- [Pandas](https://pandas.pydata.org/docs/)

---

## Navigation

- Previous: [Exploratory data analysis](../02-exploratory-data-analysis/README.md)
- Next: [Model training and evaluation](../04-model-training/README.md)
