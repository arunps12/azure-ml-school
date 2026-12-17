# Phase 2 — Exploratory data analysis

[Back to project README](../../README.md)

Run Bash commands from the repository root unless otherwise noted.

## Dataset

Use `data/penguins.csv` downloaded in [Project initialization and environment setup](../01-project-setup/README.md).

### Dataset features

| Column | Type | Description |
|---|---|---|
| `island` | Categorical | Island where the penguin was observed |
| `culmen_length_mm` | Numerical | Length of the penguin's bill |
| `culmen_depth_mm` | Numerical | Depth of the penguin's bill |
| `flipper_length_mm` | Numerical | Length of the flipper |
| `body_mass_g` | Numerical | Body mass in grams |
| `sex` | Categorical | Sex of the penguin |
| `species` | Target | Penguin species |

### Target classes

The model predicts one of three species:

- Adelie
- Chinstrap
- Gentoo

The original dataset contains 344 observations.

The target distribution is:

| Species | Observations |
|---|---:|
| Adelie | 152 |
| Chinstrap | 68 |
| Gentoo | 124 |
| Total | 344 |

### Machine learning problem

This is a supervised multiclass classification problem.

The model uses six input features to predict the penguin species.

## Exploratory Data Analysis

Exploratory data analysis is implemented in:

```text
notebooks/eda.ipynb
```

The notebook is used to understand the dataset before model development.

It includes:

- Loading the dataset.
- Checking dataset dimensions.
- Inspecting column names and data types.
- Checking missing values.
- Checking target class distribution.
- Examining numerical features.
- Examining categorical features.
- Visualizing feature distributions.
- Examining relationships between features.
- Exploring correlations between numerical features.
- Comparing features across penguin species.

### Run the notebook

Open the project:

```bash
code .
```

Open:

```text
notebooks/eda.ipynb
```

Select the Python environment from:

```text
.venv/bin/python
```

Run all notebook cells.

If the Python kernel is not available, register it:

```bash
uv run python -m ipykernel install \
    --user \
    --name azure-ml-school \
    --display-name "Python (Azure ML School)"
```

The notebook is intended for exploration only.

The production preprocessing logic is implemented separately in the Python package.

The notebook does not permanently modify the original dataset.

## What to record

Check the shape, data types and missing values. The dataset contains 344 rows and 7 columns; four numerical columns have 342 non-null values and the sex column has 334 non-null values before invalid categories are normalized. Review the class distribution and feature patterns in the notebook. Keep data cleaning and preprocessing used by training in the reusable Python package, not in notebook cells.

## References

- [Pandas](https://pandas.pydata.org/docs/)
- [NumPy](https://numpy.org/doc/)
- [Matplotlib](https://matplotlib.org/stable/)
- [Seaborn](https://seaborn.pydata.org/)

---

## Navigation

- Previous: [Project initialization and environment setup](../01-project-setup/README.md)
- Next: [Data loading and preprocessing](../03-data-preprocessing/README.md)
