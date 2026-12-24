# Workstation Rental Price-Tier Prediction

This project is a Jupyter notebook-based machine learning solution for predicting the
`price_tier` of workstation rental listings. It compares XGBoost, CatBoost, and
LightGBM models, then uses the best-performing LightGBM setup to generate a Kaggle
submission.

The training workflow includes exploratory analysis, unseen-operator validation,
domain-specific feature engineering, target encoding, hyperparameter tuning, class
probability calibration, error analysis, and final test predictions.

## Notebook

- `24f2006026-notebook-2026t3 (8).ipynb` - End-to-end training, evaluation, and submission
  workflow.

## Dataset

The notebook expects the following files from the Kaggle competition:

- `train.csv` - 279,746 labeled training rows
- `test.csv` - 114,538 test rows
- `sample_submission.csv` - Submission format reference

The target variable is `price_tier`, with classes `1`, `2`, `3`, and `4`.

In the current notebook, the files are loaded from:

```text
/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset/
```

For local execution, download the data and update `train_raw`, `test_raw`, and
`sample_submission` paths in the first code cell.

## Environment Setup

Python 3.13 was used in the notebook environment.

```bash
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

Install the exported dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install lightgbm xgboost catboost
python -m pip install jupyter
```

The gradient-boosting packages are used directly by the notebook and may need to be
installed separately if they are not present in the provided environment.

## Run the Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open `24f2006026-notebook-2026t3 (8).ipynb`, update the dataset paths if needed,
and run all cells from top to bottom.

The notebook is designed for a Kaggle runtime, but it can run locally if the dataset
is available and the required packages are installed.

## Workflow

1. **Load and inspect data**
   - Data types, shape, missing values, duplicates, target balance, and numeric summaries.

2. **Explore data**
   - Train/test distribution shifts.
   - Feature relationships with `price_tier`.
   - Median feature values across tiers.

3. **Create a validation strategy**
   - Split validation to keep unseen operator groups disjoint.
   - Reserve a calibration half for class-multiplier tuning.
   - Keep an untouched evaluation half for honest model comparison.

4. **Engineer features**
   - Operator and metro aggregates.
   - Date, tenure, capacity, booking, and review features.
   - Missing-value indicators.
   - Facility code indicators.
   - Smoothed and out-of-fold target encodings.

5. **Train and tune models**
   - Untuned XGBoost and CatBoost baselines.
   - RandomizedSearchCV tuning for LightGBM.
   - Full-data LightGBM training with early stopping.

6. **Calibrate predictions**
   - Tune class multipliers on the calibration half.
   - Optimize macro F1.

7. **Analyze errors**
   - Macro F1 and accuracy.
   - Classification reports and confusion matrices.
   - Seen-versus-unseen operator performance.
   - Per-metro performance.

8. **Produce submission**
   - Retrain LightGBM on all labeled rows.
   - Apply the calibrated class multipliers.
   - Export `submission.csv`.

## Output

The final code cell creates:

```text
submission.csv
```

The submission contains:

| Column | Description |
| --- | --- |
| `ID` | Test row `space_id` |
| `price_tier` | Predicted class: `1`, `2`, `3`, or `4` |

The notebook also displays model-comparison charts, confusion matrices, feature
importance, seen/unseen operator results, metro-level results, and train-versus-test
class distributions.
