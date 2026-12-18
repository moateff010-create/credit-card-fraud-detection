# Credit Card Fraud Detection

Detecting fraudulent credit card transactions on a highly imbalanced dataset using **SMOTE** and **XGBoost**, evaluated with precision-recall metrics.

## Overview

Fraud is rare, so a model that predicts "not fraud" for everything would look 99.8% accurate while being useless. This project focuses on the metrics that matter for imbalanced problems: precision, recall, and the precision-recall curve.

## Dataset

- **Source:** Credit Card Fraud Detection dataset (`creditcard.csv`, European cardholders, Kaggle / ULB)
- **Features:** `V1` to `V28` (anonymized PCA components), `Time`, `Amount`
- **Target:** `Class` (1 = fraud, 0 = legitimate)
- **Imbalance:** frauds are only a tiny fraction of all transactions (about 0.17%)

## Project Pipeline

1. **Exploratory Data Analysis**
   - Shape, missing values, and class distribution (counts and percentages)
   - Amount statistics for fraudulent transactions
   - Class distribution on a log scale and amount distribution per class
2. **Preprocessing**
   - `RobustScaler` applied to `Amount` and `Time` (robust to outliers), producing `Scaled Amount` and `Scaled Time`
   - Original `Time` and `Amount` columns dropped
3. **Train/Test Split**
   - 80/20 split with `stratify=y`, so both sets keep the same fraud ratio
4. **Handling Imbalance**
   - `SMOTE` applied **only to the training set**, so the test set stays realistic
5. **Modeling**
   - `XGBClassifier` trained on the resampled training data
   - Custom decision threshold of **0.85** instead of the default 0.5, to favor precision
6. **Evaluation**
   - Classification report (precision, recall, F1 per class)
   - Precision-Recall curve with PR-AUC
   - Top 10 most important features

## Model Configuration

| Parameter | Value |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | 7 |
| `learning_rate` | 0.1 |
| `random_state` | 42 |
| Decision threshold | 0.85 |

## Results

| Metric (fraud class) | Value |
|---|---|
| Precision | _add from your classification report_ |
| Recall | _add from your classification report_ |
| F1-score | _add from your classification report_ |
| PR-AUC | _add from the PR curve legend_ |

## Getting Started

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
```

### Run

1. Download `creditcard.csv` from Kaggle.
2. Update the path at the top of `creditcard.py`:

```python
df = pd.read_csv(r"D:/datasets/creditcard.csv")
```

3. Run the script:

```bash
python creditcard.py
```

## Project Structure

```
.
├── creditcard.py   # EDA, scaling, SMOTE, XGBoost, evaluation, feature importance
└── README.md
```

## Notes and Possible Improvements

- The threshold of 0.85 was chosen by looking at test-set results. For a stricter evaluation, pick the threshold on a separate validation set or with cross-validation, and keep the test set untouched until the end.
- The scalers are fitted on the full dataset before the split. Fitting them on the training set only avoids a small amount of information leaking from the test set.
- Compare SMOTE against `scale_pos_weight` in XGBoost, which often works well without creating synthetic samples.
- Use `StratifiedKFold` cross-validation for more reliable estimates, since the test set contains very few fraud cases.

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost
