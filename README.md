# bootcamp-genai

## Overview

This project trains and compares four machine learning models to predict a patient's cancer risk level
(`Low`, `Medium`, or `High`). The input data is provided in a local Excel file, and the script reads that
dataset, prepares features, trains the models, and reports accuracy for each one.

## Data

The dataset lives in an Excel file at:

`ds/cancer-risk-factors (CODECADEMY).xlsx`

The script loads the Excel file, removes non-predictive columns, one-hot encodes categorical features, and
maps the target label `Risk_Level` to numeric classes.

## Data Preparation

The preprocessing steps are intentionally minimal and consistent across models:

- Column filtering: drops `Patient_ID`, `Cancer_Type`, and `Overall_Risk_Score` as non-predictive or
  leakage-prone fields.
- Target encoding: maps `Risk_Level` to integers (`Low`=0, `Medium`=1, `High`=2).
- Categorical handling: applies one-hot encoding to all categorical features with `drop_first=True` to
  avoid dummy-variable traps.
- Train/test split: uses an 80/20 split with `stratify=y` to preserve class distribution.

## Feature Scaling

Only the KNN model uses feature scaling via a `StandardScaler` inside a `Pipeline`. The scaler is fitted on
the training split and applied to the test split, which prevents data leakage. Tree-based models (Decision
Tree, Random Forest, Gradient Boosting) do not require scaling and are trained on the raw feature values.

## Models

The script trains and evaluates four models:

- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Gradient Boosting

Each model is trained on the same train/test split and evaluated using accuracy. A comparison table is printed
at the end.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```bash
python cancer_risk_prediction.py
```

## Output

When you run the script, it prints the accuracy for each model and a final table sorted by performance, so you
can quickly see which approach performs best on the dataset.

Sample output:

```text
Model comparison:
               Model  Accuracy
2      Random Forest      92.0
0                KNN      90.0
3  Gradient Boosting      89.0
1      Decision Tree      81.0
```
