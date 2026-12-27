# interncircle.project4
# Titanic Survival Classification (`interncircle.project4`)

A machine learning classification project using the Titanic dataset to predict passenger survival with a **Decision Tree Classifier**, compare it against a baseline model, evaluate performance with a confusion matrix, and diagnose overfitting across tree depths.

## Overview

The notebook [`interncircle_project4.ipynb`](interncircle_project4.ipynb) builds an end-to-end supervised learning workflow in Google Colab and exports the trained model (`titanic_model.pkl`) for use in **Project 05**.

## Problem Setup & Preprocessing

- **Dataset:** Built-in `titanic` dataset loaded via `seaborn.load_dataset('titanic')` (891 rows).
- **Target (`y`):** `survived` (`0` = No, `1` = Yes).
- **Features (`X`):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`.
- **Preprocessing:**
  - Imputed missing `age` and `fare` values with their medians.
  - Encoded `sex` as numeric (`male` → `0`, `female` → `1`).
- **Train/Test Split:** 80/20 stratified split (`random_state=42`) — **712 training rows** and **179 test rows**, kept strictly separate.

## Results & Model Evaluation

| Model | Test Accuracy | MSE | Notes |
|---|---|---|---|
| Baseline (`DummyClassifier`, `most_frequent`) | 61.45% | — | Always predicts *Did Not Survive* |
| **Decision Tree (`max_depth=4`)** | **77.09%** | **0.2291** | **+15.64 percentage points** over baseline |

### Confusion Matrix (Test Set: 138 / 179 correct)

- **True Negatives (104):** Correctly predicted did not survive.
- **True Positives (34):** Correctly predicted survived.
- **False Positives (6):** Predicted survived, actually did not.
- **False Negatives (35):** Predicted did not survive, actually did.

### Overfitting Check (Depths 1–15)

Training and test accuracy are plotted across `max_depth` values from `1` to `15`. At **depth 15**, training accuracy climbs to **95.4%** while test accuracy drops to **80.4%**, showing that deeper trees memorize the training data.

## Limitations

1. **Small & Historical Dataset:** Only 891 passengers from 1912; patterns will not generalize to modern events.
2. **Missing Information:** Important real-world factors (exact cabin location, lifeboat access, health) are absent.
3. **Imputed Values:** Filling missing ages with the median can slightly blur true patterns.
4. **Single Decision Tree Instability:** Small changes in the training data can produce a very different tree.

## Tech Stack

- **Python**
- **Pandas & NumPy** (data manipulation)
- **Scikit-learn** (`train_test_split`, `DummyClassifier`, `DecisionTreeClassifier`, metrics)
- **Matplotlib & Seaborn** (confusion matrix & overfitting plots, colorblind-friendly palette)
- **Joblib** (model export to `titanic_model.pkl`)
- **Google Colab** (execution environment)

## How to Run

1. Open [`interncircle_project4.ipynb`](interncircle_project4.ipynb) directly in **Google Colab** using the *Open in Colab* badge at the top of the notebook.
2. Or clone the repository and run it locally with Jupyter:
   ```bash
   git clone [https://github.com/pradeep250408/interncircle.project4.git](https://github.com/pradeep250408/interncircle.project4.git)
   cd interncircle.project4
   jupyter notebook interncircle_project4.ipynb
