# 🏦 Bank Marketing — Machine Learning Classification

Predict whether a customer will subscribe to a term deposit after a telephone marketing campaign, using the **UCI Bank Marketing** dataset.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org/) [![Dataset](https://img.shields.io/badge/Dataset-UCI%20Bank%20Marketing-green)](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## What this project demonstrates

- Data validation and exploratory analysis (distributions, missing values, class balance)
- Leakage-aware preprocessing with scikit-learn **Pipeline** and **ColumnTransformer**
- Categorical encoding, numeric imputation and feature scaling **inside cross-validation**
- Seven classification algorithms: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN, SVM, and Gaussian Naive Bayes
- Stratified training/test split and stratified cross-validation
- Metrics suitable for an imbalanced dataset: **ROC-AUC, average precision, recall, F1 and accuracy**
- ROC curves, confusion matrix, feature importance, and optional hyperparameter tuning

## Project structure

```text
Bank-Marketing-ML/
├── Bank_Marketing_ML_Project.ipynb  # Guided educational notebook
├── train.py                         # Reproducible command-line experiment
├── requirements.txt
├── tests/test_pipeline.py           # Fast smoke tests with synthetic data
├── .github/workflows/ci.yml         # Automated tests
├── .gitignore
└── README.md
```

**Dataset consistency:** The original uploaded classroom notebook referenced the *Bank Marketing Additional* dataset (41,188 rows × 21 columns), but the two accompanying CSVs were the earlier *Bank Marketing* dataset (45,211 rows × 17 columns). This publication consistently uses **bank-full.csv** from the latter. The notebook has been reorganized to use reusable functions and leakage-aware evaluation, so some figures differ from the source classroom notebook.

## Quick start

1. Clone this repository and open the project directory.
2. Optionally create and activate a Python virtual environment.
3. Install the requirements:

```bash
python -m pip install -r requirements.txt
```

4. Run the experiment:

```bash
python train.py
```

5. Or open **Bank_Marketing_ML_Project.ipynb** in Jupyter, select the environment, and run the notebook from top to bottom.

**Data download:** The program downloads the public UCI data and caches it as `data/bank-full.csv` on the first run. If you already have `bank-full.csv`, run `python train.py --data path/to/bank-full.csv` without downloading.

### Options

```bash
python train.py --max-rows 5000      # Faster stratified experiment
python train.py --max-rows 0         # Full 45,211-row dataset (slower)
python train.py --skip-cv            # Skip cross-validation for a quick smoke run
python train.py --tune               # Optional Random Forest grid search
python train.py --output-dir reports # Output directory
```

By default, the experiment takes a **stratified 10,000-row sample** to keep CPU and memory requirements modest. Outputs are written to `reports/`: `model_comparison.csv`, `roc_curves.png`, `confusion_matrix.png`, and `feature_importance.png`. The results depend on sampling and installed versions; **no performance score is reported in this README without a run on the stated setup**.

## Workflow and methodology

**Target:** `y` — whether a customer subscribed (`yes` / `no`). We drop **`duration`** because call duration is unknown before a marketing call, making it inappropriate for pre-call prediction. We convert `pdays = -1` (never previously contacted) into a missing numeric value and add a separate `previously_contacted` flag.

**Evaluation:** We stratify the train/test split, use three-fold stratified cross-validation on the training data to select the model by **CV ROC-AUC**, then examine held-out test metrics. Imputation, encoding and scaling are fitted **inside each fold** using sklearn pipelines. We also report *average precision*, which is informative for the rare subscription class, alongside F1, recall and accuracy.

**Limitations:** This educational benchmark is not a deployable banking system. The dataset is old and class-imbalanced, and its source records are ordered by time. A random stratified split is useful for an introductory ML comparison but **does not estimate future-time performance**. Production use requires chronological validation, monitoring for distribution changes, probability calibration, fairness assessment and threshold tuning based on business costs. Comparing all test scores is exploratory; selection uses training-fold CV by default.

## Data attribution

Source: [UCI Machine Learning Repository — Bank Marketing (dataset 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing). Dataset DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306).

> S. Moro, R. Laureano, and P. Cortez (2011). *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*. Proceedings of ESM'2011, pp. 117–121.

The raw dataset, duplicate CSVs, notebook plot artifacts, and course-material ZIP are intentionally excluded from version control; `train.py` downloads the source dataset automatically.
