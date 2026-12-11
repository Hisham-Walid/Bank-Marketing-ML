# Bank Marketing — Machine Learning Classification

Predict whether a customer will subscribe to a bank term deposit using the UCI Bank Marketing dataset.

## Project highlights

- Exploratory data analysis and feature engineering
- Leakage-aware preprocessing with scikit-learn pipelines
- Comparison of seven classification algorithms
- Stratified cross-validation and held-out evaluation using ROC-AUC, average precision, F1, recall and accuracy

## Getting started

Install dependencies with `python -m pip install -r requirements.txt` and run `python train.py`, or open `Bank_Marketing_ML_Project.ipynb` in Jupyter.

## Dataset

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), 45,211 records. Source: S. Moro, R. Laureano and P. Cortez (2011), *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*, ESM 2011, pp. 117–121.

This is an educational benchmark, not a production banking system. Random stratified validation does not measure future-time performance.
