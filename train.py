"""Train and compare classification models on UCI Bank Marketing (bank-full.csv).

Usage:
    python train.py [--data path/to/bank-full.csv] [--max-rows 10000] [--tune]
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    f1_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_URL = 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'
RANDOM_STATE = 42


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Read a supplied CSV, a locally cached copy, or UCI's nested ZIP download."""
    if data_path:
        path = Path(data_path)
        if not path.is_file():
            raise FileNotFoundError(f'Dataset not found: {path}')
        return _validate_data(pd.read_csv(path, sep=';'))
    cache = Path('data') / 'bank-full.csv'
    if cache.is_file():
        return _validate_data(pd.read_csv(cache, sep=';'))
    print('Downloading bank-full.csv from UCI Machine Learning Repository...')
    try:
        with urlopen(DATA_URL, timeout=45) as response:
            downloaded = response.read()
        with zipfile.ZipFile(io.BytesIO(downloaded)) as outer:
            inner_bytes = outer.read('bank.zip')
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
            csv_bytes = inner.read('bank-full.csv')
    except Exception as exc:
        raise RuntimeError(
            'UCI download failed. Download bank-full.csv from the UCI Bank Marketing '
            'dataset and run: python train.py --data /path/to/bank-full.csv'
        ) from exc
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(csv_bytes)
    return _validate_data(pd.read_csv(io.BytesIO(csv_bytes), sep=';'))


def _validate_data(df: pd.DataFrame) -> pd.DataFrame:
    needed = {'y', 'duration', 'age', 'job', 'pdays', 'balance'}
    missing = needed.difference(df.columns)
    if missing:
        raise ValueError(f'Incompatible dataset: missing columns {sorted(missing)}. '
                         'Use bank-full.csv, not bank-additional-full.csv.')
    if not df['y'].isin(['yes', 'no']).all():
        raise ValueError('Expected target y with yes/no labels.')
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Remove post-call duration and prepare raw features for fold-wise preprocessing."""
    X = df.drop(columns=['y', 'duration']).copy()
    # -1 means a previous contact never occurred, rather than -1 elapsed days.
    X['previously_contacted'] = (X['pdays'] != -1).astype(int)
    X['pdays'] = X['pdays'].replace(-1, np.nan)
    # Interpret 'unknown' as missing. Imputation happens *inside* the pipeline.
    X = X.replace('unknown', np.nan)
    y = df['y'].map({'no': 0, 'yes': 1}).astype(int)
    return X, y


def make_pipeline(X: pd.DataFrame, classifier) -> Pipeline:
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = X.select_dtypes(exclude='number').columns.tolist()
    preprocessing = ColumnTransformer([
        ('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), numeric),
        ('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), categorical),
    ])
    return Pipeline([('preprocess', preprocessing), ('model', classifier)])


def make_models() -> dict:
    """Seven models from the source notebook with explicit reproducible settings."""
    return {
        'Logistic Regression': LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(min_samples_leaf=10, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=11),
        'SVM': SVC(kernel='rbf', random_state=RANDOM_STATE),
        'Naive Bayes': GaussianNB(),
    }


def _scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    clf = model.named_steps['model']
    if hasattr(clf, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_models(
    df: pd.DataFrame, max_rows: int = 10000, do_cv: bool = True,
    tune: bool = False, output_dir: str | Path = 'reports',
) -> tuple[pd.DataFrame, dict]:
    """Stratified sampling, split, CV, test evaluation, plots and CSV report."""
    if max_rows < 0:
        raise ValueError('max_rows must be non-negative; use 0 for the full dataset')
    if max_rows and len(df) > max_rows:
        if max_rows < 100:
            raise ValueError('max_rows should be 100 or greater for stratified evaluation')
        df, _ = train_test_split(
            df, train_size=max_rows, stratify=df['y'], random_state=RANDOM_STATE)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fitted = {}
    fig, ax = plt.subplots(figsize=(8.5, 6))
    print(f'Analyzing {len(df):,} samples; {len(X_train):,} train / {len(X_test):,} test')
    print(f'Subscription rate: {y.mean():.1%} (minority class)')
    for name, classifier in make_models().items():
        pipe = make_pipeline(X_train, classifier)
        crossval_auc = float('nan')
        if do_cv:
            crossval_auc = cross_val_score(
                pipe, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=1).mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        confidence = _scores(pipe, X_test)
        auc = roc_auc_score(y_test, confidence)
        fpr, tpr, _ = roc_curve(y_test, confidence)
        ax.plot(fpr, tpr, label=f'{name} (AUC {auc:.3f})')
        rows.append({
            'Model': name,
            'CV ROC-AUC': crossval_auc,
            'Test ROC-AUC': auc,
            'Average Precision': average_precision_score(y_test, confidence),
            'F1 (positive)': f1_score(y_test, pred, zero_division=0),
            'Recall (positive)': recall_score(y_test, pred, zero_division=0),
            'Accuracy': accuracy_score(y_test, pred),
        })
        fitted[name] = pipe
        print(f'{name:20} | test ROC-AUC {auc:.3f} | AP {rows[-1]["Average Precision"]:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', label='Chance')
    ax.set(xlabel='False positive rate', ylabel='True positive rate',
           title='Held-out test ROC curves')
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'roc_curves.png', dpi=150)
    plt.close(fig)

    selection_metric = 'CV ROC-AUC' if do_cv else 'Test ROC-AUC'
    comparison = pd.DataFrame(rows).sort_values(selection_metric, ascending=False)
    comparison.to_csv(out / 'model_comparison.csv', index=False)
    best_name = str(comparison.iloc[0]['Model'])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        fitted[best_name], X_test, y_test, display_labels=['No', 'Yes'],
        cmap='Blues', ax=ax, values_format='d')
    ax.set_title(f'Selected by {selection_metric}: {best_name}')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=150)
    plt.close(fig)

    # Importance plot for the random forest, including expanded OHE columns.
    rf = fitted['Random Forest']
    names = rf.named_steps['preprocess'].get_feature_names_out()
    imp = pd.Series(rf.named_steps['model'].feature_importances_, index=names)
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.nlargest(15).sort_values().plot.barh(ax=ax)
    ax.set(title='Random Forest: top 15 encoded feature importances',
           xlabel='Impurity-based importance (not causal)')
    fig.tight_layout()
    fig.savefig(out / 'feature_importance.png', dpi=150)
    plt.close(fig)

    if tune:
        print('Tuning Random Forest via 3-fold ROC-AUC grid search...')
        grid = GridSearchCV(
            make_pipeline(X_train, RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1)),
            param_grid={
                'model__n_estimators': [75, 150],
                'model__max_depth': [10, None],
                'model__min_samples_leaf': [1, 3],
            }, cv=cv, scoring='roc_auc', n_jobs=1)
        grid.fit(X_train, y_train)
        print('Tuned parameters:', grid.best_params_)
        print('Tuned test ROC-AUC:', round(roc_auc_score(
            y_test, _scores(grid.best_estimator_, X_test)), 4))

    print(f'Model selected by {selection_metric}: {best_name}')
    print('Saved tables and plots to', out.resolve())
    return comparison.reset_index(drop=True), {
        'best_name': best_name, 'trained': fitted,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', help='Path to an existing bank-full.csv')
    parser.add_argument('--max-rows', type=int, default=10000,
                        help='Stratified sample size; 0 uses all rows (default: 10000)')
    parser.add_argument('--skip-cv', action='store_true', help='Skip 3-fold cross-validation')
    parser.add_argument('--tune', action='store_true', help='Tune Random Forest after comparison')
    parser.add_argument('--output-dir', default='reports', help='Directory for plots and metrics')
    args = parser.parse_args()
    df = load_dataset(args.data)
    results, _ = evaluate_models(df, max_rows=args.max_rows, do_cv=not args.skip_cv,
                                 tune=args.tune, output_dir=args.output_dir)
    print(results.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
