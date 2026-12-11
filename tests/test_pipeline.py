import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from train import _validate_data, make_pipeline, prepare_features


def synthetic_bank_data(n=100):
    """Small synthetic schema fixture: tests never download real customer data."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        'age': rng.integers(20, 70, n),
        'job': rng.choice(['student', 'management', 'unknown'], n),
        'balance': rng.integers(-100, 1200, n),
        'pdays': rng.choice([-1, 14, 35], n),
        'duration': rng.integers(10, 900, n),
        'y': np.where(np.arange(n) % 3 == 0, 'yes', 'no'),
    })


def test_target_and_post_call_duration_removed():
    X, y = prepare_features(_validate_data(synthetic_bank_data()))
    assert 'duration' not in X.columns
    assert 'y' not in X.columns
    assert y.nunique() == 2
    assert set(y.unique()) == {0, 1}
    assert X['previously_contacted'].isin([0, 1]).all()
    assert X['pdays'].isna().any()


def test_pipeline_can_fit_and_predict():
    X, y = prepare_features(synthetic_bank_data())
    model = make_pipeline(X, LogisticRegression(max_iter=1000))
    model.fit(X, y)
    pred = model.predict(X.head(8))
    assert pred.shape == (8,)
    assert set(pred).issubset({0, 1})


def test_rejects_additional_dataset_schema():
    with pytest.raises(ValueError, match='Incompatible dataset'):
        _validate_data(pd.DataFrame({'y': ['yes'], 'duration': [10]}))
