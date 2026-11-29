"""Unit tests for src/pipeline.py building blocks (EF6, EF7, EF8, RG6, RG7, ENF4).

All tests run completely OFFLINE without any network calls.
"""
from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src import pipeline
from src.pipeline import (
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    RANDOM_STATE,
    SMA_LONG,
    TRAIN_FRACTION,
    DataUnavailableError,
    build_features,
    fetch_history,
    predict,
    train,
)


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """Generate 600 business days of synthetic random-walk price history (offline, deterministic)."""
    n_rows = 600
    rng = np.random.default_rng(RANDOM_STATE)
    dates = pd.date_range(end="2026-11-28", periods=n_rows, freq="B")

    daily_returns = rng.normal(loc=0.0005, scale=0.02, size=n_rows)
    close = 100.0 * np.exp(np.cumsum(daily_returns))
    high = close * (1.0 + rng.uniform(0.001, 0.015, size=n_rows))
    low = close * (1.0 - rng.uniform(0.001, 0.015, size=n_rows))
    open_p = low + rng.uniform(0.0, 1.0, size=n_rows) * (high - low)
    volume = rng.integers(100_000, 10_000_000, size=n_rows)

    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


# --- build_features checks --------------------------------------------------

def test_feature_columns_and_order_with_target(synthetic_prices):
    """Features with target must contain exactly FEATURE_COLUMNS + ['target'] in order."""
    feat_df = build_features(synthetic_prices, with_target=True)
    assert list(feat_df.columns) == FEATURE_COLUMNS + ["target"]


def test_feature_columns_and_order_without_target(synthetic_prices):
    """Features for prediction must contain exactly FEATURE_COLUMNS in the same order."""
    feat_df = build_features(synthetic_prices, with_target=False)
    assert list(feat_df.columns) == FEATURE_COLUMNS


def test_no_nan_in_training_features(synthetic_prices):
    """Training feature matrix must contain zero NaN values."""
    feat_df = build_features(synthetic_prices, with_target=True)
    assert not feat_df.empty
    assert not feat_df.isna().any().any()


def test_target_has_no_leakage_last_5_rows_dropped(synthetic_prices):
    """The last 5 rows have no future target, so they must be dropped (RG6)."""
    feat_df = build_features(synthetic_prices, with_target=True)

    # Last 5 timestamps in raw prices must not exist in feat_df
    last_5_dates = synthetic_prices.index[-HORIZON_DAYS:]
    for date in last_5_dates:
        assert date not in feat_df.index

    # The most recent row in feat_df is exactly the (len - 5 - 1)th raw row
    assert feat_df.index[-1] == synthetic_prices.index[-HORIZON_DAYS - 1]

    # Target definition check: target == 1 iff close in 5 days > close today
    for i in range(len(feat_df)):
        dt = feat_df.index[i]
        current_close = synthetic_prices.loc[dt, "Close"]
        # Find index in synthetic prices
        loc_in_prices = synthetic_prices.index.get_loc(dt)
        future_close = synthetic_prices.iloc[loc_in_prices + HORIZON_DAYS]["Close"]
        expected_target = 1 if future_close > current_close else 0
        assert feat_df.iloc[i]["target"] == expected_target


def test_build_features_without_target_keeps_last_row(synthetic_prices):
    """When with_target=False, the very last row must be preserved for prediction."""
    feat_df = build_features(synthetic_prices, with_target=False)
    assert feat_df.index[-1] == synthetic_prices.index[-1]
    assert not feat_df.iloc[-1].isna().any()


# --- train checks -----------------------------------------------------------

def test_split_is_chronological(synthetic_prices, monkeypatch):
    """RG7: 80% oldest for train, 20% most recent for test, no shuffling."""
    feat_df = build_features(synthetic_prices, with_target=True)
    expected_split = int(len(feat_df) * TRAIN_FRACTION)

    captured_splits: dict[str, Any] = {}

    original_fit = RandomForestClassifier.fit

    def spy_fit(self, X, y, *args, **kwargs):
        captured_splits["train_index"] = X.index
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(RandomForestClassifier, "fit", spy_fit)

    model, metrics = train(feat_df)

    # Check train portion matches the oldest 80% chronologically
    train_idx = captured_splits["train_index"]
    assert len(train_idx) == expected_split
    assert (train_idx == feat_df.index[:expected_split]).all()

    # Verify order is monotonic increasing (chronological)
    assert train_idx.is_monotonic_increasing


def test_train_returns_accuracy_and_baseline_in_range(synthetic_prices):
    """train returns a RandomForest and accuracy + baseline in [0, 1] (EF8, EF11)."""
    feat_df = build_features(synthetic_prices, with_target=True)
    model, metrics = train(feat_df)

    assert isinstance(model, RandomForestClassifier)
    assert "accuracy" in metrics
    assert "baseline" in metrics

    acc = metrics["accuracy"]
    base = metrics["baseline"]

    assert isinstance(acc, float) and 0.0 <= acc <= 1.0
    assert isinstance(base, float) and 0.0 <= base <= 1.0

    # Baseline is exactly the fraction of UP (1) in the test set
    split_idx = int(len(feat_df) * TRAIN_FRACTION)
    test_y = feat_df["target"].iloc[split_idx:]
    expected_baseline = float((test_y == 1).mean())
    assert base == pytest.approx(expected_baseline)


def test_train_raises_data_unavailable_on_too_few_rows():
    """train must raise DataUnavailableError if insufficient samples (EF12)."""
    small_df = pd.DataFrame(
        {
            "Close": [10.0] * 10,
            "target": [1] * 10,
            "sma_short": [0.0] * 10,
            "sma_long": [0.0] * 10,
            "rsi": [50.0] * 10,
            "volatility": [0.01] * 10,
            "ret_1": [0.0] * 10,
            "ret_5": [0.0] * 10,
        }
    )
    with pytest.raises(DataUnavailableError):
        train(small_df)


# --- predict checks ---------------------------------------------------------

def test_predict_returns_valid_direction_and_probability(synthetic_prices):
    """predict must return (direction, prob_up, last_price) with valid types and ranges (EF8, RG12)."""
    feat_df = build_features(synthetic_prices, with_target=True)
    model, _ = train(feat_df)

    direction, prob_up, last_price = predict(model, synthetic_prices)

    assert direction in ("UP", "DOWN")
    assert isinstance(prob_up, float)
    assert 0.0 <= prob_up <= 1.0
    assert last_price == pytest.approx(float(synthetic_prices["Close"].iloc[-1]))

    # Direction must be UP if prob_up >= 0.5 (or according to model prediction)
    if prob_up > 0.5:
        assert direction == "UP"
    elif prob_up < 0.5:
        assert direction == "DOWN"


def test_predict_raises_on_empty_data(synthetic_prices):
    """predict must raise DataUnavailableError on empty recent data."""
    feat_df = build_features(synthetic_prices, with_target=True)
    model, _ = train(feat_df)

    with pytest.raises(DataUnavailableError):
        predict(model, pd.DataFrame())


# --- fetch_history checks (OFFLINE via monkeypatch) -------------------------

def test_fetch_history_offline_success(monkeypatch, synthetic_prices):
    """fetch_history returns a clean DataFrame with standard columns and DatetimeIndex."""
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = synthetic_prices

    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: mock_ticker)

    # Use clear() on cached function to ensure fresh invocation
    fetch_history.clear()
    res = fetch_history("MOCK_SYM", "2y")

    assert isinstance(res.index, pd.DatetimeIndex)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        assert col in res.columns
    assert len(res) == len(synthetic_prices)


def test_fetch_history_flattens_multiindex(monkeypatch, synthetic_prices):
    """fetch_history flattens MultiIndex columns from yfinance."""
    mi_cols = pd.MultiIndex.from_tuples(
        [("Close", "AAPL"), ("Open", "AAPL"), ("High", "AAPL"), ("Low", "AAPL"), ("Volume", "AAPL")]
    )
    mi_df = pd.DataFrame(synthetic_prices[["Close", "Open", "High", "Low", "Volume"]].values, index=synthetic_prices.index, columns=mi_cols)

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = mi_df
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: mock_ticker)

    fetch_history.clear()
    res = fetch_history("AAPL_MULTI", "2y")
    assert not isinstance(res.columns, pd.MultiIndex)
    assert "Close" in res.columns


def test_fetch_history_raises_on_network_error(monkeypatch):
    """fetch_history raises DataUnavailableError when yfinance throws an exception (EF12)."""
    mock_ticker = MagicMock()
    mock_ticker.history.side_effect = ConnectionError("Yahoo Finance unreachable")
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: mock_ticker)

    fetch_history.clear()
    with pytest.raises(DataUnavailableError, match="Failed to fetch data"):
        fetch_history("NETWORK_FAIL", "2y")


def test_fetch_history_raises_on_empty_data(monkeypatch):
    """fetch_history raises DataUnavailableError when yfinance returns an empty frame (EF12)."""
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = pd.DataFrame()
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: mock_ticker)

    fetch_history.clear()
    with pytest.raises(DataUnavailableError, match="No history data returned"):
        fetch_history("EMPTY_SYM", "2y")


def test_fetch_history_raises_on_too_few_rows(monkeypatch, synthetic_prices):
    """fetch_history raises DataUnavailableError when fewer than SMA_LONG rows are returned."""
    short_df = synthetic_prices.iloc[:10]  # only 10 rows < 50
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = short_df
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: mock_ticker)

    fetch_history.clear()
    with pytest.raises(DataUnavailableError, match="Too few rows"):
        fetch_history("SHORT_SYM", "2y")
