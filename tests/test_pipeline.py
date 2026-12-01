"""Unit tests for src/pipeline.py building blocks and lifecycle (EF6-EF8, EF12, EF15-EF17; RG4-RG8, RG10-RG12, RG15, ENF4).

All tests run completely OFFLINE without any network calls.
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src import pipeline
from src.finder import Asset
from src.model_store import ModelMeta
from src.pipeline import (
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    MODEL_MAX_AGE_DAYS,
    RANDOM_STATE,
    SMA_LONG,
    TRAIN_FRACTION,
    AssetPrediction,
    DataUnavailableError,
    PipelineReport,
    Recommendation,
    build_features,
    build_recommendation,
    fetch_history,
    get_or_train,
    predict,
    run,
    train,
)
from src.validator import ValidationResult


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
        """Spy on RandomForestClassifier.fit to capture the train index split."""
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


# --- Phase 5: Lifecycle & Recommendation tests (OFFLINE) --------------------

def test_lifecycle_first_run_trains_second_run_reuses(monkeypatch, tmp_path, synthetic_prices):
    """(1) First run trains & saves, second run reuses (from_cache=True, no training call)."""
    asset = Asset(symbol="AAPL", name="Apple Inc.", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    train_calls = 0
    orig_train = pipeline.train

    def spy_train(df):
        """Spy on pipeline.train to count training invocations."""
        nonlocal train_calls
        train_calls += 1
        return orig_train(df)

    monkeypatch.setattr(pipeline, "train", spy_train)

    # 1. First run: trains and saves
    pred1 = get_or_train(asset, models_dir=tmp_path)
    assert pred1.from_cache is False
    assert pred1.save_failed is False
    assert train_calls == 1
    assert (tmp_path / "AAPL.joblib").exists()
    assert (tmp_path / "AAPL.json").exists()
    assert pred1.direction in ("UP", "DOWN")
    assert pred1.last_price == pytest.approx(float(synthetic_prices["Close"].iloc[-1]))

    # 2. Second run: reuses existing model from disk without calling train()
    pred2 = get_or_train(asset, models_dir=tmp_path)
    assert pred2.from_cache is True
    assert pred2.save_failed is False
    assert train_calls == 1  # No additional train call!
    assert pred2.model_accuracy == pred1.model_accuracy
    assert pred2.baseline_accuracy == pred1.baseline_accuracy
    assert pred2.direction == pred1.direction
    assert pred2.prob_up == pred1.prob_up

    # 3. Test through run() as well: report counts reused vs trained
    report = run([asset], models_dir=tmp_path)
    assert report.n_reused == 1
    assert report.n_trained == 0
    assert len(report.predictions) == 1
    assert report.predictions[0].from_cache is True


def test_lifecycle_expired_model_is_retrained(monkeypatch, tmp_path, synthetic_prices):
    """(2) Expired model (> MODEL_MAX_AGE_DAYS) is retrained automatically (RG10)."""
    asset = Asset(symbol="MSFT", name="Microsoft", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    # Train and save a model with an old timestamp (10 days ago)
    old_date = datetime.now(timezone.utc) - timedelta(days=MODEL_MAX_AGE_DAYS + 3)
    feat_df = build_features(synthetic_prices, with_target=True)
    trained_model, metrics = train(feat_df)
    old_meta = ModelMeta(
        symbol=asset.symbol,
        trained_at=old_date.isoformat(),
        data_end_date="2026-11-15",
        sklearn_version=pipeline.model_store.current_sklearn_version(),
        features=list(FEATURE_COLUMNS),
        accuracy=metrics["accuracy"],
        baseline=metrics["baseline"],
    )
    pipeline.model_store.save(asset.symbol, trained_model, old_meta, models_dir=tmp_path)

    # get_or_train must detect expiry and retrain
    pred = get_or_train(asset, models_dir=tmp_path)
    assert pred.from_cache is False

    # Check updated metadata on disk
    loaded = pipeline.model_store.load(asset.symbol, models_dir=tmp_path)
    assert loaded is not None
    _, fresh_meta = loaded
    fresh_dt = datetime.fromisoformat(fresh_meta.trained_at)
    if fresh_dt.tzinfo is None:
        fresh_dt = fresh_dt.replace(tzinfo=timezone.utc)
    assert (datetime.now(timezone.utc) - fresh_dt).total_seconds() < 60


def test_lifecycle_corrupt_file_is_retrained_silently(monkeypatch, tmp_path, synthetic_prices):
    """(3) Corrupt model or metadata file is retrained silently without raising (EF17)."""
    asset = Asset(symbol="GOOGL", name="Alphabet", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    # Write corrupted files on disk
    (tmp_path / "GOOGL.joblib").write_bytes(b"corrupt joblib content")
    (tmp_path / "GOOGL.json").write_text("{invalid json", encoding="utf-8")

    # get_or_train must succeed by retraining
    pred = get_or_train(asset, models_dir=tmp_path)
    assert pred.from_cache is False
    assert pred.save_failed is False
    assert pred.direction in ("UP", "DOWN")

    # Files on disk must now be valid
    loaded = pipeline.model_store.load(asset.symbol, models_dir=tmp_path)
    assert loaded is not None


def test_lifecycle_unwritable_models_dir_sets_save_failed(monkeypatch, tmp_path, synthetic_prices):
    """(4) Unwritable models dir sets save_failed=True but returns prediction (RG15)."""
    asset = Asset(symbol="AMZN", name="Amazon", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    # Simulate save failure (e.g. read-only filesystem or OS permission error)
    monkeypatch.setattr(pipeline.model_store, "save", lambda *args, **kwargs: False)

    pred = get_or_train(asset, models_dir=tmp_path)
    assert pred.save_failed is True
    assert pred.from_cache is False
    assert pred.direction in ("UP", "DOWN")
    assert 0.0 <= pred.prob_up <= 1.0
    assert pred.last_price > 0.0


def test_run_asset_with_no_data_is_skipped_and_reported(monkeypatch, tmp_path, synthetic_prices):
    """(5) An asset with no data is skipped and reported in report.skipped (EF12)."""
    good_asset = Asset(symbol="GOOD", name="Good Asset", asset_type="stocks", fractional=False)
    bad_asset = Asset(symbol="BAD", name="Bad Asset", asset_type="stocks", fractional=False)

    def mock_fetch(symbol: str, period: str) -> pd.DataFrame:
        """Mock history fetch that simulates failure for symbol BAD."""
        if symbol == "BAD":
            raise DataUnavailableError("Yahoo Finance unreachable or empty")
        return synthetic_prices

    monkeypatch.setattr(pipeline, "fetch_history", mock_fetch)

    report = run([good_asset, bad_asset], models_dir=tmp_path)
    assert len(report.predictions) == 1
    assert report.predictions[0].asset == good_asset
    assert report.n_trained == 1
    assert len(report.skipped) == 1
    assert report.skipped[0][0] == bad_asset
    assert "Données indisponibles" in report.skipped[0][1]


def test_build_recommendation_no_up_prediction(monkeypatch, tmp_path, synthetic_prices):
    """(6) When no asset is predicted UP, recommendation best=None and quantities are 0 (RG8)."""
    asset1 = Asset(symbol="SYM1", name="Symbol 1", asset_type="stocks", fractional=False)
    asset2 = Asset(symbol="SYM2", name="Symbol 2", asset_type="stocks", fractional=False)

    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)
    # Predict DOWN for all assets
    monkeypatch.setattr(pipeline, "predict", lambda model, df: ("DOWN", 0.30, 100.0))

    report = run([asset1, asset2], models_dir=tmp_path)
    val = ValidationResult(
        is_valid=True,
        fees_usd=1.10,
        fees_pct=1.1,
        net_budget=98.90,
        risk_level="FAIBLE",
        message="Budget valide.",
    )

    rec = build_recommendation(report, val)
    assert rec.best is None
    assert rec.quantity == 0.0
    assert rec.amount_invested == 0.0
    assert len(rec.ranking) == 2


def test_force_retrain_keeps_old_model_when_network_fails(monkeypatch, tmp_path, synthetic_prices):
    """RG12/EF19: force=True with network failure keeps old model files untouched."""
    asset = Asset(symbol="KEEP", name="Keep Asset", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    # Initial training succeeds
    pred1 = get_or_train(asset, models_dir=tmp_path)
    assert pred1.from_cache is False
    joblib_bytes = (tmp_path / f"{asset.symbol}.joblib").read_bytes()
    json_text = (tmp_path / f"{asset.symbol}.json").read_text(encoding="utf-8")

    # Network fails during forced retrain
    def failing_fetch(symbol: str, period: str) -> pd.DataFrame:
        """Mock history fetch simulating network failure."""
        raise DataUnavailableError("Network timeout during force retrain")

    monkeypatch.setattr(pipeline, "fetch_history", failing_fetch)

    with pytest.raises(DataUnavailableError):
        get_or_train(asset, force=True, models_dir=tmp_path)

    # Check files remain on disk intact
    assert (tmp_path / f"{asset.symbol}.joblib").read_bytes() == joblib_bytes
    assert (tmp_path / f"{asset.symbol}.json").read_text(encoding="utf-8") == json_text


def test_progress_callback_receives_expected_statuses(monkeypatch, tmp_path, synthetic_prices):
    """ENF2: ProgressCallback receives status transitions (training, loading, predicting, skipped)."""
    asset = Asset(symbol="PROG", name="Progress Asset", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    events: list[tuple[str, str]] = []

    def on_prog(sym: str, status: str) -> None:
        """Capture progress event transitions."""
        events.append((sym, status))

    # 1. First run: training then predicting
    run([asset], on_progress=on_prog, models_dir=tmp_path)
    assert (asset.symbol, "training") in events
    assert (asset.symbol, "predicting") in events

    # 2. Second run: loading then predicting
    events.clear()
    run([asset], on_progress=on_prog, models_dir=tmp_path)
    assert (asset.symbol, "loading") in events
    assert (asset.symbol, "predicting") in events

    # 3. Skipped asset: skipped
    events.clear()
    fail_asset = Asset(symbol="ERR", name="Error Asset", asset_type="stocks", fractional=False)

    def failing_fetch(sym: str, period: str) -> pd.DataFrame:
        """Mock history fetch simulating failure for skipped asset."""
        raise DataUnavailableError("Fetch failed")

    monkeypatch.setattr(pipeline, "fetch_history", failing_fetch)
    run([fail_asset], on_progress=on_prog, models_dir=tmp_path)
    assert (fail_asset.symbol, "skipped") in events


def test_build_recommendation_sizing_stocks_vs_crypto(monkeypatch, tmp_path, synthetic_prices):
    """RG4, RG5, EF10: stocks quantity rounded down to integer, crypto fractional."""
    stock = Asset(symbol="STK", name="Stock Asset", asset_type="stocks", fractional=False)
    crypto = Asset(symbol="BTC", name="Bitcoin", asset_type="crypto", fractional=True)

    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)
    # Mock predict: UP with price 100.0 USD
    monkeypatch.setattr(pipeline, "predict", lambda model, df: ("UP", 0.85, 100.0))

    val = ValidationResult(
        is_valid=True,
        fees_usd=1.25,
        fees_pct=0.5,
        net_budget=250.0,
        risk_level="FAIBLE",
        message="Budget valide.",
    )

    # 1. Stock: fractional=False -> floor(250 / 100) = 2.0 shares, amount = 200.0
    report_stock = run([stock], models_dir=tmp_path)
    rec_stock = build_recommendation(report_stock, val)
    assert rec_stock.best is not None
    assert rec_stock.best.asset == stock
    assert rec_stock.quantity == 2.0
    assert rec_stock.amount_invested == 200.0

    # 2. Crypto: fractional=True -> 250 / 100 = 2.5 units, amount = 250.0
    report_crypto = run([crypto], models_dir=tmp_path)
    rec_crypto = build_recommendation(report_crypto, val)
    assert rec_crypto.best is not None
    assert rec_crypto.best.asset == crypto
    assert rec_crypto.quantity == 2.5
    assert rec_crypto.amount_invested == 250.0


def test_get_chart_data(monkeypatch, synthetic_prices):
    """EF14: get_chart_data returns DataFrame with Prix, SMA 10, SMA 50 without NaNs."""
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)
    chart_df = pipeline.get_chart_data("AAPL")
    assert "Prix" in chart_df.columns
    assert f"SMA {pipeline.SMA_SHORT}" in chart_df.columns
    assert f"SMA {pipeline.SMA_LONG}" in chart_df.columns
    assert not chart_df.isna().any().any()
    assert len(chart_df) == len(synthetic_prices) - (pipeline.SMA_LONG - 1)


# --- Multi-currency FX fetching checks (OFFLINE via monkeypatch) -----------

def test_fetch_fx_rate_usd_makes_no_network_call(monkeypatch):
    """RG17: USD returns 1.0 immediately without calling yfinance."""
    def fail_ticker(sym):
        raise AssertionError(f"Unexpected yfinance call for {sym}")

    monkeypatch.setattr(pipeline.yf, "Ticker", fail_ticker)
    pipeline.fetch_fx_rate.clear()
    pipeline.fetch_fx_history.clear()

    assert pipeline.fetch_fx_rate("USD") == 1.0
    hist = pipeline.fetch_fx_history("USD", "2y")
    assert len(hist) == 1
    assert float(hist.iloc[0]) == 1.0


def test_fetch_fx_rate_and_history_success(monkeypatch):
    """fetch_fx_rate and fetch_fx_history query USD<CCY>=X and return positive rates."""
    requested_symbols: list[str] = []
    dates = pd.date_range("2026-11-24", periods=3, freq="B")
    fx_df = pd.DataFrame({"Close": [0.91, 0.92, 0.93]}, index=dates)

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = fx_df

    def spy_ticker(sym):
        requested_symbols.append(sym)
        return mock_ticker

    monkeypatch.setattr(pipeline.yf, "Ticker", spy_ticker)
    pipeline.fetch_fx_rate.clear()
    pipeline.fetch_fx_history.clear()

    rate = pipeline.fetch_fx_rate("EUR")
    assert rate == pytest.approx(0.93)
    hist = pipeline.fetch_fx_history("EUR", "2y")
    assert len(hist) == 3
    assert float(hist.iloc[0]) == pytest.approx(0.91)
    assert requested_symbols == ["USDEUR=X", "USDEUR=X"]


def test_fetch_fx_raises_data_unavailable_on_failure(monkeypatch):
    """fetch_fx_rate and fetch_fx_history raise DataUnavailableError on network or empty failure."""
    mock_ticker = MagicMock()
    mock_ticker.history.side_effect = ConnectionError("No internet")
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: mock_ticker)

    pipeline.fetch_fx_rate.clear()
    pipeline.fetch_fx_history.clear()

    with pytest.raises(DataUnavailableError):
        pipeline.fetch_fx_rate("EUR")
    with pytest.raises(DataUnavailableError):
        pipeline.fetch_fx_history("EUR", "2y")

    # Empty DataFrame also raises DataUnavailableError
    empty_ticker = MagicMock()
    empty_ticker.history.return_value = pd.DataFrame()
    monkeypatch.setattr(pipeline.yf, "Ticker", lambda sym: empty_ticker)
    pipeline.fetch_fx_rate.clear()
    pipeline.fetch_fx_history.clear()

    with pytest.raises(DataUnavailableError):
        pipeline.fetch_fx_rate("GBP")
    with pytest.raises(DataUnavailableError):
        pipeline.fetch_fx_history("GBP", "2y")


# --- Chart data, chronological split, and comparison tests (OFFLINE) --------

def test_train_test_start_date_matches_chronological_split(synthetic_prices):
    """train() returns test_start_date equal to the first row of chronological_split()."""
    feat_df = build_features(synthetic_prices, with_target=True)
    _, test_df = pipeline.chronological_split(feat_df)
    _, metrics = train(feat_df)

    expected_date = test_df.index[0].strftime("%Y-%m-%d")
    assert metrics["test_start_date"] == expected_date


def test_get_chart_data_out_of_sample_and_hit_rate(monkeypatch, tmp_path, synthetic_prices):
    """get_chart_data marks only out-of-sample rows >= test_start_date, excludes last 5 rows, and matches train accuracy."""
    asset = Asset(symbol="AAPL", name="Apple", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    pred = get_or_train(asset, models_dir=tmp_path)
    assert pred.test_start_date != ""
    assert pred.data_end_date == synthetic_prices.index[-1].strftime("%Y-%m-%d")

    chart_df = pipeline.get_chart_data(pred, models_dir=tmp_path)
    expected_cols = {
        "close", "sma_short", "sma_long", "rsi",
        "in_test", "proba_up", "predicted", "actual", "correct",
    }
    assert expected_cols.issubset(chart_df.columns)

    # No predictions/actual/correct before test_start_date
    before_test = chart_df.loc[chart_df.index < pd.Timestamp(pred.test_start_date)]
    assert not before_test["in_test"].any()
    assert before_test["proba_up"].isna().all()
    assert before_test["predicted"].isna().all()
    assert before_test["actual"].isna().all()
    assert before_test["correct"].isna().all()

    # Last 5 rows have no target (excluded from predicted/actual/correct)
    last_5 = chart_df.iloc[-pipeline.HORIZON_DAYS:]
    assert last_5["predicted"].isna().all()
    assert last_5["actual"].isna().all()
    assert last_5["correct"].isna().all()

    # Recomputed hit rate over test rows equals train() accuracy on the same data
    stats = pipeline.compute_test_stats(chart_df)
    assert stats.n_days > 0
    assert stats.hit_rate == pytest.approx(pred.model_accuracy)
    assert stats.baseline_up == pytest.approx(pred.baseline_accuracy)


def test_get_chart_data_missing_test_start_date_degrades_gracefully(monkeypatch, synthetic_prices):
    """Legacy AssetPrediction without test_start_date still returns prices/RSI without crashing."""
    asset = Asset(symbol="OLD", name="Old Model", asset_type="stocks", fractional=False)
    monkeypatch.setattr(pipeline, "fetch_history", lambda sym, per: synthetic_prices)

    legacy_pred = AssetPrediction(
        asset=asset,
        direction="UP",
        prob_up=0.60,
        last_price=100.0,
        model_accuracy=0.55,
        baseline_accuracy=0.52,
        trained_at=datetime.now(timezone.utc),
        from_cache=True,
        test_start_date="",
    )
    chart_df = pipeline.get_chart_data(legacy_pred)
    assert not chart_df.empty
    assert "rsi" in chart_df.columns
    assert not chart_df["in_test"].any()
    assert chart_df["correct"].isna().all()


def test_get_comparison_data_skips_missing_assets(monkeypatch, synthetic_prices):
    """get_comparison_data slices window closes and skips assets raising DataUnavailableError."""
    a_ok = Asset(symbol="AAPL", name="Apple", asset_type="stocks", fractional=False)
    a_bad = Asset(symbol="FAIL", name="Failing", asset_type="stocks", fractional=False)

    def mock_fetch(symbol: str, period: str) -> pd.DataFrame:
        if symbol == "FAIL":
            raise DataUnavailableError("No data")
        return synthetic_prices

    monkeypatch.setattr(pipeline, "fetch_history", mock_fetch)

    closes_1m, skipped_1m = pipeline.get_comparison_data([a_ok, a_bad], period="1 mois")
    closes_6m, skipped_6m = pipeline.get_comparison_data([a_ok, a_bad], period="6 mois")

    assert list(closes_1m.columns) == ["AAPL"]
    assert len(skipped_1m) == 1 and skipped_1m[0][0] == a_bad
    assert len(skipped_6m) == 1 and skipped_6m[0][0] == a_bad
    assert 0 < len(closes_1m) < len(closes_6m)


def test_legacy_model_json_without_test_start_date_still_loads(tmp_path):
    """Backward compatibility: old .json without test_start_date loads with default ''."""
    import json
    from sklearn.dummy import DummyClassifier
    from src import model_store

    meta_dict = {
        "symbol": "LEGACY",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_end_date": "2026-11-28",
        "sklearn_version": model_store.current_sklearn_version(),
        "features": list(FEATURE_COLUMNS),
        "accuracy": 0.54,
        "baseline": 0.52,
        "random_state": 42,
    }
    model = DummyClassifier()
    model_store.save("LEGACY", model, model_store.ModelMeta.from_dict(meta_dict), models_dir=tmp_path)
    # Overwrite JSON without test_start_date to mimic legacy disk file
    (tmp_path / "LEGACY.json").write_text(json.dumps(meta_dict), encoding="utf-8")

    loaded = model_store.load("LEGACY", models_dir=tmp_path)
    assert loaded is not None
    _, loaded_meta = loaded
    assert loaded_meta.test_start_date == ""
    assert model_store.is_valid(loaded_meta, FEATURE_COLUMNS, MODEL_MAX_AGE_DAYS) is True



