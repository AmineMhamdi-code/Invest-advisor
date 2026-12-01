"""Data download, features, training, prediction, ranking (EF6-EF8, EF11, EF12, EF16; RG6-RG8, RG10-RG14).

The ONLY module that talks to yfinance and to `model_store`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src import currency, model_store, validator
from src.finder import Asset
from src.validator import ValidationResult, compute_quantity

# --- Parameters ------------------------------------------------------------
MODEL_MAX_AGE_DAYS: int = 7          # RG10
TRAIN_PERIOD: str = "5y"             # EF6: history used for training
RECENT_PERIOD: str = "2y"           # RG12: enough rows for the 50-day SMA + RSI + volatility
HORIZON_DAYS: int = 5                # RG6: target looks 5 trading days ahead
TRAIN_FRACTION: float = 0.8          # RG7: chronological split
RANDOM_STATE: int = 42               # ENF4
SMA_SHORT: int = 10
SMA_LONG: int = 50
RSI_PERIOD: int = 14
VOL_WINDOW: int = 10
CACHE_TTL_SECONDS: int = 3600        # Streamlit cache TTL for price histories & FX rates (ENF1, RG17)
FX_LATEST_PERIOD: str = "5d"         # Short lookback for the latest FX close (handles weekends/holidays)
COMPARISON_PERIODS: dict[str, int] = {
    "1 mois": 1,
    "3 mois": 3,
    "6 mois": 6,
    "1mo": 1,
    "3mo": 3,
    "6mo": 6,
}

# Order matters: stored in the metadata and checked at load time (RG11).
FEATURE_COLUMNS: list[str] = ["sma_short", "sma_long", "rsi", "volatility", "ret_1", "ret_5"]

# ProgressCallback(symbol, status) where status is "loading" | "training" | "predicting" | "skipped"
ProgressCallback = Callable[[str, str], None]


class DataUnavailableError(Exception):
    """Raised when yfinance returns no usable data (network error, empty frame, too few rows)."""


@dataclass
class AssetPrediction:
    """Prediction for one asset (EF8, EF11, EF18)."""

    asset: Asset
    direction: str              # "UP" | "DOWN"
    prob_up: float              # 0..1
    last_price: float
    model_accuracy: float       # measured at training time on the test set (RG14)
    baseline_accuracy: float    # "always UP" baseline on the same test set
    trained_at: datetime
    from_cache: bool            # True = model reused from disk, False = newly trained
    save_failed: bool = False   # True if models/ was not writable (RG15)
    test_start_date: str = ""   # First YYYY-MM-DD date of the chronological test split
    data_end_date: str = ""     # Last YYYY-MM-DD date of the training history
    model: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class TestPeriodStats:
    """Out-of-sample evaluation summary computed over the test period."""

    n_days: int
    n_correct: int
    hit_rate: float
    baseline_up: float


@dataclass
class PipelineReport:
    """Result of analysing a whole asset list."""

    predictions: list[AssetPrediction] = field(default_factory=list)   # sorted by prob_up desc (RG8)
    skipped: list[tuple[Asset, str]] = field(default_factory=list)     # (asset, French reason) (EF12)
    n_reused: int = 0
    n_trained: int = 0


@dataclass
class Recommendation:
    """Best opportunity and sizing (RG8, RG4, RG5)."""

    best: AssetPrediction | None     # None when no asset is predicted UP
    quantity: float
    amount_invested: float           # quantity * best.last_price
    ranking: list[AssetPrediction]


def _download_raw_history(symbol: str, period: str) -> pd.DataFrame:
    """Download and normalize a yfinance history DataFrame with a DatetimeIndex and Close column."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)
    except Exception as exc:
        raise DataUnavailableError(f"Failed to fetch data for {symbol}: {exc}") from exc

    if df is None or df.empty:
        raise DataUnavailableError(f"No history data returned for {symbol} (period={period})")

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)
        elif "Close" in df.columns.get_level_values(1):
            df.columns = df.columns.get_level_values(1)
        else:
            df.columns = [col[0] for col in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception as exc:
            raise DataUnavailableError(f"Invalid date index for {symbol}: {exc}") from exc

    close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
    if close_col is None:
        raise DataUnavailableError(f"Missing 'Close' column for {symbol}")

    if close_col != "Close":
        df = df.rename(columns={close_col: "Close"})

    df = df.dropna(subset=["Close"])
    if df.empty:
        raise DataUnavailableError(f"No history data returned for {symbol} (period={period})")

    return df


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def fetch_history(symbol: str, period: str) -> pd.DataFrame:
    """Download daily OHLCV history with yfinance (EF6, EF12).

    - Wrap with `st.cache_data(ttl=CACHE_TTL_SECONDS)` (histories live only in the Streamlit cache).
    - Return a DataFrame with a DatetimeIndex and columns Open, High, Low, Close, Volume
      (flatten yfinance's MultiIndex columns if present; drop rows with NaN Close).
    - Raise DataUnavailableError for network errors, empty data or too few rows.
    """
    df = _download_raw_history(symbol, period)

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    available_cols = [col for col in required_cols if col in df.columns]
    df = df[available_cols]

    if len(df) < SMA_LONG:
        raise DataUnavailableError(
            f"Too few rows ({len(df)}) returned for {symbol} to compute features (minimum {SMA_LONG})"
        )

    return df


def _download_fx_series(ccy: str, period: str) -> pd.Series:
    """Download and validate a positive, finite daily FX close Series for ``USD<CCY>=X``."""
    code = ccy.strip().upper()
    if code not in currency.SUPPORTED_CURRENCIES:
        raise DataUnavailableError(f"Devise non supportée : {ccy}")

    ticker_symbol = currency.fx_ticker(code)
    df = _download_raw_history(ticker_symbol, period)
    close = pd.to_numeric(df["Close"], errors="coerce").dropna().astype(float)

    if close.empty:
        raise DataUnavailableError(f"No history data returned for {ticker_symbol} (period={period})")

    vals = close.to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals <= 0.0).any():
        raise DataUnavailableError(f"Invalid FX rate values returned for {ticker_symbol}")

    return close


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def fetch_fx_rate(ccy: str) -> float:
    """Return the latest ``USD<CCY>=X`` rate (units of CCY per 1 USD), cached with TTL (RG17).

    Returns 1.0 immediately for USD with no network call.
    Raises DataUnavailableError if the currency is unsupported or data cannot be obtained.
    """
    code = ccy.strip().upper()
    if code not in currency.SUPPORTED_CURRENCIES:
        raise DataUnavailableError(f"Devise non supportée : {ccy}")
    if code == currency.BASE_CURRENCY:
        return 1.0

    close = _download_fx_series(code, FX_LATEST_PERIOD)
    last_rate = float(close.iloc[-1])
    if not math.isfinite(last_rate) or last_rate <= 0.0:
        raise DataUnavailableError(f"Invalid latest FX rate for {code}: {last_rate}")
    return last_rate


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def fetch_fx_history(ccy: str, period: str = RECENT_PERIOD) -> pd.Series:
    """Return the daily historical ``USD<CCY>=X`` close Series, cached with TTL (EF22, RG17).

    Returns a single-point 1.0 Series for USD with no network call.
    Raises DataUnavailableError if the currency is unsupported or data cannot be obtained.
    """
    code = ccy.strip().upper()
    if code not in currency.SUPPORTED_CURRENCIES:
        raise DataUnavailableError(f"Devise non supportée : {ccy}")
    if code == currency.BASE_CURRENCY:
        today = pd.Timestamp.now("UTC").normalize().tz_localize(None)
        return pd.Series([1.0], index=pd.DatetimeIndex([today]), dtype=float, name="Close")

    return _download_fx_series(code, period)


def _format_date(dt: Any) -> str:
    """Format a timestamp/date-like value as YYYY-MM-DD."""
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d")
    return str(dt)[:10]


def _compute_sma_and_rsi(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute price-level SMA_SHORT, SMA_LONG, and Wilder RSI(RSI_PERIOD) from Close."""
    sma_short_price = close.rolling(window=SMA_SHORT).mean()
    sma_long_price = close.rolling(window=SMA_LONG).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / RSI_PERIOD, min_periods=RSI_PERIOD).mean()
    avg_loss = loss.ewm(alpha=1.0 / RSI_PERIOD, min_periods=RSI_PERIOD).mean()
    total = avg_gain + avg_loss
    rsi = pd.Series(50.0, index=close.index, dtype=float)
    mask = total > 0.0
    rsi[mask] = 100.0 * (avg_gain[mask] / total[mask])
    rsi[avg_gain.isna() | avg_loss.isna()] = float("nan")
    return sma_short_price, sma_long_price, rsi


def build_features(df: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    """Compute FEATURE_COLUMNS from a price DataFrame (EF7); same code for training and prediction.

    Defaults (docs/SPEC.md section 8): sma_short = close/SMA(SMA_SHORT) - 1,
    sma_long = close/SMA(SMA_LONG) - 1, rsi = RSI(RSI_PERIOD), volatility = rolling std of daily
    returns over VOL_WINDOW, ret_1 / ret_5 = 1-day / 5-day returns.
    If with_target: add column `target` = 1 if close.shift(-HORIZON_DAYS) > close else 0, and drop
    the last HORIZON_DAYS rows (no target, RG6). Drop rows with NaN features (except for the last
    row when with_target=False: it must be kept for prediction).
    """
    if df.empty:
        cols = FEATURE_COLUMNS + (["target"] if with_target else [])
        return pd.DataFrame(columns=cols)

    close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
    if close_col is None:
        raise DataUnavailableError("Missing Close column in price data")

    close = df[close_col].astype(float)

    # 1 & 2. Moving average ratios and Wilder RSI
    sma_short_price, sma_long_price, rsi = _compute_sma_and_rsi(close)
    sma_short = (close / sma_short_price) - 1.0
    sma_long = (close / sma_long_price) - 1.0

    # 3. Volatility: rolling std of daily returns over VOL_WINDOW
    ret_daily = close.pct_change(1)
    volatility = ret_daily.rolling(window=VOL_WINDOW).std()

    # 4. Momentum returns
    ret_1 = close.pct_change(1)
    ret_5 = close.pct_change(5)

    feats = pd.DataFrame(
        {
            "sma_short": sma_short,
            "sma_long": sma_long,
            "rsi": rsi,
            "volatility": volatility,
            "ret_1": ret_1,
            "ret_5": ret_5,
        },
        index=df.index,
    )

    if with_target:
        future_close = close.shift(-HORIZON_DAYS)
        feats["target"] = (future_close > close).astype(int)
        if len(feats) > HORIZON_DAYS:
            feats = feats.iloc[:-HORIZON_DAYS]
        else:
            feats = feats.iloc[0:0]
        feats = feats.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
        feats["target"] = feats["target"].astype(int)
        return feats[FEATURE_COLUMNS + ["target"]]
    else:
        if not feats.empty:
            valid_mask = ~feats[FEATURE_COLUMNS].isna().any(axis=1)
            valid_mask.iloc[-1] = True
            feats = feats[valid_mask].copy()
        return feats[FEATURE_COLUMNS]


def chronological_split(
    df: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into (train_df, test_df) chronologically without shuffling (RG7)."""
    split_idx = int(len(df) * train_fraction)
    return df.iloc[:split_idx], df.iloc[split_idx:]


def train(df: pd.DataFrame) -> tuple[Any, dict[str, Any]]:
    """Train a RandomForestClassifier(random_state=RANDOM_STATE) (EF8).

    Chronological 80/20 split, NO shuffling (RG7). Returns
    ``(model, {"accuracy": ..., "baseline": ..., "test_start_date": ...})``
    where accuracy is measured on the test part and baseline = share of UP (1) in the test target.
    Raise DataUnavailableError if there are too few rows to train/test.
    """
    if "target" not in df.columns or not set(FEATURE_COLUMNS).issubset(df.columns):
        df = build_features(df, with_target=True)

    if len(df) < 20:
        raise DataUnavailableError(f"Too few rows ({len(df)}) to train and evaluate model")

    train_df, test_df = chronological_split(df)

    if len(train_df) == 0 or len(test_df) == 0:
        raise DataUnavailableError("Split resulted in empty train or test set")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"].astype(int)

    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    baseline = float((y_test == 1).mean()) if len(y_test) > 0 else 0.0
    test_start_date = _format_date(test_df.index[0])

    return model, {
        "accuracy": accuracy,
        "baseline": baseline,
        "test_start_date": test_start_date,
    }


def predict(model: Any, df_recent: pd.DataFrame) -> tuple[str, float, float]:
    """Predict on the LAST feature row of recent data (RG12). Returns (direction, prob_up, last_price)."""
    if df_recent.empty:
        raise DataUnavailableError("Empty recent data provided for prediction")

    close_col = "Close" if "Close" in df_recent.columns else ("close" if "close" in df_recent.columns else None)
    if close_col is not None:
        last_price = float(df_recent[close_col].iloc[-1])
    else:
        last_price = 0.0

    if set(FEATURE_COLUMNS).issubset(df_recent.columns):
        feat_df = df_recent[FEATURE_COLUMNS]
    else:
        feat_df = build_features(df_recent, with_target=False)

    if feat_df.empty:
        raise DataUnavailableError("No feature data could be computed for prediction")

    last_row = feat_df[FEATURE_COLUMNS].iloc[[-1]]
    if last_row.isna().any().any():
        raise DataUnavailableError("Recent feature row contains NaNs; insufficient history")

    classes = list(getattr(model, "classes_", [0, 1]))
    probs = model.predict_proba(last_row)[0]
    if 1 in classes:
        prob_up = float(probs[classes.index(1)])
    else:
        prob_up = 0.0

    pred_label = model.predict(last_row)[0]
    direction = "UP" if pred_label == 1 else "DOWN"

    return direction, prob_up, last_price


def get_or_train(
    asset: Asset,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    models_dir: Path | None = None,
) -> AssetPrediction:
    """Core lifecycle for one asset (EF8, EF15, EF16, EF17; RG10-RG12, RG15).

    1. If not `force`: model_store.load(symbol); reuse if model_store.is_valid(meta, FEATURE_COLUMNS,
       MODEL_MAX_AGE_DAYS)  -> from_cache=True, status "loading".
    2. Otherwise (absent / expired / corrupt / incompatible / forced): download TRAIN_PERIOD, train,
       build ModelMeta (UTC timestamp, sklearn version, FEATURE_COLUMNS, metrics), model_store.save.
       If save returns False -> keep going with the in-memory model, save_failed=True (RG15).
       status "training", from_cache=False.
    3. ALWAYS download RECENT_PERIOD data and predict on its last row (RG12).
    4. When force=True and the network fails, keep the old model files untouched (do not delete first).
    Raise DataUnavailableError if data cannot be obtained.
    """
    model: Any = None
    accuracy: float = 0.0
    baseline: float = 0.0
    trained_at: datetime | None = None
    from_cache: bool = False
    save_failed: bool = False
    test_start_date: str = ""
    data_end_date: str = ""

    if not force:
        loaded = model_store.load(asset.symbol, models_dir=models_dir)
        if loaded is not None:
            loaded_model, meta = loaded
            if model_store.is_valid(meta, FEATURE_COLUMNS, MODEL_MAX_AGE_DAYS):
                model = loaded_model
                accuracy = meta.accuracy
                baseline = meta.baseline
                test_start_date = meta.test_start_date
                data_end_date = meta.data_end_date
                from_cache = True
                try:
                    trained_at_dt = datetime.fromisoformat(meta.trained_at)
                    if trained_at_dt.tzinfo is None:
                        trained_at_dt = trained_at_dt.replace(tzinfo=timezone.utc)
                    trained_at = trained_at_dt
                except Exception:
                    trained_at = datetime.now(timezone.utc)

                if on_progress:
                    on_progress(asset.symbol, "loading")

    if model is None:
        if on_progress:
            on_progress(asset.symbol, "training")

        df_train = fetch_history(asset.symbol, TRAIN_PERIOD)
        model, metrics = train(df_train)
        accuracy = float(metrics["accuracy"])
        baseline = float(metrics["baseline"])
        test_start_date = str(metrics.get("test_start_date", ""))
        now_utc = datetime.now(timezone.utc)
        trained_at = now_utc

        data_end_date = _format_date(df_train.index[-1])

        meta = model_store.ModelMeta(
            symbol=asset.symbol,
            trained_at=now_utc.isoformat(),
            data_end_date=data_end_date,
            sklearn_version=model_store.current_sklearn_version(),
            features=list(FEATURE_COLUMNS),
            accuracy=accuracy,
            baseline=baseline,
            random_state=RANDOM_STATE,
            test_start_date=test_start_date,
        )

        saved = model_store.save(asset.symbol, model, meta, models_dir=models_dir)
        save_failed = not saved
        from_cache = False

    if on_progress:
        on_progress(asset.symbol, "predicting")

    df_recent = fetch_history(asset.symbol, RECENT_PERIOD)
    direction, prob_up, last_price = predict(model, df_recent)

    if trained_at is None:
        trained_at = datetime.now(timezone.utc)

    return AssetPrediction(
        asset=asset,
        direction=direction,
        prob_up=prob_up,
        last_price=last_price,
        model_accuracy=accuracy,
        baseline_accuracy=baseline,
        trained_at=trained_at,
        from_cache=from_cache,
        save_failed=save_failed,
        test_start_date=test_start_date,
        data_end_date=data_end_date,
        model=model,
    )


def run(
    assets: list[Asset],
    force: bool = False,
    on_progress: ProgressCallback | None = None,
    models_dir: Path | None = None,
) -> PipelineReport:
    """Analyse all assets; one failing asset never stops the others (EF12).

    Assets raising DataUnavailableError go to `report.skipped` with a French reason.
    Predictions are sorted by prob_up descending (RG8). Count reused vs trained.
    """
    report = PipelineReport()
    for asset in assets:
        try:
            pred = get_or_train(
                asset,
                force=force,
                on_progress=on_progress,
                models_dir=models_dir,
            )
            report.predictions.append(pred)
            if pred.from_cache:
                report.n_reused += 1
            else:
                report.n_trained += 1
        except DataUnavailableError as exc:
            if on_progress:
                on_progress(asset.symbol, "skipped")
            report.skipped.append((asset, f"Données indisponibles : {exc}"))
        except Exception as exc:
            if on_progress:
                on_progress(asset.symbol, "skipped")
            report.skipped.append((asset, f"Erreur lors du traitement : {exc}"))

    report.predictions.sort(key=lambda p: p.prob_up, reverse=True)
    return report


def build_recommendation(report: PipelineReport, validation: ValidationResult) -> Recommendation:
    """Pick the first asset predicted UP in the ranking (RG8) and size the position (RG4, RG5).

    quantity = validator.compute_quantity(validation.net_budget, best.last_price, best.asset.fractional).
    If nothing is predicted UP -> best=None, quantity=0.0, amount_invested=0.0.
    """
    best: AssetPrediction | None = next(
        (p for p in report.predictions if p.direction == "UP"),
        None,
    )

    if best is None:
        return Recommendation(
            best=None,
            quantity=0.0,
            amount_invested=0.0,
            ranking=list(report.predictions),
        )

    if best.last_price > 0.0 and validation.net_budget > 0.0:
        quantity = compute_quantity(
            validation.net_budget,
            best.last_price,
            best.asset.fractional,
        )
    else:
        quantity = 0.0

    amount_invested = quantity * best.last_price

    return Recommendation(
        best=best,
        quantity=quantity,
        amount_invested=amount_invested,
        ranking=list(report.predictions),
    )


def get_chart_data(
    target: AssetPrediction | str,
    period: str = RECENT_PERIOD,
    models_dir: Path | None = None,
) -> pd.DataFrame:
    """Return historical indicators and out-of-sample test predictions for plotting.

    When *target* is an ``AssetPrediction``: downloads ``TRAIN_PERIOD`` via the cached
    ``fetch_history`` and returns columns ``close``, ``sma_short``, ``sma_long``, ``rsi``,
    ``in_test``, ``proba_up``, ``predicted``, ``actual``, ``correct``. Only rows with
    ``date >= test_start_date`` and a known target (last ``HORIZON_DAYS`` excluded) receive
    out-of-sample predictions/evaluations using the saved model (never rows trained on).

    When *target* is a ``str`` symbol (legacy call): returns ``Prix``, ``SMA 10``, ``SMA 50``
    over *period*.
    """
    if isinstance(target, str):
        df = fetch_history(target, period)
        close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
        if close_col is None:
            raise DataUnavailableError(f"Missing Close column for {target}")
        close = df[close_col].astype(float)
        sma_s, sma_l, _ = _compute_sma_and_rsi(close)
        legacy_df = pd.DataFrame(
            {
                "Prix": close,
                f"SMA {SMA_SHORT}": sma_s,
                f"SMA {SMA_LONG}": sma_l,
            },
            index=df.index,
        )
        return legacy_df.dropna()

    prediction = target
    df = fetch_history(prediction.asset.symbol, TRAIN_PERIOD)
    close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
    if close_col is None:
        raise DataUnavailableError(f"Missing Close column for {prediction.asset.symbol}")

    close = df[close_col].astype(float)
    sma_s, sma_l, rsi = _compute_sma_and_rsi(close)

    chart_df = pd.DataFrame(
        {
            "close": close,
            "sma_short": sma_s,
            "sma_long": sma_l,
            "rsi": rsi,
        },
        index=df.index,
    )
    chart_df = chart_df.loc[chart_df["sma_long"].notna()].copy()
    chart_df["in_test"] = False
    chart_df["proba_up"] = np.nan
    chart_df["predicted"] = pd.Series(pd.NA, index=chart_df.index, dtype="object")
    chart_df["actual"] = pd.Series(pd.NA, index=chart_df.index, dtype="object")
    chart_df["correct"] = pd.Series(pd.NA, index=chart_df.index, dtype="object")

    if not prediction.test_start_date or chart_df.empty:
        return chart_df

    dates_str = pd.Series([_format_date(dt) for dt in chart_df.index], index=chart_df.index)
    in_test_mask = dates_str >= prediction.test_start_date
    if prediction.data_end_date:
        in_test_mask = in_test_mask & (dates_str <= prediction.data_end_date)
    chart_df["in_test"] = in_test_mask.astype(bool)

    model = prediction.model
    if model is None:
        loaded = model_store.load(prediction.asset.symbol, models_dir=models_dir)
        if loaded is not None:
            model = loaded[0]

    if model is None:
        return chart_df

    feats_with_target = build_features(df, with_target=True)
    if feats_with_target.empty:
        return chart_df

    feat_dates = pd.Series(
        [_format_date(dt) for dt in feats_with_target.index],
        index=feats_with_target.index,
    )
    oos_mask = feat_dates >= prediction.test_start_date
    oos_feats = feats_with_target.loc[oos_mask]
    oos_feats = oos_feats.loc[oos_feats.index.isin(chart_df.index)]

    if oos_feats.empty:
        return chart_df

    X_oos = oos_feats[FEATURE_COLUMNS]
    classes = list(getattr(model, "classes_", [0, 1]))
    probs = model.predict_proba(X_oos)
    if 1 in classes:
        prob_up_arr = probs[:, classes.index(1)].astype(float)
    else:
        prob_up_arr = np.zeros(len(X_oos), dtype=float)

    pred_labels = model.predict(X_oos)
    actual_labels = oos_feats["target"].astype(int).to_numpy()

    pred_str = ["UP" if lbl == 1 else "DOWN" for lbl in pred_labels]
    actual_str = ["UP" if lbl == 1 else "DOWN" for lbl in actual_labels]
    correct_arr = [bool(p == a) for p, a in zip(pred_str, actual_str)]

    chart_df.loc[oos_feats.index, "proba_up"] = prob_up_arr
    chart_df.loc[oos_feats.index, "predicted"] = pred_str
    chart_df.loc[oos_feats.index, "actual"] = actual_str
    chart_df.loc[oos_feats.index, "correct"] = correct_arr
    return chart_df


def compute_test_stats(chart_df: pd.DataFrame) -> TestPeriodStats:
    """Compute hit rate and UP baseline over evaluated out-of-sample rows in *chart_df*."""
    if chart_df.empty or "correct" not in chart_df.columns or "actual" not in chart_df.columns:
        return TestPeriodStats(n_days=0, n_correct=0, hit_rate=0.0, baseline_up=0.0)

    eval_df = chart_df.loc[chart_df["correct"].notna() & chart_df["actual"].notna()]
    if eval_df.empty:
        return TestPeriodStats(n_days=0, n_correct=0, hit_rate=0.0, baseline_up=0.0)

    n_days = len(eval_df)
    n_correct = int(eval_df["correct"].astype(bool).sum())
    n_up = int((eval_df["actual"] == "UP").sum())
    return TestPeriodStats(
        n_days=n_days,
        n_correct=n_correct,
        hit_rate=n_correct / n_days,
        baseline_up=n_up / n_days,
    )


def get_comparison_data(
    assets: list[Asset],
    period: str = "3 mois",
) -> tuple[pd.DataFrame, list[tuple[Asset, str]]]:
    """Return closing prices for *assets* over *period* reusing cached histories.

    Assets whose data cannot be obtained are skipped and returned in ``skipped`` without crashing.
    """
    months = COMPARISON_PERIODS.get(period, 3)
    series_by_symbol: dict[str, pd.Series] = {}
    skipped: list[tuple[Asset, str]] = []

    for asset in assets:
        try:
            df = fetch_history(asset.symbol, RECENT_PERIOD)
            close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
            if close_col is None:
                raise DataUnavailableError(f"Missing Close column for {asset.symbol}")

            close = df[close_col].astype(float).dropna()
            if close.empty:
                raise DataUnavailableError(f"No close prices for {asset.symbol}")

            norm_idx = pd.DatetimeIndex(pd.to_datetime(close.index)).tz_localize(None).normalize()
            close_norm = pd.Series(close.to_numpy(dtype=float), index=norm_idx).groupby(level=0).last().sort_index()
            cutoff = close_norm.index[-1] - pd.DateOffset(months=months)
            sliced = close_norm.loc[close_norm.index >= cutoff]
            if sliced.empty:
                raise DataUnavailableError(f"Empty window for {asset.symbol} ({period})")

            series_by_symbol[asset.symbol] = sliced
        except DataUnavailableError as exc:
            skipped.append((asset, f"Données indisponibles : {exc}"))
        except Exception as exc:
            skipped.append((asset, f"Erreur lors du traitement : {exc}"))

    if not series_by_symbol:
        return pd.DataFrame(), skipped

    closes_df = pd.DataFrame(series_by_symbol).sort_index().ffill().dropna(how="all")
    return closes_df, skipped

