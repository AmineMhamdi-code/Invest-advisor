"""Data download, features, training, prediction, ranking (EF6-EF8, EF11, EF12, EF16; RG6-RG8, RG10-RG14).

The ONLY module that talks to yfinance and to `model_store`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import pandas as pd

from src import model_store
from src.finder import Asset
from src.validator import ValidationResult

# --- Parameters ------------------------------------------------------------
MODEL_MAX_AGE_DAYS: int = 7          # RG10
TRAIN_PERIOD: str = "2y"             # EF6: history used for training
RECENT_PERIOD: str = "6mo"           # RG12: enough rows for the 50-day SMA + RSI + volatility
HORIZON_DAYS: int = 5                # RG6: target looks 5 trading days ahead
TRAIN_FRACTION: float = 0.8          # RG7: chronological split
RANDOM_STATE: int = 42               # ENF4
SMA_SHORT: int = 10
SMA_LONG: int = 50
RSI_PERIOD: int = 14
VOL_WINDOW: int = 10
CACHE_TTL_SECONDS: int = 3600        # Streamlit cache TTL for price histories (ENF1)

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


def fetch_history(symbol: str, period: str) -> pd.DataFrame:
    """Download daily OHLCV history with yfinance (EF6, EF12).

    - Wrap with `st.cache_data(ttl=CACHE_TTL_SECONDS)` (histories live only in the Streamlit cache).
    - Return a DataFrame with a DatetimeIndex and columns Open, High, Low, Close, Volume
      (flatten yfinance's MultiIndex columns if present; drop rows with NaN Close).
    - Raise DataUnavailableError for network errors, empty data or too few rows.
    """
    raise NotImplementedError


def build_features(df: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    """Compute FEATURE_COLUMNS from a price DataFrame (EF7); same code for training and prediction.

    Defaults (docs/SPEC.md section 8): sma_short = close/SMA(SMA_SHORT) - 1,
    sma_long = close/SMA(SMA_LONG) - 1, rsi = RSI(RSI_PERIOD), volatility = rolling std of daily
    returns over VOL_WINDOW, ret_1 / ret_5 = 1-day / 5-day returns.
    If with_target: add column `target` = 1 if close.shift(-HORIZON_DAYS) > close else 0, and drop
    the last HORIZON_DAYS rows (no target, RG6). Drop rows with NaN features (except for the last
    row when with_target=False: it must be kept for prediction).
    """
    raise NotImplementedError


def train(df: pd.DataFrame) -> tuple[Any, dict[str, float]]:
    """Train a RandomForestClassifier(random_state=RANDOM_STATE) (EF8).

    Chronological 80/20 split, NO shuffling (RG7). Returns (model, {"accuracy": ..., "baseline": ...})
    where accuracy is measured on the test part and baseline = share of UP (1) in the test target.
    Raise DataUnavailableError if there are too few rows to train/test.
    """
    raise NotImplementedError


def predict(model: Any, df_recent: pd.DataFrame) -> tuple[str, float, float]:
    """Predict on the LAST feature row of recent data (RG12). Returns (direction, prob_up, last_price)."""
    raise NotImplementedError


def get_or_train(
    asset: Asset,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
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
    raise NotImplementedError


def run(
    assets: list[Asset],
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> PipelineReport:
    """Analyse all assets; one failing asset never stops the others (EF12).

    Assets raising DataUnavailableError go to `report.skipped` with a French reason.
    Predictions are sorted by prob_up descending (RG8). Count reused vs trained.
    """
    raise NotImplementedError


def build_recommendation(report: PipelineReport, validation: ValidationResult) -> Recommendation:
    """Pick the first asset predicted UP in the ranking (RG8) and size the position (RG4, RG5).

    quantity = validator.compute_quantity(validation.net_budget, best.last_price, best.asset.fractional).
    If nothing is predicted UP -> best=None, quantity=0.0, amount_invested=0.0.
    """
    raise NotImplementedError
