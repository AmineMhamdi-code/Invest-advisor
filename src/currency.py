"""Pure currency conversion and display formatting helpers (EF20-EF22, RG16-RG18).

No network access, no disk I/O, no Streamlit dependency.

Yahoo Finance FX ticker convention:
    ``USD<CCY>=X`` gives units of ``CCY`` per 1 USD (e.g. ``USDEUR=X`` ≈ 0.92 means
    1 USD = 0.92 EUR). All internal valuation, validation, fees, and ML models stay
    in ``BASE_CURRENCY`` ("USD"); this module is purely for input/display conversion.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

BASE_CURRENCY: str = "USD"
FX_TICKER_TEMPLATE: str = "USD{ccy}=X"

# Fixed, documented list of supported display currencies.
# Each non-USD code has been verified against Yahoo Finance ticker ``USD<CCY>=X``.
# To add another currency, verify ``USD<CODE>=X`` returns data in yfinance and append it here.
SUPPORTED_CURRENCIES: tuple[str, ...] = (
    "USD",  # US Dollar (base currency, rate = 1.0)
    "EUR",  # Euro (USDEUR=X)
    "GBP",  # British Pound (USDGBP=X)
    "CHF",  # Swiss Franc (USDCHF=X)
    "CAD",  # Canadian Dollar (USDCAD=X)
    "JPY",  # Japanese Yen (USDJPY=X)
)

ZERO_DECIMAL_CURRENCIES: frozenset[str] = frozenset({"JPY"})
DEFAULT_DECIMALS: int = 2


def validate_rate(rate: float) -> float:
    """Validate that an FX rate is a strictly positive, finite number.

    Raises ValueError for bools, non-numeric values, NaN, +/-inf, 0, or negatives.
    """
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError(f"FX rate must be a number, got {type(rate).__name__}")
    rate_f = float(rate)
    if not math.isfinite(rate_f) or rate_f <= 0.0:
        raise ValueError(f"FX rate must be strictly positive and finite, got {rate}")
    return rate_f


def fx_ticker(ccy: str) -> str:
    """Return the Yahoo Finance FX ticker ``USD<CCY>=X`` for a non-USD currency."""
    code = ccy.strip().upper()
    if code == BASE_CURRENCY:
        raise ValueError("USD is the base currency and has no USD<CCY>=X conversion ticker")
    if code not in SUPPORTED_CURRENCIES:
        raise ValueError(f"Unsupported currency: {ccy!r}")
    return FX_TICKER_TEMPLATE.format(ccy=code)


def to_usd(amount: float, usd_to_ccy_rate: float) -> float:
    """Convert an amount in ``CCY`` to ``USD`` using units of CCY per 1 USD."""
    rate = validate_rate(usd_to_ccy_rate)
    return float(amount) / rate


def from_usd(amount_usd: float, usd_to_ccy_rate: float) -> float:
    """Convert an amount in ``USD`` to ``CCY`` using units of CCY per 1 USD."""
    rate = validate_rate(usd_to_ccy_rate)
    return float(amount_usd) * rate


def decimals_for(ccy: str) -> int:
    """Return display decimal precision for a currency code (0 for JPY, 2 otherwise)."""
    code = ccy.strip().upper()
    return 0 if code in ZERO_DECIMAL_CURRENCIES else DEFAULT_DECIMALS


def format_amount(amount: float, ccy: str) -> str:
    """Format an amount in French number style with the currency code (e.g. '92,00 EUR', '15 988 JPY').

    Raises ValueError if *amount* is not finite or *ccy* is empty.
    """
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError(f"Amount must be numeric, got {type(amount).__name__}")
    val = float(amount)
    if not math.isfinite(val):
        raise ValueError(f"Amount must be finite, got {amount}")

    code = ccy.strip().upper()
    if not code:
        raise ValueError("Currency code must be non-empty")

    decimals = decimals_for(code)
    rounded = round(val, decimals)
    if rounded == 0.0:
        rounded = 0.0  # avoid '-0,00'

    if decimals == 0:
        num_str = f"{int(rounded):,d}".replace(",", " ")
    else:
        num_str = f"{rounded:,.{decimals}f}".replace(",", " ").replace(".", ",")

    return f"{num_str} {code}"


def convert_series(prices: pd.Series, rates: pd.Series) -> pd.Series:
    """Convert a USD price Series to another currency using a daily FX rate Series.

    Both series are aligned on their calendar date (timezone-naive normalized dates).
    Missing FX dates (e.g. weekends for crypto, market holidays) are forward-filled
    from the most recent prior FX rate; any leading dates prior to the first rate
    are backfilled from the earliest available rate.

    Raises ValueError if *rates* is empty or contains non-positive or non-finite values.
    """
    if rates.empty:
        raise ValueError("FX rate series must not be empty")

    rate_vals = pd.to_numeric(rates, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(rate_vals).all() or (rate_vals <= 0.0).any():
        raise ValueError("FX rate series must contain only strictly positive, finite values")

    if prices.empty:
        return prices.copy()

    price_dates = pd.DatetimeIndex(pd.to_datetime(prices.index)).tz_localize(None).normalize()
    rate_dates = pd.DatetimeIndex(pd.to_datetime(rates.index)).tz_localize(None).normalize()

    clean_rates = (
        pd.Series(rate_vals, index=rate_dates)
        .groupby(level=0)
        .last()
        .sort_index()
    )
    all_dates = clean_rates.index.union(price_dates).sort_values()
    aligned_rates = (
        clean_rates.reindex(all_dates)
        .ffill()
        .bfill()
        .reindex(price_dates)
        .to_numpy(dtype=float)
    )

    converted_vals = pd.to_numeric(prices, errors="coerce").to_numpy(dtype=float) * aligned_rates
    return pd.Series(converted_vals, index=prices.index, name=prices.name)


def convert_series_constant(prices: pd.Series, usd_to_ccy_rate: float) -> pd.Series:
    """Convert a USD price Series using a single constant FX rate (fallback helper)."""
    rate = validate_rate(usd_to_ccy_rate)
    if prices.empty:
        return prices.copy()
    converted_vals = pd.to_numeric(prices, errors="coerce").to_numpy(dtype=float) * rate
    return pd.Series(converted_vals, index=prices.index, name=prices.name)
