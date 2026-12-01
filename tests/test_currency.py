"""Unit tests for src/currency.py (EF20-EF22, RG16-RG18).

All tests run completely offline without Streamlit or network calls.
"""
import pandas as pd
import pytest

from src import currency


def test_supported_currencies_contains_verified_set():
    """SUPPORTED_CURRENCIES starts with USD and includes verified FX currencies."""
    assert currency.SUPPORTED_CURRENCIES[0] == "USD"
    for code in ("USD", "EUR", "GBP", "CHF", "CAD", "JPY"):
        assert code in currency.SUPPORTED_CURRENCIES


def test_fx_ticker_convention():
    """fx_ticker uses USD<CCY>=X convention and rejects USD or unsupported codes."""
    assert currency.fx_ticker("EUR") == "USDEUR=X"
    assert currency.fx_ticker("jpy") == "USDJPY=X"
    with pytest.raises(ValueError):
        currency.fx_ticker("USD")
    with pytest.raises(ValueError):
        currency.fx_ticker("XXX")


def test_to_usd_and_from_usd_round_trip():
    """to_usd and from_usd are exact inverses for positive finite rates."""
    rate = 0.92  # 1 USD = 0.92 EUR
    assert currency.to_usd(92.0, rate) == pytest.approx(100.0)
    assert currency.from_usd(100.0, rate) == pytest.approx(92.0)

    for amount in (10.0, 123.45, 9999.99):
        usd = currency.to_usd(amount, rate)
        assert currency.from_usd(usd, rate) == pytest.approx(amount)


def test_usd_rate_one_is_identity():
    """With USD rate 1.0, to_usd and from_usd preserve the amount."""
    assert currency.to_usd(100.0, 1.0) == pytest.approx(100.0)
    assert currency.from_usd(100.0, 1.0) == pytest.approx(100.0)


@pytest.mark.parametrize("bad_rate", [0.0, -0.92, float("nan"), float("inf"), float("-inf"), True])
def test_invalid_rates_raise_value_error(bad_rate):
    """Non-positive, non-finite, or boolean rates raise ValueError."""
    with pytest.raises(ValueError):
        currency.to_usd(100.0, bad_rate)
    with pytest.raises(ValueError):
        currency.from_usd(100.0, bad_rate)
    with pytest.raises(ValueError):
        currency.convert_series_constant(pd.Series([10.0, 20.0]), bad_rate)


def test_format_amount_french_and_jpy_zero_decimals():
    """JPY uses 0 decimals; other currencies use 2 decimals in French format."""
    assert currency.format_amount(15988.4, "JPY") == "15 988 JPY"
    assert currency.format_amount(92.0, "EUR") == "92,00 EUR"
    assert currency.format_amount(1234.56, "USD") == "1 234,56 USD"
    assert currency.format_amount(-0.001, "EUR") == "0,00 EUR"


def test_convert_series_forward_fills_weekend_gaps():
    """Daily FX rates align on calendar date (ignoring tz) and forward-fill weekend gaps."""
    # Price index includes Friday, Saturday, Sunday, Monday (UTC, like crypto)
    price_idx = pd.to_datetime(
        ["2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30"],
        utc=True,
    )
    prices = pd.Series([100.0, 110.0, 120.0, 100.0], index=price_idx, name="Prix")

    # FX series has only Friday and Monday in Europe/London tz (no weekend quotes)
    rate_idx = pd.DatetimeIndex(
        ["2026-11-27", "2026-11-30"],
        tz="Europe/London",
    )
    rates = pd.Series([0.90, 0.95], index=rate_idx)

    converted = currency.convert_series(prices, rates)

    assert list(converted.index) == list(prices.index)
    assert converted.iloc[0] == pytest.approx(100.0 * 0.90)
    assert converted.iloc[1] == pytest.approx(110.0 * 0.90)  # Saturday forward-filled from Friday
    assert converted.iloc[2] == pytest.approx(120.0 * 0.90)  # Sunday forward-filled from Friday
    assert converted.iloc[3] == pytest.approx(100.0 * 0.95)  # Monday uses Monday rate


def test_convert_series_invalid_rates_raise_value_error():
    """convert_series raises ValueError for empty or invalid rate series."""
    prices = pd.Series([100.0], index=pd.date_range("2026-11-27", periods=1))
    with pytest.raises(ValueError):
        currency.convert_series(prices, pd.Series(dtype=float))
    with pytest.raises(ValueError):
        currency.convert_series(prices, pd.Series([0.0], index=prices.index))
    with pytest.raises(ValueError):
        currency.convert_series(prices, pd.Series([float("nan")], index=prices.index))
