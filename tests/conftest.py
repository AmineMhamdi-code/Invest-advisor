"""Shared pytest configuration ensuring all tests stay 100 % offline."""
import pytest

from src import pipeline


@pytest.fixture(autouse=True)
def block_unmocked_yfinance(monkeypatch):
    """Fail fast without network I/O if a test calls yfinance without monkeypatching it."""
    def _offline_ticker(symbol: str):
        raise ConnectionError(f"Offline test suite: unmocked yfinance call for {symbol}")

    monkeypatch.setattr(pipeline.yf, "Ticker", _offline_ticker)
