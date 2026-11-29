"""Unit tests for src/finder.py (EF5, RG5, RG9, ENF5)."""
import pytest

from src.finder import Asset, get_assets
from src.validator import ASSET_CRYPTO, ASSET_STOCKS


def test_get_assets_returns_10_stocks():
    stocks = get_assets(ASSET_STOCKS)
    assert len(stocks) == 10
    assert all(isinstance(a, Asset) for a in stocks)
    assert all(a.asset_type == ASSET_STOCKS for a in stocks)


def test_get_assets_returns_10_cryptos():
    cryptos = get_assets(ASSET_CRYPTO)
    assert len(cryptos) == 10
    assert all(isinstance(a, Asset) for a in cryptos)
    assert all(a.asset_type == ASSET_CRYPTO for a in cryptos)


def test_unique_symbols_within_types():
    stocks = get_assets(ASSET_STOCKS)
    stock_symbols = [a.symbol for a in stocks]
    assert len(stock_symbols) == len(set(stock_symbols))

    cryptos = get_assets(ASSET_CRYPTO)
    crypto_symbols = [a.symbol for a in cryptos]
    assert len(crypto_symbols) == len(set(crypto_symbols))


def test_unique_symbols_across_types():
    stocks = get_assets(ASSET_STOCKS)
    cryptos = get_assets(ASSET_CRYPTO)
    all_symbols = [a.symbol for a in stocks] + [a.symbol for a in cryptos]
    assert len(all_symbols) == 20
    assert len(set(all_symbols)) == 20


def test_crypto_fractional_stocks_not():
    stocks = get_assets(ASSET_STOCKS)
    assert all(a.fractional is False for a in stocks)

    cryptos = get_assets(ASSET_CRYPTO)
    assert all(a.fractional is True for a in cryptos)


@pytest.mark.parametrize("invalid_type", ["bonds", "forex", "", "Stocks", "CRYPTO", "real_estate"])
def test_unknown_asset_type_raises_value_error(invalid_type):
    with pytest.raises(ValueError, match="Unknown asset type"):
        get_assets(invalid_type)


def test_get_assets_returns_a_new_list_copy():
    stocks_1 = get_assets(ASSET_STOCKS)
    stocks_2 = get_assets(ASSET_STOCKS)
    assert stocks_1 is not stocks_2
    stocks_1.pop()
    assert len(stocks_1) == 9
    assert len(get_assets(ASSET_STOCKS)) == 10


def test_assets_have_valid_names_and_symbols():
    for asset_type in (ASSET_STOCKS, ASSET_CRYPTO):
        assets = get_assets(asset_type)
        for a in assets:
            assert isinstance(a.symbol, str) and len(a.symbol) > 0
            assert isinstance(a.name, str) and len(a.name) > 0
