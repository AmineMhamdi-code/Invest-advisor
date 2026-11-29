"""Fixed list of the 10 assets per type (EF5, RG9).

yfinance provides no market ranking, so the lists are fixed and documented here.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.validator import ASSET_CRYPTO, ASSET_STOCKS, VALID_ASSET_TYPES


@dataclass(frozen=True)
class Asset:
    """A tradable asset from the fixed list. `symbol` is the Yahoo Finance ticker."""

    symbol: str
    name: str
    asset_type: str       # "stocks" | "crypto"
    fractional: bool      # RG5: crypto True; stocks False by default


# Documented fixed lists (RG9): large, liquid assets available on Yahoo Finance.
_STOCKS: list[Asset] = [
    Asset("AAPL", "Apple", ASSET_STOCKS, False),
    Asset("MSFT", "Microsoft", ASSET_STOCKS, False),
    Asset("NVDA", "NVIDIA", ASSET_STOCKS, False),
    Asset("GOOGL", "Alphabet (Google)", ASSET_STOCKS, False),
    Asset("AMZN", "Amazon", ASSET_STOCKS, False),
    Asset("META", "Meta Platforms", ASSET_STOCKS, False),
    Asset("TSLA", "Tesla", ASSET_STOCKS, False),
    Asset("JPM", "JPMorgan Chase", ASSET_STOCKS, False),
    Asset("V", "Visa", ASSET_STOCKS, False),
    Asset("WMT", "Walmart", ASSET_STOCKS, False),
]

_CRYPTOS: list[Asset] = [
    Asset("BTC-USD", "Bitcoin", ASSET_CRYPTO, True),
    Asset("ETH-USD", "Ethereum", ASSET_CRYPTO, True),
    Asset("BNB-USD", "BNB", ASSET_CRYPTO, True),
    Asset("SOL-USD", "Solana", ASSET_CRYPTO, True),
    Asset("XRP-USD", "XRP", ASSET_CRYPTO, True),
    Asset("ADA-USD", "Cardano", ASSET_CRYPTO, True),
    Asset("DOGE-USD", "Dogecoin", ASSET_CRYPTO, True),
    Asset("AVAX-USD", "Avalanche", ASSET_CRYPTO, True),
    Asset("DOT-USD", "Polkadot", ASSET_CRYPTO, True),
    Asset("LINK-USD", "Chainlink", ASSET_CRYPTO, True),
]


def get_assets(asset_type: str) -> list[Asset]:
    """Return a copy of the 10 assets of the given type (EF5).

    Raises ValueError for an unknown asset type.
    """
    if asset_type not in VALID_ASSET_TYPES:
        raise ValueError(f"Unknown asset type: {asset_type!r}")
    return list(_STOCKS if asset_type == ASSET_STOCKS else _CRYPTOS)
