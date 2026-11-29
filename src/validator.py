"""Budget validation, fee computation and purchasable quantity (EF3, EF4, EF10; RG1-RG5).

Pure functions only: no network, no disk, no Streamlit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# --- Tunable business parameters (RG2, RG3) -------------------------------
MIN_BUDGET_USD: float = 10.0       # RG1 / EF3
FIXED_FEE_USD: float = 1.0         # RG2 (working assumption)
PCT_FEE: float = 0.001             # RG2: 0.1 % of the budget (working assumption)
HIGH_FEE_THRESHOLD: float = 0.05   # RG3: fees > 5 % of budget -> high risk

RISK_LOW: str = "FAIBLE"
RISK_HIGH: str = "ÉLEVÉ"

ASSET_STOCKS: str = "stocks"
ASSET_CRYPTO: str = "crypto"
VALID_ASSET_TYPES: tuple[str, ...] = (ASSET_STOCKS, ASSET_CRYPTO)


@dataclass(frozen=True)
class UserInput:
    """What the user typed: asset type ("stocks" | "crypto") and budget in USD."""

    asset_type: str
    budget_usd: float


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of the budget validation.

    fees_pct is expressed in percent (1.1 means 1.1 % of the budget).
    When is_valid is False, numeric fields are 0.0 and risk_level is "".
    """

    is_valid: bool
    fees_usd: float
    fees_pct: float
    net_budget: float
    risk_level: str
    message: str


def compute_fees(budget: float) -> float:
    """Return fees = FIXED_FEE_USD + PCT_FEE * budget (RG2)."""
    return FIXED_FEE_USD + PCT_FEE * budget


def validate(inp: UserInput) -> ValidationResult:
    """Validate a user input (EF3, EF4, RG1, RG3).

    Rules:
    - unknown asset type, NaN/inf/negative budget, or budget < MIN_BUDGET_USD -> invalid,
      with a clear French message (e.g. "Budget insuffisant : minimum 10 USD.");
    - otherwise valid; fees, fees_pct, net_budget computed (RG4);
    - if fees / budget > HIGH_FEE_THRESHOLD -> risk_level RISK_HIGH and a warning message,
      but is_valid stays True (RG3: never blocks the analysis);
    - else risk_level RISK_LOW.
    """
    if inp.asset_type not in VALID_ASSET_TYPES:
        return ValidationResult(
            is_valid=False,
            fees_usd=0.0,
            fees_pct=0.0,
            net_budget=0.0,
            risk_level="",
            message=f"Type d'actif non reconnu : '{inp.asset_type}'. Choisissez parmi {', '.join(VALID_ASSET_TYPES)}.",
        )

    if math.isnan(inp.budget_usd) or math.isinf(inp.budget_usd) or inp.budget_usd < MIN_BUDGET_USD:
        return ValidationResult(
            is_valid=False,
            fees_usd=0.0,
            fees_pct=0.0,
            net_budget=0.0,
            risk_level="",
            message=f"Budget insuffisant : minimum {int(MIN_BUDGET_USD)} USD.",
        )

    fees_usd = compute_fees(inp.budget_usd)
    fees_pct = (fees_usd / inp.budget_usd) * 100.0
    net_budget = inp.budget_usd - fees_usd

    if (fees_usd / inp.budget_usd) > HIGH_FEE_THRESHOLD:
        risk_level = RISK_HIGH
        message = f"Frais élevés : {fees_pct:.1f} % du budget, risque {RISK_HIGH}."
    else:
        risk_level = RISK_LOW
        message = "Budget valide."

    return ValidationResult(
        is_valid=True,
        fees_usd=fees_usd,
        fees_pct=fees_pct,
        net_budget=net_budget,
        risk_level=risk_level,
        message=message,
    )


def compute_quantity(net_budget: float, price: float, fractional: bool) -> float:
    """Return how many units the net budget buys (RG4, RG5, EF10).

    - fractional=True  -> net_budget / price (no rounding)
    - fractional=False -> rounded DOWN to an integer (as a float, e.g. 1.0)
    - price <= 0 -> ValueError
    - net_budget <= 0 -> 0.0
    """
    if price <= 0 or math.isnan(price):
        raise ValueError(f"Price must be strictly positive, got {price}")
    if net_budget <= 0:
        return 0.0

    qty = net_budget / price
    if fractional:
        return qty
    return float(math.floor(qty))
