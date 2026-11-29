"""Unit tests for src/validator.py (ENF5). These define the expected behavior."""
import math

import pytest

from src import validator as v
from src.validator import UserInput, compute_fees, compute_quantity, validate


def test_default_parameters():
    assert v.MIN_BUDGET_USD == 10.0
    assert v.FIXED_FEE_USD == 1.0
    assert v.PCT_FEE == pytest.approx(0.001)
    assert v.HIGH_FEE_THRESHOLD == pytest.approx(0.05)


def test_compute_fees_matches_rg2():
    assert compute_fees(100.0) == pytest.approx(1.10)
    assert compute_fees(1000.0) == pytest.approx(2.0)


def test_valid_budget_mockup_example():
    r = validate(UserInput("stocks", 100.0))
    assert r.is_valid
    assert r.fees_usd == pytest.approx(1.10)
    assert r.fees_pct == pytest.approx(1.1)
    assert r.net_budget == pytest.approx(98.90)
    assert r.risk_level == v.RISK_LOW


def test_budget_just_below_minimum_is_rejected():
    r = validate(UserInput("crypto", 9.99))
    assert not r.is_valid
    assert "10" in r.message          # mentions the minimum
    assert r.net_budget == 0.0 and r.fees_usd == 0.0


def test_budget_exactly_minimum_is_accepted():
    assert validate(UserInput("crypto", 10.0)).is_valid


def test_high_fees_give_high_risk_but_do_not_block():
    r = validate(UserInput("stocks", 10.0))        # fees 1.01 -> 10.1 % > 5 %
    assert r.is_valid
    assert r.risk_level == v.RISK_HIGH
    assert r.fees_pct == pytest.approx(10.1)
    assert r.message                                # a warning is provided


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_invalid_budget_values(bad):
    assert not validate(UserInput("stocks", bad)).is_valid


def test_unknown_asset_type_is_invalid():
    assert not validate(UserInput("bonds", 100.0)).is_valid


def test_quantity_fractional():
    assert compute_quantity(98.9, 50.0, True) == pytest.approx(1.978)


def test_quantity_not_fractional_rounds_down():
    q = compute_quantity(98.9, 50.0, False)
    assert q == 1.0
    assert isinstance(q, float)


def test_quantity_edge_cases():
    assert compute_quantity(0.0, 50.0, True) == 0.0
    assert compute_quantity(-1.0, 50.0, True) == 0.0
    assert compute_quantity(10.0, 50.0, False) == 0.0   # cannot afford one share
    with pytest.raises(ValueError):
        compute_quantity(100.0, 0.0, True)
    with pytest.raises(ValueError):
        compute_quantity(100.0, -3.0, True)
    assert not math.isnan(compute_quantity(100.0, 3.0, True))
