"""Offline Streamlit AppTest integration tests for multi-currency UI behavior (EF20-EF22, RG16-RG18)."""
from datetime import datetime, timezone

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import pipeline
from src.finder import Asset
from src.pipeline import AssetPrediction, PipelineReport

APP_PATH = "../app.py"


def _sample_report() -> PipelineReport:
    """Create a minimal deterministic PipelineReport with USD prices."""
    stock = Asset(symbol="AAPL", name="Apple", asset_type="stocks", fractional=False)
    pred = AssetPrediction(
        asset=stock,
        direction="UP",
        prob_up=0.75,
        last_price=100.0,  # 100 USD
        model_accuracy=0.60,
        baseline_accuracy=0.52,
        trained_at=datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc),
        from_cache=True,
    )
    return PipelineReport(predictions=[pred], skipped=[], n_reused=1, n_trained=0)


def test_eur_budget_validation_and_minimum(monkeypatch):
    """EF21/RG1: 9.00 EUR at 0.92 (< 10 USD) is rejected with minimum shown in EUR and no pipeline run."""
    monkeypatch.setattr(pipeline, "fetch_fx_rate", lambda ccy: 0.92 if ccy == "EUR" else 1.0)
    monkeypatch.setattr(
        pipeline,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pipeline.run must not be called")),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.selectbox[0].set_value("EUR")
    at.number_input[0].set_value(9.00)
    at.button[0].click()
    at.run()

    assert not at.exception
    assert len(at.error) == 1
    assert "minimum 10 USD (≈ 9,20 EUR)" in at.error[0].value


def test_jpy_zero_decimal_display(monkeypatch):
    """JPY amounts and chart prices are formatted with 0 decimals."""
    monkeypatch.setattr(pipeline, "run", lambda assets, force=False, on_progress=None: _sample_report())
    chart_idx = pd.date_range("2026-11-27", periods=2, freq="B")
    chart_df = pd.DataFrame(
        {"Prix": [100.0, 100.0], "SMA 10": [99.0, 99.5], "SMA 50": [98.0, 98.5]},
        index=chart_idx,
    )
    monkeypatch.setattr(pipeline, "get_chart_data", lambda sym: chart_df)
    monkeypatch.setattr(pipeline, "fetch_fx_rate", lambda ccy: 150.0 if ccy == "JPY" else 1.0)
    monkeypatch.setattr(
        pipeline,
        "fetch_fx_history",
        lambda ccy, period="2y": pd.Series([150.0, 150.0], index=chart_idx),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.selectbox[0].set_value("JPY")
    at.number_input[0].set_value(15000.0)
    at.button[0].click()
    at.run()

    assert not at.exception
    assert len(at.success) == 1
    assert any("15 000 JPY" in m.value for m in at.markdown)


def test_currency_switch_updates_display_without_rerunning_pipeline(monkeypatch):
    """RG16/EF20/EF22: switching currency updates amounts and chart without calling pipeline.run."""
    run_calls = 0

    def fake_run(assets, force=False, on_progress=None):
        nonlocal run_calls
        run_calls += 1
        return _sample_report()

    monkeypatch.setattr(pipeline, "run", fake_run)
    chart_idx = pd.date_range("2026-11-27", periods=2, freq="B")
    chart_df = pd.DataFrame(
        {"Prix": [100.0, 100.0], "SMA 10": [99.0, 99.5], "SMA 50": [98.0, 98.5]},
        index=chart_idx,
    )
    monkeypatch.setattr(pipeline, "get_chart_data", lambda sym: chart_df)
    monkeypatch.setattr(pipeline, "fetch_fx_rate", lambda ccy: 0.92 if ccy == "EUR" else 1.0)
    monkeypatch.setattr(
        pipeline,
        "fetch_fx_history",
        lambda ccy, period="2y": pd.Series([0.92, 0.92], index=chart_idx),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    # Run analysis in USD
    at.number_input[0].set_value(100.00)
    at.button[0].click()
    at.run()

    assert run_calls == 1
    assert any("100,00 USD" in m.value for m in at.markdown)

    # Switch display currency to EUR without clicking Analyser
    at.selectbox[0].set_value("EUR")
    at.run()

    assert not at.exception
    assert run_calls == 1  # pipeline.run was NOT re-executed
    assert any("92,00 EUR" in m.value for m in at.markdown)
    table_df = at.dataframe[0].value
    assert "92,00 EUR" in list(table_df["Prix"])
    assert any("La prédiction est calculée sur le prix en USD" in c.value for c in at.caption)


def test_fx_failure_falls_back_to_usd_with_french_message(monkeypatch):
    """RG17: FX fetch failure displays a French warning and falls back to USD."""
    def failing_fx(ccy):
        raise pipeline.DataUnavailableError("Network offline")

    monkeypatch.setattr(pipeline, "fetch_fx_rate", failing_fx)

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.selectbox[0].set_value("EUR")
    at.run()

    assert not at.exception
    assert any("Affichage en USD par défaut" in w.value for w in at.warning)
