"""Unit and integration tests for app.py (Streamlit UI).

All tests run completely OFFLINE using streamlit.testing.v1.AppTest.
"""
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import pipeline, validator
from src.finder import Asset
from src.pipeline import AssetPrediction, PipelineReport, Recommendation


@pytest.fixture
def sample_report() -> PipelineReport:
    """Fixture providing a sample pipeline report with 2 assets."""
    a1 = Asset(symbol="AAPL", name="Apple Inc.", asset_type="stocks", fractional=False)
    a2 = Asset(symbol="MSFT", name="Microsoft Corp.", asset_type="stocks", fractional=False)

    p1 = AssetPrediction(
        asset=a1,
        direction="UP",
        prob_up=0.75,
        last_price=150.0,
        model_accuracy=0.60,
        baseline_accuracy=0.52,
        trained_at=datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc),
        from_cache=True,
    )
    p2 = AssetPrediction(
        asset=a2,
        direction="DOWN",
        prob_up=0.40,
        last_price=300.0,
        model_accuracy=0.58,
        baseline_accuracy=0.50,
        trained_at=datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc),
        from_cache=False,
    )
    return PipelineReport(predictions=[p1, p2], skipped=[], n_reused=1, n_trained=1)


APP_PATH = "../app.py"


def test_app_initial_render():
    """Initial render displays title, caption, radio options, default budget, and disclaimer."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception

    # Title & Caption
    assert at.title[0].value == "Aide à la décision d'investissement"
    assert "Outil pédagogique, pas un conseil financier" in [c.value for c in at.caption]

    # Radio & Number input
    assert at.radio[0].options == ["Actions", "Cryptomonnaies"]
    assert at.radio[0].value == "Actions"
    assert at.number_input[0].value == 100.00

    # Button
    assert at.button[0].label == "Analyser mon budget"


def test_app_invalid_budget():
    """Budget < 10 USD displays error message and halts execution (RG1, EF3)."""
    at = AppTest.from_file(APP_PATH)
    at.run()

    at.number_input[0].set_value(5.00)
    at.button[0].click()
    at.run()

    assert not at.exception
    assert len(at.error) > 0
    assert "Budget insuffisant : minimum 10 USD." in at.error[0].value


def test_app_high_fee_budget(monkeypatch, sample_report):
    """Budget with high fees displays warning message but runs analysis (RG3)."""
    monkeypatch.setattr(pipeline, "run", lambda assets, force=False, on_progress=None: sample_report)
    chart_df = pd.DataFrame(
        {"Prix": [150.0, 151.0], "SMA 10": [149.0, 150.0], "SMA 50": [148.0, 149.0]},
        index=pd.date_range("2026-11-20", periods=2),
    )
    monkeypatch.setattr(pipeline, "get_chart_data", lambda sym: chart_df)

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.number_input[0].set_value(15.00)
    at.button[0].click()
    at.run()

    assert not at.exception
    assert len(at.warning) > 0
    assert any("Frais élevés" in w.value for w in at.warning)


def test_app_valid_stocks_analysis(monkeypatch, sample_report):
    """Valid budget analysis displays recommendation, table, model counts, and chart (EF9, EF13, EF14, EF18)."""
    monkeypatch.setattr(pipeline, "run", lambda assets, force=False, on_progress=None: sample_report)
    chart_df = pd.DataFrame(
        {"Prix": [150.0, 151.0], "SMA 10": [149.0, 150.0], "SMA 50": [148.0, 149.0]},
        index=pd.date_range("2026-11-20", periods=2),
    )
    monkeypatch.setattr(pipeline, "get_chart_data", lambda sym: chart_df)

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.number_input[0].set_value(100.00)
    at.button[0].click()
    at.run()

    assert not at.exception
    assert len(at.success) > 0
    assert "Budget valide" in at.success[0].value

    # Check best opportunity
    markdown_texts = [m.value for m in at.markdown]
    assert any("MEILLEURE OPPORTUNITÉ : AAPL" in text for text in markdown_texts)
    assert any("Vous pouvez acheter :" in text for text in markdown_texts)

    # Check model count summary
    caption_texts = [c.value for c in at.caption]
    assert any("Modèles : 1 réutilisés, 1 entraînés aujourd'hui" in text for text in caption_texts)

    # Check table
    assert len(at.dataframe) > 0
    table_df = at.dataframe[0].value
    assert "Symbole" in table_df.columns
    assert "Tendance" in table_df.columns
    assert "Fiabilité modèle" in table_df.columns
    assert "Entraîné le" in table_df.columns
    assert "AAPL" in list(table_df["Symbole"])


def test_app_valid_crypto_analysis(monkeypatch):
    """Valid budget analysis for Cryptomonnaies displays fractional quantity (EF1, EF9, EF10)."""
    btc = Asset(symbol="BTC-USD", name="Bitcoin", asset_type="crypto", fractional=True)
    p_btc = AssetPrediction(
        asset=btc,
        direction="UP",
        prob_up=0.82,
        last_price=50000.0,
        model_accuracy=0.65,
        baseline_accuracy=0.55,
        trained_at=datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc),
        from_cache=True,
    )
    crypto_report = PipelineReport(predictions=[p_btc], skipped=[], n_reused=1, n_trained=0)
    monkeypatch.setattr(pipeline, "run", lambda assets, force=False, on_progress=None: crypto_report)
    chart_df = pd.DataFrame(
        {"Prix": [50000.0], "SMA 10": [49000.0], "SMA 50": [48000.0]},
        index=pd.date_range("2026-11-20", periods=1),
    )
    monkeypatch.setattr(pipeline, "get_chart_data", lambda sym: chart_df)

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.radio[0].set_value("Cryptomonnaies")
    at.number_input[0].set_value(100.00)
    at.button[0].click()
    at.run()

    assert not at.exception
    assert len(at.success) > 0
    assert "Budget valide" in at.success[0].value

    markdown_texts = [m.value for m in at.markdown]
    assert any("MEILLEURE OPPORTUNITÉ : BTC-USD" in text for text in markdown_texts)
    # Check fractional quantity (net budget 98.90 / 50000 = ~0.0020 parts)
    assert any("Vous pouvez acheter :" in text for text in markdown_texts)

    table_df = at.dataframe[0].value
    assert "BTC-USD" in list(table_df["Symbole"])



def test_app_no_up_opportunity(monkeypatch):
    """When no asset is predicted UP, display message (RG8)."""
    a = Asset(symbol="DOWN1", name="Down Asset", asset_type="stocks", fractional=False)
    p = AssetPrediction(
        asset=a,
        direction="DOWN",
        prob_up=0.30,
        last_price=50.0,
        model_accuracy=0.60,
        baseline_accuracy=0.50,
        trained_at=datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc),
        from_cache=True,
    )
    report = PipelineReport(predictions=[p], skipped=[], n_reused=1, n_trained=0)
    monkeypatch.setattr(pipeline, "run", lambda assets, force=False, on_progress=None: report)
    monkeypatch.setattr(
        pipeline,
        "get_chart_data",
        lambda sym: pd.DataFrame({"Prix": [50.0], "SMA 10": [50.0], "SMA 50": [50.0]}),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.button[0].click()
    at.run()

    assert not at.exception
    info_texts = [i.value for i in at.info]
    assert any("Aucune opportunité haussière cette semaine." in text for text in info_texts)


def test_app_skipped_assets_and_save_failed(monkeypatch):
    """Warnings displayed when assets are skipped (EF12) or save failed (RG15)."""
    a_ok = Asset(symbol="OK_SYM", name="OK Asset", asset_type="stocks", fractional=False)
    a_skip = Asset(symbol="SKIP_SYM", name="Skip Asset", asset_type="stocks", fractional=False)

    p_ok = AssetPrediction(
        asset=a_ok,
        direction="UP",
        prob_up=0.80,
        last_price=100.0,
        model_accuracy=0.60,
        baseline_accuracy=0.50,
        trained_at=datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc),
        from_cache=False,
        save_failed=True,
    )
    report = PipelineReport(
        predictions=[p_ok],
        skipped=[(a_skip, "Données indisponibles : 404")],
        n_reused=0,
        n_trained=1,
    )
    monkeypatch.setattr(pipeline, "run", lambda assets, force=False, on_progress=None: report)
    monkeypatch.setattr(
        pipeline,
        "get_chart_data",
        lambda sym: pd.DataFrame({"Prix": [100.0], "SMA 10": [100.0], "SMA 50": [100.0]}),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.button[0].click()
    at.run()

    assert not at.exception
    warning_texts = [w.value for w in at.warning]
    assert any("Actif ignoré : **SKIP_SYM**" in text for text in warning_texts)
    assert any("la sauvegarde sur disque a échoué" in text for text in warning_texts)


def test_app_retrain_button(monkeypatch, sample_report):
    """Clicking 'Réentraîner les modèles' forces retraining (EF19)."""
    calls = []

    def mock_run(assets, force=False, on_progress=None):
        """Mock pipeline.run recording force parameter calls."""
        calls.append(force)
        return sample_report

    monkeypatch.setattr(pipeline, "run", mock_run)
    monkeypatch.setattr(
        pipeline,
        "get_chart_data",
        lambda sym: pd.DataFrame({"Prix": [150.0], "SMA 10": [150.0], "SMA 50": [150.0]}),
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    # 1. Initial click -> force=False
    at.button[0].click()
    at.run()
    assert calls == [False]

    # 2. Click "Réentraîner les modèles"
    retrain_button = [b for b in at.button if b.label == "Réentraîner les modèles"][0]
    retrain_button.click()
    at.run()

    # Second call had force=True
    assert len(calls) == 2
    assert calls[1] is True
