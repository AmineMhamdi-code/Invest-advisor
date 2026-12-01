"""Unit tests for src/charts.py (EF14, EF22-EF27, RG19).

All tests run completely offline without Streamlit, yfinance, or disk access.
"""
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src import charts
from src.finder import Asset
from src.pipeline import AssetPrediction


def _make_chart_df(n_rows: int = 120, test_idx: int = 80) -> tuple[pd.DataFrame, AssetPrediction]:
    """Build a synthetic chart DataFrame matching pipeline.get_chart_data() output."""
    idx = pd.date_range("2025-01-01", periods=n_rows, freq="B")
    close = pd.Series(100.0 + np.linspace(0.0, 20.0, n_rows), index=idx)
    sma_short = close.rolling(10).mean().bfill()
    sma_long = close.rolling(50).mean().bfill()
    rsi = pd.Series(50.0 + 25.0 * np.sin(np.linspace(0, 6, n_rows)), index=idx)

    in_test = np.arange(n_rows) >= test_idx
    eval_mask = (np.arange(n_rows) >= test_idx) & (np.arange(n_rows) < n_rows - 5)

    proba_up = np.where(eval_mask, 0.62, np.nan)
    predicted = pd.Series(np.where(eval_mask, "UP", None), index=idx, dtype="object")
    actual = pd.Series(
        [("UP" if i % 2 == 0 else "DOWN") if eval_mask[i] else None for i in range(n_rows)],
        index=idx,
        dtype="object",
    )
    correct = pd.Series(
        [(i % 2 == 0) if eval_mask[i] else None for i in range(n_rows)],
        index=idx,
        dtype="object",
    )

    df = pd.DataFrame(
        {
            "close": close,
            "sma_short": sma_short,
            "sma_long": sma_long,
            "rsi": rsi,
            "in_test": in_test,
            "proba_up": proba_up,
            "predicted": predicted,
            "actual": actual,
            "correct": correct,
        },
        index=idx,
    )
    pred = AssetPrediction(
        asset=Asset("AAPL", "Apple", "stocks", False),
        direction="UP",
        prob_up=0.62,
        last_price=float(close.iloc[-1]),
        model_accuracy=0.55,
        baseline_accuracy=0.50,
        trained_at=datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc),
        from_cache=True,
        test_start_date=idx[test_idx].strftime("%Y-%m-%d"),
        data_end_date=idx[-1].strftime("%Y-%m-%d"),
    )
    return df, pred


def test_charts_module_is_pure():
    """charts.py must not import streamlit, yfinance, or joblib."""
    import inspect
    src_text = inspect.getsource(charts)
    for forbidden in ("import streamlit", "import yfinance", "import joblib"):
        assert forbidden not in src_text


def test_rsi_panel_has_30_and_70_lines():
    """Feature 1: RSI subplot includes horizontal lines at 30 and 70 and shared x-axis."""
    df, pred = _make_chart_df()
    fig = charts.build_asset_chart(df, pred, display_ccy="USD", show_past_predictions=True)

    rsi_traces = [tr for tr in fig.data if tr.name == "RSI (14)"]
    assert len(rsi_traces) == 1

    # Horizontal lines at y=30 and y=70 exist on the figure shapes
    hline_ys = [
        shape.y0
        for shape in fig.layout.shapes
        if shape.type == "line" and shape.y0 == shape.y1
    ]
    assert charts.RSI_OVERSOLD in hline_ys
    assert charts.RSI_OVERBOUGHT in hline_ys


def test_test_zone_shading_covers_exact_test_dates():
    """Feature 2: shaded test zone covers exactly the first to last test_date."""
    df, pred = _make_chart_df(n_rows=120, test_idx=80)
    fig = charts.build_asset_chart(df, pred, display_ccy="USD", show_past_predictions=True)

    test_dates = df.index[df["in_test"]]
    expected_x0 = test_dates[0]
    expected_x1 = test_dates[-1]

    matching_vrects = [
        s for s in fig.layout.shapes
        if s.type == "rect" and pd.Timestamp(s.x0) == expected_x0 and pd.Timestamp(s.x1) == expected_x1
    ]
    assert len(matching_vrects) == 1
    assert any(a.text == "Période de test" for a in fig.layout.annotations)


def test_past_prediction_markers_only_inside_test_period_and_toggleable():
    """Feature 3 / RG19: correct/wrong markers appear strictly inside test period and toggle off."""
    df, pred = _make_chart_df(n_rows=120, test_idx=80)
    fig = charts.build_asset_chart(df, pred, display_ccy="USD", show_past_predictions=True)

    test_start = pd.Timestamp(pred.test_start_date)
    last_eval_date = df.index[-6]  # last 5 rows have no target

    marker_traces = [
        tr for tr in fig.data
        if tr.name in ("Prédiction correcte", "Prédiction erronée")
    ]
    assert len(marker_traces) == 2

    total_markers = 0
    for tr in marker_traces:
        xs = pd.to_datetime(list(tr.x))
        assert all(x >= test_start for x in xs)
        assert all(x <= last_eval_date for x in xs)
        total_markers += len(xs)

    expected_eval_count = int(df["correct"].notna().sum())
    assert total_markers == expected_eval_count

    # Toggle off removes the markers
    fig_off = charts.build_asset_chart(df, pred, display_ccy="USD", show_past_predictions=False)
    off_markers = [
        tr for tr in fig_off.data
        if tr.name in ("Prédiction correcte", "Prédiction erronée")
    ]
    assert off_markers == []


def test_no_trace_extends_into_future_prices():
    """Honesty rule: no Scatter trace extends beyond the last observed historical date."""
    df, pred = _make_chart_df()
    fig = charts.build_asset_chart(df, pred, display_ccy="USD", show_past_predictions=True)

    last_date = df.index[-1]
    for tr in fig.data:
        if hasattr(tr, "x") and tr.x is not None and len(tr.x) > 0:
            max_x = max(pd.to_datetime(list(tr.x)))
            assert max_x <= last_date


def test_probability_gauge_value_threshold_and_signal_labels():
    """Feature 4: gauge reflects prob_up (0-100 %), has 50 % mark, and classifies signal."""
    fig = charts.build_probability_gauge(0.54)
    ind = fig.data[0]
    assert ind.value == pytest.approx(54.0)
    assert ind.gauge.threshold.value == pytest.approx(50.0)
    assert "Probabilité de hausse : 54 %" in ind.title.text
    assert "Signal faible (proche du hasard)" in ind.title.text

    assert charts.classify_probability_signal(0.50) == "Signal faible (proche du hasard)"
    assert charts.classify_probability_signal(0.46) == "Signal faible (proche du hasard)"
    assert charts.classify_probability_signal(0.60) == "Signal plus marqué"
    assert charts.classify_probability_signal(0.40) == "Signal plus marqué"


def test_comparison_base_100_and_highlighting():
    """Feature 5: normalized series all start at 100 and highlight best/selected assets."""
    idx = pd.date_range("2026-09-01", periods=10, freq="B")
    closes = pd.DataFrame(
        {
            "AAPL": [200.0 + i * 5.0 for i in range(10)],
            "MSFT": [400.0 - i * 4.0 for i in range(10)],
            "NVDA": [100.0 + i * 2.0 for i in range(10)],
        },
        index=idx,
    )
    norm = charts.normalize_base_100(closes)
    for col in norm.columns:
        assert float(norm[col].iloc[0]) == pytest.approx(100.0)

    fig = charts.build_comparison_chart(closes, best_symbol="AAPL", selected_symbol="NVDA")
    assert len(fig.data) == 3
    widths = {tr.name: tr.line.width for tr in fig.data}
    assert widths["AAPL (meilleure)"] > widths["MSFT"]
    assert widths["NVDA (sélectionnée)"] > widths["MSFT"]
