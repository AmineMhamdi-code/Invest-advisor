"""Pure Plotly figure builders for asset charts, RSI, probability gauge, and comparison (EF14, EF22-EF27).

No Streamlit, no yfinance, no joblib, no disk I/O.
Honesty rule: models predict direction (UP/DOWN) and probability, never future prices.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src import currency

if TYPE_CHECKING:
    from src.pipeline import AssetPrediction

# --- Named chart & signal constants ----------------------------------------
PREDICTION_HORIZON_DAYS: int = 5     # RG6: prediction covers 5 trading days
RSI_OVERBOUGHT: float = 70.0         # Feature 1: RSI overbought threshold
RSI_OVERSOLD: float = 30.0           # Feature 1: RSI oversold threshold
RSI_MIN: float = 0.0
RSI_MAX: float = 100.0
SIGNAL_LOW_THRESHOLD: float = 0.45   # Feature 4: weak-signal lower bound
SIGNAL_HIGH_THRESHOLD: float = 0.55  # Feature 4: weak-signal upper bound
PROB_NEUTRAL: float = 0.50           # Feature 4: neutral 50 % mark
BASE_100_START: float = 100.0        # Feature 5: base-100 normalization start


def classify_probability_signal(prob_up: float) -> str:
    """Return a plain-language French label describing the signal strength."""
    if SIGNAL_LOW_THRESHOLD < prob_up < SIGNAL_HIGH_THRESHOLD:
        return "Signal faible (proche du hasard)"
    return "Signal plus marqué"


def _format_hover_date(dt: Any) -> str:
    """Format a timestamp/date-like value as DD/MM/YYYY."""
    if hasattr(dt, "strftime"):
        return dt.strftime("%d/%m/%Y")
    return str(dt)[:10]


def _format_iso_date(dt: Any) -> str:
    """Format a timestamp/date-like value as YYYY-MM-DD."""
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d")
    return str(dt)[:10]


def _add_test_period_shading(fig: go.Figure, test_dates: pd.DatetimeIndex, has_rsi: bool, y_max: float) -> None:
    """Shade the chronological test period and attach a hover explanation (Feature 2)."""
    if len(test_dates) == 0:
        return

    test_start = test_dates[0]
    test_end = test_dates[-1]

    vrect_kwargs: dict[str, Any] = {
        "x0": test_start,
        "x1": test_end,
        "fillcolor": "rgba(128,128,128,0.12)",
        "line_width": 1,
        "line_dash": "dot",
        "line_color": "rgba(128,128,128,0.45)",
        "layer": "below",
        "annotation_text": "Période de test",
        "annotation_position": "top left",
    }
    if has_rsi:
        fig.add_vrect(**vrect_kwargs, row=1, col=1)
    else:
        fig.add_vrect(**vrect_kwargs)

    # Invisible hover markers along the top of the zone so hovering explains accuracy
    hover_trace = go.Scatter(
        x=test_dates,
        y=[y_max] * len(test_dates),
        mode="markers",
        name="Période de test",
        marker={"size": 8, "opacity": 0.0},
        hovertext="La fiabilité affichée (accuracy) est mesurée sur cette période.",
        hoverinfo="text",
        showlegend=False,
    )
    if has_rsi:
        fig.add_trace(hover_trace, row=1, col=1)
    else:
        fig.add_trace(hover_trace)


def _add_past_prediction_markers(
    fig: go.Figure,
    chart_df: pd.DataFrame,
    close_s: pd.Series,
    pred: AssetPrediction | None,
    has_rsi: bool,
) -> None:
    """Plot green/red markers strictly on out-of-sample rows with a known target (Feature 3)."""
    required_cols = {"in_test", "correct", "predicted", "actual"}
    if not required_cols.issubset(chart_df.columns):
        return

    oos_mask = (
        chart_df["in_test"].astype(bool)
        & chart_df["correct"].notna()
        & chart_df["predicted"].notna()
        & chart_df["actual"].notna()
    )
    if pred is not None and getattr(pred, "test_start_date", ""):
        iso_dates = pd.Series([_format_iso_date(dt) for dt in chart_df.index], index=chart_df.index)
        oos_mask = oos_mask & (iso_dates >= pred.test_start_date)

    oos_df = chart_df.loc[oos_mask]
    if oos_df.empty:
        return

    for is_correct, name, symbol, color in (
        (True, "Prédiction correcte", "triangle-up", "#2ca02c"),
        (False, "Prédiction erronée", "x", "#d62728"),
    ):
        sub = oos_df.loc[oos_df["correct"].astype(bool) == is_correct]
        if sub.empty:
            continue

        verdict = "Correct" if is_correct else "Erreur"
        hover_texts = [
            (
                f"{_format_hover_date(dt)}<br>"
                f"Prédit : {row['predicted']} · Réel : {row['actual']} ({verdict})"
            )
            for dt, row in sub.iterrows()
        ]
        trace = go.Scatter(
            x=sub.index,
            y=close_s.loc[sub.index],
            mode="markers",
            name=name,
            marker={"symbol": symbol, "size": 9, "color": color},
            hovertext=hover_texts,
            hoverinfo="text",
        )
        if has_rsi:
            fig.add_trace(trace, row=1, col=1)
        else:
            fig.add_trace(trace)


def _add_rsi_panel(fig: go.Figure, chart_df: pd.DataFrame) -> None:
    """Populate row 2 with the RSI line, 30/70 thresholds, and overbought/oversold shading (Feature 1)."""
    rsi_s = chart_df["rsi"]
    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=rsi_s,
            mode="lines",
            name="RSI (14)",
            line={"color": "#2ca02c", "width": 1.5},
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=RSI_OVERBOUGHT,
        line_dash="dash",
        line_color="rgba(220,0,0,0.65)",
        line_width=1,
        row=2,
        col=1,
    )
    fig.add_hline(
        y=RSI_OVERSOLD,
        line_dash="dash",
        line_color="rgba(0,160,0,0.65)",
        line_width=1,
        row=2,
        col=1,
    )
    fig.add_hrect(
        y0=RSI_OVERBOUGHT,
        y1=RSI_MAX,
        fillcolor="rgba(220,0,0,0.08)",
        line_width=0,
        layer="below",
        row=2,
        col=1,
    )
    fig.add_hrect(
        y0=RSI_MIN,
        y1=RSI_OVERSOLD,
        fillcolor="rgba(0,180,0,0.08)",
        line_width=0,
        layer="below",
        row=2,
        col=1,
    )


def build_asset_chart(
    chart_df: pd.DataFrame,
    pred: AssetPrediction | None,
    display_ccy: str = currency.BASE_CURRENCY,
    show_past_predictions: bool = True,
) -> go.Figure:
    """Build the asset price + SMAs + optional RSI subplot figure (EF14, EF22-EF25).

    Supports both the full ``get_chart_data(prediction)`` schema (``close``, ``sma_short``,
    ``sma_long``, ``rsi``, ``in_test``, ``proba_up``, ``predicted``, ``actual``, ``correct``)
    and legacy ``Prix``/``SMA 10``/``SMA 50`` DataFrames. Never draws an invented future price line.
    """
    has_rsi = "rsi" in chart_df.columns
    if has_rsi:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.72, 0.28],
        )
    else:
        fig = go.Figure()

    close_s = chart_df["close"] if "close" in chart_df.columns else chart_df["Prix"]
    sma10_s = chart_df["sma_short"] if "sma_short" in chart_df.columns else chart_df.get("SMA 10")
    sma50_s = chart_df["sma_long"] if "sma_long" in chart_df.columns else chart_df.get("SMA 50")

    def _add_price_trace(trace: go.Scatter) -> None:
        if has_rsi:
            fig.add_trace(trace, row=1, col=1)
        else:
            fig.add_trace(trace)

    _add_price_trace(
        go.Scatter(
            x=chart_df.index,
            y=close_s,
            mode="lines",
            name="Prix",
            line={"color": "#1f77b4", "width": 2},
        )
    )

    if sma10_s is not None:
        _add_price_trace(
            go.Scatter(
                x=chart_df.index,
                y=sma10_s,
                mode="lines",
                name="SMA 10",
                line={"color": "#ff7f0e", "width": 1, "dash": "dash"},
            )
        )
    if sma50_s is not None:
        _add_price_trace(
            go.Scatter(
                x=chart_df.index,
                y=sma50_s,
                mode="lines",
                name="SMA 50",
                line={"color": "#9467bd", "width": 1, "dash": "dot"},
            )
        )

    if not chart_df.empty and "in_test" in chart_df.columns and chart_df["in_test"].any():
        test_dates = pd.DatetimeIndex(chart_df.index[chart_df["in_test"].astype(bool)])
        _add_test_period_shading(fig, test_dates, has_rsi, y_max=float(close_s.max()))

    if show_past_predictions and not chart_df.empty:
        _add_past_prediction_markers(fig, chart_df, close_s, pred, has_rsi)

    # Latest prediction marker + 5-day direction horizon band (no invented future price line)
    if pred is not None and not chart_df.empty:
        is_up = pred.direction == "UP"
        color = "green" if is_up else "red"
        marker_symbol = "triangle-up" if is_up else "triangle-down"
        last_date = chart_df.index[-1]
        last_price = float(close_s.iloc[-1])

        prob_str = f"{pred.prob_up * 100:.1f}".replace(".", ",")
        price_str = currency.format_amount(last_price, display_ccy)
        trained_str = _format_hover_date(pred.trained_at)
        hover_text = (
            f"<b>Prédiction : {pred.direction}</b><br>"
            f"Prob. hausse : {prob_str} %<br>"
            f"Prix : {price_str}<br>"
            f"Modèle entraîné le {trained_str}"
        )

        _add_price_trace(
            go.Scatter(
                x=[last_date],
                y=[last_price],
                mode="markers",
                name=f"Prédiction {pred.direction}",
                marker={
                    "symbol": marker_symbol,
                    "size": 16,
                    "color": color,
                    "line": {"width": 1, "color": "white"},
                },
                hovertext=hover_text,
                hoverinfo="text",
            )
        )

        if hasattr(last_date, "strftime"):
            future_dates = pd.bdate_range(
                start=last_date + pd.tseries.offsets.BDay(1),
                periods=PREDICTION_HORIZON_DAYS,
            )
        elif isinstance(last_date, (int, float)):
            future_dates = [last_date + i for i in range(1, PREDICTION_HORIZON_DAYS + 1)]
        else:
            future_dates = []
        if len(future_dates) > 0:
            band_start = future_dates[0]
            band_end = future_dates[-1]
            y_min = float(close_s.min())
            y_max = float(close_s.max())
            band_color = "rgba(0,180,0,0.10)" if is_up else "rgba(220,0,0,0.10)"
            border_color = "rgba(0,180,0,0.35)" if is_up else "rgba(220,0,0,0.35)"
            shape_kwargs: dict[str, Any] = {
                "type": "rect",
                "x0": band_start,
                "x1": band_end,
                "y0": y_min,
                "y1": y_max,
                "fillcolor": band_color,
                "line": {"width": 1, "color": border_color},
                "layer": "below",
            }
            annot_kwargs: dict[str, Any] = {
                "x": future_dates[len(future_dates) // 2],
                "y": y_max,
                "text": f"Horizon 5j · {pred.direction}",
                "showarrow": False,
                "font": {"size": 10, "color": color},
                "yshift": 10,
            }
            if has_rsi:
                fig.add_shape(**shape_kwargs, row=1, col=1)
                fig.add_annotation(**annot_kwargs, row=1, col=1)
            else:
                fig.add_shape(**shape_kwargs)
                fig.add_annotation(**annot_kwargs)

    if has_rsi:
        _add_rsi_panel(fig, chart_df)
        fig.update_yaxes(title_text=f"Prix ({display_ccy})", row=1, col=1)
        fig.update_yaxes(title_text="RSI", range=[RSI_MIN, RSI_MAX], row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_layout(
            height=620,
            hovermode="x unified",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            margin={"l": 40, "r": 20, "t": 40, "b": 40},
        )
    else:
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title=f"Prix ({display_ccy})",
            hovermode="x unified",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            margin={"l": 40, "r": 20, "t": 30, "b": 40},
        )

    return fig


def build_probability_gauge(prob_up: float) -> go.Figure:
    """Build a compact horizontal gauge displaying prob_up from 0 to 100 % with a 50 % mark (Feature 4)."""
    clamped = max(0.0, min(1.0, float(prob_up)))
    prob_pct = clamped * 100.0
    prob_label = f"{prob_pct:.0f}".replace(".", ",")
    signal_text = classify_probability_signal(clamped)
    bar_color = "#2ca02c" if clamped >= PROB_NEUTRAL else "#d62728"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": " %", "valueformat": ".1f"},
            title={
                "text": (
                    f"Probabilité de hausse : {prob_label} %<br>"
                    f"<span style='font-size:0.78em;color:#555'>{signal_text}</span>"
                ),
                "font": {"size": 14},
            },
            gauge={
                "shape": "bullet",
                "axis": {"range": [0, 100], "ticksuffix": " %"},
                "bar": {"color": bar_color, "thickness": 0.55},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 50], "color": "rgba(220,0,0,0.16)"},
                    {"range": [50, 100], "color": "rgba(0,180,0,0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#111111", "width": 3},
                    "thickness": 0.9,
                    "value": PROB_NEUTRAL * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=130,
        margin={"l": 20, "r": 30, "t": 55, "b": 20},
    )
    return fig


def normalize_base_100(closes_df: pd.DataFrame) -> pd.DataFrame:
    """Rebase each asset's closing price series to 100 at its first available date (Feature 5)."""
    if closes_df.empty:
        return closes_df.copy()

    normalized: dict[str, pd.Series] = {}
    for col in closes_df.columns:
        series = pd.to_numeric(closes_df[col], errors="coerce")
        valid = series.dropna()
        if valid.empty:
            continue
        first_val = float(valid.iloc[0])
        if first_val <= 0.0:
            continue
        normalized[col] = (series / first_val) * BASE_100_START

    return pd.DataFrame(normalized, index=closes_df.index)


def build_comparison_chart(
    closes_df: pd.DataFrame,
    best_symbol: str | None = None,
    selected_symbol: str | None = None,
) -> go.Figure:
    """Build a base-100 comparison chart highlighting the best and selected assets (Feature 5)."""
    norm_df = normalize_base_100(closes_df)
    fig = go.Figure()

    for sym in norm_df.columns:
        is_best = best_symbol is not None and sym == best_symbol
        is_selected = selected_symbol is not None and sym == selected_symbol

        if is_best and is_selected:
            label = f"{sym} (meilleure · sélectionnée)"
        elif is_best:
            label = f"{sym} (meilleure)"
        elif is_selected:
            label = f"{sym} (sélectionnée)"
        else:
            label = sym

        is_highlighted = is_best or is_selected
        fig.add_trace(
            go.Scatter(
                x=norm_df.index,
                y=norm_df[sym],
                mode="lines",
                name=label,
                line={"width": 3.5 if is_highlighted else 1.4},
                opacity=1.0 if is_highlighted else 0.55,
            )
        )

    fig.add_hline(y=BASE_100_START, line_dash="dot", line_color="rgba(120,120,120,0.6)", line_width=1)
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Performance (Base 100)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        height=480,
    )
    return fig
