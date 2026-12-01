"""Streamlit UI (EF1, EF2, EF9, EF13, EF14, EF18, EF19). UI ONLY: no business logic here (ENF3).

All texts shown to the user are in French. See docs/SPEC.md section 9 for the layout and wording.
State (budget, choices, results) lives in st.session_state only (ENF1).
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import currency, finder, pipeline, validator
from src.pipeline import AssetPrediction
from src.validator import ASSET_CRYPTO, ASSET_STOCKS, UserInput

# --- Chart constants --------------------------------------------------------
PREDICTION_HORIZON_DAYS: int = 5  # RG6: prediction covers 5 trading days


def execute_pipeline(
    asset_type: str,
    val_result: validator.ValidationResult,
    force: bool = False,
) -> None:
    """Run the analysis pipeline with a progress bar (ENF2, EF8, EF12, EF15, EF16)."""
    assets = finder.get_assets(asset_type)
    total_assets = len(assets)
    completed_assets = 0
    seen_symbols: set[str] = set()

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def on_progress(symbol: str, status: str) -> None:
        """Update progress bar and status message during pipeline execution."""
        nonlocal completed_assets
        if status == "loading":
            status_text.info(f"Chargement du modèle : {symbol}…")
        elif status == "training":
            status_text.info(f"Entraînement du modèle : {symbol}…")
        elif status == "predicting":
            status_text.info(f"Calcul des prédictions : {symbol}…")
        elif status == "skipped":
            status_text.warning(f"Données indisponibles pour {symbol}, actif ignoré.")

        if status in ("predicting", "skipped") and symbol not in seen_symbols:
            seen_symbols.add(symbol)
            completed_assets += 1
            progress_bar.progress(min(completed_assets / total_assets, 1.0))

    report = pipeline.run(assets, force=force, on_progress=on_progress)
    recommendation = pipeline.build_recommendation(report, val_result)

    progress_bar.empty()
    status_text.empty()

    st.session_state["report"] = report
    st.session_state["recommendation"] = recommendation


def render_disclaimer() -> None:
    """Render footer disclaimer (EF13)."""
    st.divider()
    st.caption("**Avertissement : prédictions indicatives, sans garantie.**")
    st.caption(
        "Cette application est un outil pédagogique. Les prédictions issues d'un modèle entraîné "
        "sur des données historiques ne garantissent aucun résultat futur et ne constituent pas "
        "un conseil en investissement. Réutiliser un modèle sauvegardé économise des ressources "
        "mais ne le rend pas plus fiable : son accuracy correspond à la date de son entraînement."
    )


def _resolve_display_currency(selected_ccy: str) -> tuple[str, float]:
    """Fetch the active FX rate for *selected_ccy*, falling back to USD on failure (RG17)."""
    if selected_ccy == currency.BASE_CURRENCY:
        return currency.BASE_CURRENCY, 1.0
    try:
        rate = pipeline.fetch_fx_rate(selected_ccy)
        return selected_ccy, rate
    except pipeline.DataUnavailableError:
        st.warning(
            f"Impossible de récupérer le taux de change pour {selected_ccy} "
            "(données indisponibles). Affichage en USD par défaut."
        )
        return currency.BASE_CURRENCY, 1.0


def _convert_chart_data(
    chart_df: pd.DataFrame,
    display_ccy: str,
    fx_rate: float,
) -> tuple[pd.DataFrame, bool]:
    """Convert chart price and SMA columns to *display_ccy* using daily FX history (EF22).

    Falls back to the constant latest *fx_rate* if historical FX data is unavailable.
    Returns ``(converted_df, used_fallback)``.
    """
    if display_ccy == currency.BASE_CURRENCY or chart_df.empty:
        return chart_df, False

    converted = chart_df.copy()
    price_cols = [
        col
        for col in ("Prix", f"SMA {pipeline.SMA_SHORT}", f"SMA {pipeline.SMA_LONG}")
        if col in converted.columns
    ]
    try:
        fx_series = pipeline.fetch_fx_history(display_ccy, pipeline.RECENT_PERIOD)
        for col in price_cols:
            converted[col] = currency.convert_series(converted[col], fx_series)
        return converted, False
    except (pipeline.DataUnavailableError, ValueError):
        for col in price_cols:
            converted[col] = currency.convert_series_constant(converted[col], fx_rate)
        return converted, True


def _build_prediction_chart(
    chart_df: pd.DataFrame,
    pred: AssetPrediction | None,
    display_ccy: str = currency.BASE_CURRENCY,
) -> go.Figure:
    """Build a Plotly figure with price, SMAs, and a prediction overlay (EF14).

    - Price and SMA lines from *chart_df* (columns ``Prix``, ``SMA 10``, ``SMA 50``).
    - If *pred* is not None: a direction marker (green ▲ / red ▼) on the last
      data point, plus a shaded band covering the next 5 trading days.
    """
    fig = go.Figure()

    # --- Price line ---
    fig.add_trace(go.Scatter(
        x=chart_df.index,
        y=chart_df["Prix"],
        mode="lines",
        name="Prix",
        line={"color": "#1f77b4", "width": 2},
    ))

    # --- SMA lines ---
    if "SMA 10" in chart_df.columns:
        fig.add_trace(go.Scatter(
            x=chart_df.index,
            y=chart_df["SMA 10"],
            mode="lines",
            name="SMA 10",
            line={"color": "#ff7f0e", "width": 1, "dash": "dash"},
        ))
    if "SMA 50" in chart_df.columns:
        fig.add_trace(go.Scatter(
            x=chart_df.index,
            y=chart_df["SMA 50"],
            mode="lines",
            name="SMA 50",
            line={"color": "#9467bd", "width": 1, "dash": "dot"},
        ))

    # --- Prediction overlay (marker + shaded horizon band) ---
    if pred is not None and not chart_df.empty:
        is_up = pred.direction == "UP"
        color = "green" if is_up else "red"
        marker_symbol = "triangle-up" if is_up else "triangle-down"
        last_date = chart_df.index[-1]
        last_price = float(chart_df["Prix"].iloc[-1])

        # French-formatted hover label
        prob_str = f"{pred.prob_up * 100:.1f}".replace(".", ",")
        price_str = currency.format_amount(last_price, display_ccy)
        trained_str = pred.trained_at.strftime("%d/%m/%Y")
        hover_text = (
            f"<b>Prédiction : {pred.direction}</b><br>"
            f"Prob. hausse : {prob_str} %<br>"
            f"Prix : {price_str}<br>"
            f"Modèle entraîné le {trained_str}"
        )

        # Direction marker on the last data point
        fig.add_trace(go.Scatter(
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
        ))

        # Shaded band for the prediction horizon (next 5 trading days)
        future_dates = pd.bdate_range(
            start=last_date + pd.tseries.offsets.BDay(1),
            periods=PREDICTION_HORIZON_DAYS,
        )
        if len(future_dates) > 0:
            band_start = future_dates[0]
            band_end = future_dates[-1]
            y_min = float(chart_df["Prix"].min())
            y_max = float(chart_df["Prix"].max())
            band_color = "rgba(0,180,0,0.10)" if is_up else "rgba(220,0,0,0.10)"
            border_color = "rgba(0,180,0,0.35)" if is_up else "rgba(220,0,0,0.35)"
            fig.add_shape(
                type="rect",
                x0=band_start, x1=band_end,
                y0=y_min, y1=y_max,
                fillcolor=band_color,
                line={"width": 1, "color": border_color},
                layer="below",
            )
            # Annotation in the middle of the band
            mid_date = future_dates[len(future_dates) // 2]
            fig.add_annotation(
                x=mid_date,
                y=y_max,
                text=f"Horizon 5j · {pred.direction}",
                showarrow=False,
                font={"size": 10, "color": color},
                yshift=10,
            )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title=f"Prix ({display_ccy})",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
    )

    return fig


def main() -> None:
    """Render the single-page app following docs/SPEC.md section 9."""
    st.set_page_config(page_title="Aide à la décision d'investissement", layout="wide")
    st.title("Aide à la décision d'investissement")
    st.caption("Outil pédagogique, pas un conseil financier")

    current_ccy = st.session_state.get("currency", currency.BASE_CURRENCY)
    if current_ccy not in currency.SUPPORTED_CURRENCIES:
        current_ccy = currency.BASE_CURRENCY

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        asset_type_label = st.radio(
            "Type d'actif",
            options=["Actions", "Cryptomonnaies"],
            horizontal=True,
        )
    with col2:
        budget_input = st.number_input(
            f"Budget ({current_ccy})",
            min_value=0.0,
            value=100.00,
            step=10.0,
            format="%.0f" if current_ccy == "JPY" else "%.2f",
            key="budget_input",
        )
    with col3:
        selected_ccy = st.selectbox(
            "Devise",
            options=currency.SUPPORTED_CURRENCIES,
            index=0,
            key="currency",
        )

    display_ccy, fx_rate = _resolve_display_currency(selected_ccy)
    if display_ccy != currency.BASE_CURRENCY:
        min_ccy_str = currency.format_amount(
            currency.from_usd(validator.MIN_BUDGET_USD, fx_rate),
            display_ccy,
        )
        rate_str = f"{fx_rate:.4f}".replace(".", ",")
        st.caption(f"Minimum : 10 USD (≈ {min_ccy_str}) · Taux indicatif : 1 USD = {rate_str} {display_ccy}")

    asset_type = ASSET_STOCKS if asset_type_label == "Actions" else ASSET_CRYPTO

    analyze_clicked = st.button("Analyser mon budget", type="primary")

    if analyze_clicked:
        budget_usd = currency.to_usd(float(budget_input), fx_rate)
        inp = UserInput(asset_type=asset_type, budget_usd=budget_usd)
        val_result = validator.validate(inp)
        st.session_state["val_result"] = val_result
        st.session_state["analyzed_type"] = asset_type
        if val_result.is_valid:
            execute_pipeline(asset_type, val_result, force=False)
        else:
            st.session_state.pop("report", None)
            st.session_state.pop("recommendation", None)

    # Display results if matching the currently selected asset type
    if "val_result" in st.session_state and st.session_state.get("analyzed_type") == asset_type:
        val_result = st.session_state["val_result"]

        if not val_result.is_valid:
            if (
                display_ccy != currency.BASE_CURRENCY
                and f"minimum {int(validator.MIN_BUDGET_USD)} USD" in val_result.message
            ):
                min_ccy_str = currency.format_amount(
                    currency.from_usd(validator.MIN_BUDGET_USD, fx_rate),
                    display_ccy,
                )
                st.error(
                    f"Budget insuffisant : minimum {int(validator.MIN_BUDGET_USD)} USD "
                    f"(≈ {min_ccy_str})."
                )
            else:
                st.error(val_result.message)
            render_disclaimer()
            return

        # Validation summary box (mockup 4.2), converted to display currency
        fees_str = currency.format_amount(currency.from_usd(val_result.fees_usd, fx_rate), display_ccy)
        pct_str = f"{val_result.fees_pct:.1f}".replace(".", ",")
        net_str = currency.format_amount(currency.from_usd(val_result.net_budget, fx_rate), display_ccy)

        val_details = (
            f"Frais estimés : {fees_str} ({pct_str} % du budget) &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"Budget net : {net_str} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"Risque : {val_result.risk_level}"
        )
        if val_result.risk_level == validator.RISK_HIGH:
            st.warning(f"**{val_result.message}**\n\n{val_details}")
        else:
            st.success(f"**Budget valide**\n\n{val_details}")

        if "report" in st.session_state and "recommendation" in st.session_state:
            report: pipeline.PipelineReport = st.session_state["report"]
            recommendation: pipeline.Recommendation = st.session_state["recommendation"]

            # EF12: Skipped assets message
            if report.skipped:
                for skipped_asset, reason in report.skipped:
                    st.warning(f"Actif ignoré : **{skipped_asset.symbol}** ({skipped_asset.name}) — {reason}")

            # RG15: Save failure warning
            if any(p.save_failed for p in report.predictions):
                st.warning(
                    "Avertissement : la sauvegarde sur disque a échoué pour certains modèles "
                    "(dossier models/ non accessible en écriture). L'analyse continue avec les modèles en mémoire."
                )

            if not report.predictions:
                st.error("Aucun actif n'a pu être analysé. Veuillez vérifier votre connexion réseau.")
                render_disclaimer()
                return

            st.header("Résultats de l'analyse")

            # EF13, RG8: Best opportunity or no UP opportunity
            if recommendation.best is None:
                st.info("Aucune opportunité haussière cette semaine.")
            else:
                best = recommendation.best
                prob_str = f"{best.prob_up * 100:.1f}".replace(".", ",")
                price_str = currency.format_amount(currency.from_usd(best.last_price, fx_rate), display_ccy)
                parts_str = f"{recommendation.quantity:.4f}".replace(".", ",")
                amount_str = currency.format_amount(
                    currency.from_usd(recommendation.amount_invested, fx_rate),
                    display_ccy,
                )

                with st.container(border=True):
                    col_best1, col_best2 = st.columns([3, 1])
                    with col_best1:
                        st.markdown(
                            f"### MEILLEURE OPPORTUNITÉ : {best.asset.symbol} ({best.asset.name})\n\n"
                            f"**Tendance :** {best.direction} &nbsp;&nbsp;|&nbsp;&nbsp; "
                            f"**Probabilité de hausse :** {prob_str} % &nbsp;&nbsp;|&nbsp;&nbsp; "
                            f"**Prix :** {price_str}\n\n"
                            f"**Vous pouvez acheter :** {parts_str} parts (montant : {amount_str})"
                        )
                    with col_best2:
                        st.metric("Tendance", best.direction)

            # EF18: Model summary count line
            oldest_dt = min(p.trained_at for p in report.predictions)
            oldest_str = oldest_dt.strftime("%d/%m/%Y")
            st.caption(
                f"Modèles : {report.n_reused} réutilisés, {report.n_trained} entraînés aujourd'hui "
                f"· plus ancien entraîné le {oldest_str}"
            )

            # EF9, EF11, EF18, EF22: Table of assets ranking
            st.subheader(f"Classement des {len(report.predictions)} actifs")
            table_rows = []
            for rank, p in enumerate(report.predictions, start=1):
                origin = "réutilisé" if p.from_cache else "entraîné"
                trained_date = p.trained_at.strftime("%d/%m/%Y")
                price_val = currency.format_amount(currency.from_usd(p.last_price, fx_rate), display_ccy)
                prob_val = f"{p.prob_up * 100:.1f}".replace(".", ",") + " %"
                acc_val = f"{p.model_accuracy * 100:.1f}".replace(".", ",") + " %"
                base_val = f"{p.baseline_accuracy * 100:.1f}".replace(".", ",") + " %"
                table_rows.append(
                    {
                        "#": rank,
                        "Symbole": p.asset.symbol,
                        "Nom": p.asset.name,
                        "Prix": price_val,
                        "Tendance": p.direction,
                        "Prob. hausse": prob_val,
                        "Fiabilité modèle": f"{acc_val} (base: {base_val})",
                        "Entraîné le": f"{trained_date} ({origin})",
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            # EF19: "Réentraîner les modèles" button
            if st.button("Réentraîner les modèles"):
                execute_pipeline(asset_type, val_result, force=True)
                st.rerun()

            # EF14, EF22: Chart price + SMA + prediction marker for selected asset
            st.subheader("Graphique du prix et des moyennes mobiles")
            symbol_options = [p.asset.symbol for p in report.predictions]
            default_idx = (
                symbol_options.index(recommendation.best.asset.symbol)
                if recommendation.best and recommendation.best.asset.symbol in symbol_options
                else 0
            )
            selected_sym = st.selectbox(
                "Sélectionner un actif pour afficher le graphique :",
                options=symbol_options,
                index=default_idx,
            )

            # Find the prediction for the selected symbol
            selected_pred: AssetPrediction | None = next(
                (p for p in report.predictions if p.asset.symbol == selected_sym),
                None,
            )

            try:
                chart_df = pipeline.get_chart_data(selected_sym)
                display_chart_df, used_fx_fallback = _convert_chart_data(
                    chart_df,
                    display_ccy,
                    fx_rate,
                )
                fig = _build_prediction_chart(display_chart_df, selected_pred, display_ccy=display_ccy)
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "La flèche indique la tendance prédite sur 5 jours, "
                    "pas un prix. Prédiction indicative, sans garantie."
                )
                st.caption(
                    "La prédiction est calculée sur le prix en USD. "
                    "Les montants sont convertis pour l'affichage (taux indicatif)."
                )
                if used_fx_fallback:
                    st.caption(
                        f"Historique du taux de change indisponible pour {display_ccy} : "
                        "graphique converti avec le dernier taux connu."
                    )
            except pipeline.DataUnavailableError as err:
                st.warning(f"Données graphiques indisponibles pour {selected_sym} : {err}")
            except Exception as err:
                st.warning(f"Impossible de charger le graphique pour {selected_sym} : {err}")

    render_disclaimer()


if __name__ == "__main__":
    main()
