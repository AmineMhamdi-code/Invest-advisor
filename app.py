"""Streamlit UI (EF1, EF2, EF9, EF13, EF14, EF18, EF19). UI ONLY: no business logic here (ENF3).

All texts shown to the user are in French. See docs/SPEC.md section 9 for the layout and wording.
State (budget, choices, results) lives in st.session_state only (ENF1).
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import charts, currency, finder, pipeline, validator
from src.pipeline import AssetPrediction
from src.validator import ASSET_CRYPTO, ASSET_STOCKS, UserInput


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
        for col in (
            "close",
            "sma_short",
            "sma_long",
            "Prix",
            f"SMA {pipeline.SMA_SHORT}",
            f"SMA {pipeline.SMA_LONG}",
        )
        if col in converted.columns
    ]
    try:
        fx_series = pipeline.fetch_fx_history(display_ccy, pipeline.TRAIN_PERIOD)
        for col in price_cols:
            converted[col] = currency.convert_series(converted[col], fx_series)
        return converted, False
    except (pipeline.DataUnavailableError, ValueError):
        for col in price_cols:
            converted[col] = currency.convert_series_constant(converted[col], fx_rate)
        return converted, True


def _render_asset_chart_tab(
    report: pipeline.PipelineReport,
    recommendation: pipeline.Recommendation,
    display_ccy: str,
    fx_rate: float,
) -> str:
    """Render asset selector, probability gauge, RSI/test-zone/past-prediction chart; return selected symbol."""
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

    selected_pred: AssetPrediction | None = next(
        (p for p in report.predictions if p.asset.symbol == selected_sym),
        None,
    )

    chart_df: pd.DataFrame | None = None
    used_fx_fallback = False
    try:
        raw_chart_df = pipeline.get_chart_data(selected_pred if selected_pred is not None else selected_sym)
        chart_df, used_fx_fallback = _convert_chart_data(raw_chart_df, display_ccy, fx_rate)
    except pipeline.DataUnavailableError as err:
        st.warning(f"Données graphiques indisponibles pour {selected_sym} : {err}")
    except Exception as err:
        st.warning(f"Impossible de charger le graphique pour {selected_sym} : {err}")

    # Feature 4: Probability gauge + Feature 2/3 reliability summary
    if selected_pred is not None:
        col_gauge, col_meta = st.columns([1, 2])
        with col_gauge:
            gauge_fig = charts.build_probability_gauge(selected_pred.prob_up)
            st.plotly_chart(gauge_fig, use_container_width=True)
        with col_meta:
            trained_str = selected_pred.trained_at.strftime("%d/%m/%Y")
            acc_str = f"{selected_pred.model_accuracy * 100:.1f}".replace(".", ",")
            base_str = f"{selected_pred.baseline_accuracy * 100:.1f}".replace(".", ",")
            st.markdown(
                f"**Modèle entraîné le {trained_str}** · "
                f"Fiabilité enregistrée : **{acc_str} %** (baseline toujours UP : {base_str} %)"
            )
            if not selected_pred.test_start_date:
                st.info("Réentraînez le modèle pour afficher la zone de test et les prédictions passées.")
            elif chart_df is not None:
                stats = pipeline.compute_test_stats(chart_df)
                if stats.n_days > 0:
                    hit_str = f"{stats.hit_rate * 100:.1f}".replace(".", ",")
                    recomp_base_str = f"{stats.baseline_up * 100:.1f}".replace(".", ",")
                    st.write(
                        f"**{stats.n_correct} bonnes prédictions sur {stats.n_days} jours de test "
                        f"({hit_str} %)** · toujours UP : {recomp_base_str} %"
                    )
                    if (
                        abs(stats.hit_rate - selected_pred.model_accuracy) > 1e-4
                        or abs(stats.baseline_up - selected_pred.baseline_accuracy) > 1e-4
                    ):
                        st.caption(
                            f"La fiabilité enregistrée à l'entraînement le {trained_str} était de "
                            f"{acc_str} % (baseline {base_str} %) ; les données ont pu être ajustées depuis."
                        )

    show_past = st.checkbox(
        "Afficher les prédictions passées",
        value=True,
        key="show_past_predictions",
    )

    if chart_df is not None:
        fig = charts.build_asset_chart(
            chart_df,
            selected_pred,
            display_ccy=display_ccy,
            show_past_predictions=show_past,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "La flèche indique la tendance prédite sur 5 jours, "
            "pas un prix. Prédiction indicative, sans garantie."
        )
        st.caption(
            "La prédiction est calculée sur le prix en USD. "
            "Les montants sont convertis pour l'affichage (taux indicatif)."
        )
        if "rsi" in chart_df.columns:
            st.caption(
                "RSI : au-dessus de 70, l'actif est souvent considéré comme suracheté ; "
                "en dessous de 30, comme survendu. Indicateur parmi d'autres utilisés par le modèle."
            )
        if show_past and selected_pred is not None and selected_pred.test_start_date:
            st.caption(
                "Performance passée sur des données jamais vues à l'entraînement. "
                "Elle ne garantit pas les résultats futurs."
            )
        if used_fx_fallback:
            st.caption(
                f"Historique du taux de change indisponible pour {display_ccy} : "
                "graphique converti avec le dernier taux connu."
            )

    return selected_sym


def _render_comparison_tab(
    report: pipeline.PipelineReport,
    recommendation: pipeline.Recommendation,
    selected_sym: str,
) -> None:
    """Render the base-100 multi-asset comparison tab (Feature 5)."""
    compare_window = st.radio(
        "Fenêtre de comparaison",
        options=["1 mois", "3 mois", "6 mois"],
        index=1,
        horizontal=True,
        key="compare_window",
    )
    assets = [p.asset for p in report.predictions]
    closes_df, skipped = pipeline.get_comparison_data(assets, period=compare_window)

    if skipped:
        missing_str = ", ".join(a.symbol for a, _ in skipped)
        st.info(f"Actifs ignorés dans la comparaison (données indisponibles) : {missing_str}")

    if closes_df.empty:
        st.warning("Aucune donnée disponible pour comparer les actifs sur cette fenêtre.")
        return

    best_sym = recommendation.best.asset.symbol if recommendation.best is not None else None
    comp_fig = charts.build_comparison_chart(
        closes_df,
        best_symbol=best_sym,
        selected_symbol=selected_sym,
    )
    st.plotly_chart(comp_fig, use_container_width=True)
    st.caption("Performance passée rebasée à 100, indicative.")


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

            # EF14, EF22-EF27: Tabs for detailed chart + RSI + past predictions and base-100 comparison
            tab_chart, tab_compare = st.tabs(
                ["Graphique du prix, RSI et prédictions", "Comparaison des actifs (Base 100)"]
            )
            with tab_chart:
                selected_sym = _render_asset_chart_tab(report, recommendation, display_ccy, fx_rate)
            with tab_compare:
                _render_comparison_tab(report, recommendation, selected_sym)

    render_disclaimer()


if __name__ == "__main__":
    main()
