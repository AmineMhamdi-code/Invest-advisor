"""Streamlit UI (EF1, EF2, EF9, EF13, EF14, EF18, EF19). UI ONLY: no business logic here (ENF3).

All texts shown to the user are in French. See docs/SPEC.md section 9 for the layout and wording.
State (budget, choices, results) lives in st.session_state only (ENF1).
"""
from __future__ import annotations

import streamlit as st

# TODO: import from src.validator, src.finder, src.pipeline (no yfinance / joblib import here!)


def main() -> None:
    """Render the single-page app following docs/SPEC.md section 9."""
    st.set_page_config(page_title="Aide à la décision d'investissement", layout="wide")
    st.title("Aide à la décision d'investissement")
    st.caption("Outil pédagogique, pas un conseil financier")
    raise NotImplementedError("Implemented in BUILD_PLAN phase 6")


if __name__ == "__main__":
    main()
