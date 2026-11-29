# Investment Decision Aid (Génie Logiciel et Données – L2 Informatique)

Educational web app (Streamlit) that:
1. validates a budget in USD (minimum 10 $) and computes fees / net budget / risk level,
2. scans 10 assets (stocks or crypto) with a RandomForest UP/DOWN 1-week classifier,
3. recommends the best opportunity and how many shares/fractions the budget buys.

Trained models are saved in `models/` (joblib + JSON metadata) and reused for up to 7 days.
No database, no authentication. **Educational tool, not financial advice.**

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # unit tests (validator, model_store)
streamlit run app.py
```

## Using this repo with Antigravity
Open the folder as a workspace. Start by reading `AGENTS.md`, then follow `docs/BUILD_PLAN.md`
phase by phase (one prompt per phase). The authoritative spec is `docs/SPEC.md`
(full original PDF: `docs/cahier_des_charges.pdf`).
