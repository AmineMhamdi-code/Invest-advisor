---
trigger: always_on
---
# Project rules (always on)
- Read `AGENTS.md` and `docs/SPEC.md` before writing or changing any code.
- Respect the module boundaries: UI in `app.py`, no business logic there; only `pipeline.py` touches yfinance and `model_store.py`; only `model_store.py` touches `models/`.
- No database, no authentication, no file upload, no paid API.
- Do not weaken or delete existing tests in `tests/`; make the code satisfy them.
- Type hints + docstrings on all public code. Code in English, UI text in French.
- Work phase by phase from `docs/BUILD_PLAN.md`; stop after each phase for review.
- Never claim something works without running `pytest` (or the app) to check.
