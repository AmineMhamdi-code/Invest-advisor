# BUILD PLAN — one phase at a time

Tick `[x]` when a phase is done. After each phase: run `pytest`, summarise, **stop for review**.
Each phase has a prompt you can paste into Antigravity's agent panel. (Or use the `/next-phase` workflow.)

Stubs with full signatures and docstrings already exist in `src/` and `app.py`. Tests for
`validator.py` and `model_store.py` already exist and are the source of truth for their behavior.

---

## [ * ] Phase 0 — Understand the project
**Prompt:**
> Read `AGENTS.md`, `docs/SPEC.md` and `docs/BUILD_PLAN.md`, and look at the stubs in `src/` and `app.py`. Do not write code yet. Summarise in 15 lines: what the app does, the module boundaries, the model lifecycle (RG10–RG12, RG15) and the hard constraints. List any ambiguity or risk you see, then wait for my answer.

## [x] Phase 1 — `src/validator.py`
**Prompt:**
> Implement `src/validator.py` so that `tests/test_validator.py` passes without modifying the tests. Follow the docstrings (EF3, EF4, EF10, RG1–RG5). Run `pytest tests/test_validator.py` and show me the result.

## [x] Phase 2 — `src/model_store.py`
**Prompt:**
> Implement `src/model_store.py` so that `tests/test_model_store.py` passes without modifying the tests. Requirements: atomic writes via temp file in the same folder + `os.replace` (ENF8), symbol validation against path traversal (ENF9), never raise on file problems in `load` (EF17), `save` returns False instead of raising (RG15), no `.tmp` leftovers. Run `pytest` and show me the result.

## [x] Phase 3 — `src/finder.py` check
`finder.py` is already complete. **Prompt:**
> Review `src/finder.py` against EF5 and RG9. Add `tests/test_finder.py` (10 assets per type, unique symbols, crypto fractional / stocks not, ValueError on unknown type). Run `pytest`.

## [x] Phase 4 — `src/pipeline.py` building blocks
**Prompt:**
> In `src/pipeline.py`, implement `fetch_history`, `build_features`, `train`, `predict` following the docstrings (EF6, EF7, EF8, RG6, RG7, ENF4). `fetch_history` is the only function that calls yfinance and must raise `DataUnavailableError` on network errors/empty data (EF12). Then write `tests/test_pipeline.py` that works OFFLINE with a synthetic price DataFrame (random walk, 600 rows) and checks: feature columns/order, no NaN in training features, target has no leakage (last 5 rows dropped), the split is chronological, `train` returns accuracy and baseline in [0, 1], `predict` returns a valid direction and probability. Do not call the network in tests.

## [x] Phase 5 — `src/pipeline.py` lifecycle
**Prompt:**
> Implement `get_or_train`, `run` and `build_recommendation` in `src/pipeline.py` (EF8, EF15, EF16, EF17, EF12; RG8, RG10, RG11, RG12, RG15, RG4, RG5). Reuse a model only if `model_store.is_valid(...)`; otherwise train and save; ALWAYS download recent data and predict on its last row; if `force` and the network fails keep old models; one failing asset must not stop the others. Add offline tests in `tests/test_pipeline.py` by monkeypatching `fetch_history` and using a temp models dir: (1) first run trains & saves, second run reuses (`from_cache=True`, no training call), (2) expired model is retrained, (3) corrupt file is retrained silently, (4) unwritable models dir sets `save_failed=True` but still returns a prediction, (5) an asset with no data is skipped and reported, (6) no UP prediction → `best=None`.

## [x] Phase 6 — `app.py` (Streamlit UI)
**Prompt:**
> Implement `app.py` following `docs/SPEC.md` section 9 exactly (French texts, mockups). The UI must contain NO business logic: call `validator.validate`, `finder.get_assets`, `pipeline.run`, `pipeline.build_recommendation`. Requirements: EF1, EF2, EF9, EF13, EF14 (price + SMA chart for the selected asset), EF18 (training date + "réutilisé"/"entraîné" origin), EF19 ("Réentraîner les modèles" button → `run(force=True)`), progress bar that distinguishes "Chargement du modèle" and "Entraînement du modèle" (ENF2), RG15 discreet warning if a save failed, skipped-assets message (EF12), "aucune opportunité haussière" message (RG8). Keep budget/choices/results in `st.session_state` only. Then run `streamlit run app.py` and check both Stocks and Crypto work.

## [x] Phase 7 — Integration check and spec audit
**Prompt:**
> Run the `/spec-audit` workflow: build the table EF/ENF/RG → status → file/function, fix anything missing or partial, tick the checklist at the end of `docs/SPEC.md`. Then run the app twice for the same asset type and report the time of the 1st analysis vs the 2nd (should be much faster, models reused from `models/`).

## [x] Phase 8 — Polish and report material
**Prompt:**
> Check docstrings and type annotations everywhere (ENF5), make sure `requirements.txt` pins the installed scikit-learn version (ENF6), `models/` is git-ignored, and `README.md` is accurate. Produce `docs/TEST_REPORT.md` with the pytest results and the 1st-vs-2nd analysis timing for the demo.

---

## Tips when the agent drifts
- "You violated AGENTS.md constraint #N. Revert that change and redo it within the rules."
- "Do not modify the tests. Fix the implementation."
- "Stop. Re-read `docs/SPEC.md` rule RGxx and explain how your code satisfies it."
- Keep one conversation/task per phase to avoid context confusion.
