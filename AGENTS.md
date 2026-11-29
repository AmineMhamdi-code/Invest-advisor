# AGENTS.md — Read this first

You are building a **Streamlit investment decision-aid app** for an L2 Computer Science course
("Génie Logiciel et Données"). The full, authoritative requirements are in:

- `docs/SPEC.md` — structured version of the spec (requirement IDs EF/ENF/RG kept as-is)
- `docs/cahier_des_charges.pdf` — original document (diagrams, mockups)
- `docs/BUILD_PLAN.md` — the ordered build phases. **Work one phase at a time.**

If anything conflicts, the order of authority is: `docs/SPEC.md` > this file > your own ideas.
Never silently drop or reinterpret a requirement. If something is ambiguous, ask me.

## Hard constraints (never violate)
1. **No database** (no SQL, no SQLite, no NoSQL) and **no authentication / user accounts**.
2. **Only trained models + metadata are written to disk**, in `models/` (one `SYMBOL.joblib` + one `SYMBOL.json` per asset). Budget, choices and results stay in `st.session_state` (RAM). Price history lives only in the Streamlit cache with a TTL.
3. **Free only**: yfinance (Yahoo Finance) as the sole data source. No paid APIs, no API keys.
4. **Modularity (ENF3)**: one responsibility per module.
   - `app.py` = UI only, **zero business logic**
   - `src/validator.py` = budget validation, fees, quantity
   - `src/finder.py` = fixed list of 10 assets per type
   - `src/pipeline.py` = data download, features, training, prediction, ranking. **The only module that talks to yfinance and to model_store**
   - `src/model_store.py` = **the only module that reads/writes `models/`**
5. **Security (ENF9)**: only `joblib.load` files that the app wrote itself in `models/`. Never add a file-upload feature. Validate the symbol (no path traversal) before building any path.
6. **Atomic writes (ENF8)**: write to a temp file in the same folder, then `os.replace`. A crash must never leave a half-written model.
7. **Reproducibility (ENF4)**: `random_state=42` on the RandomForest.
8. **Chronological split (RG7)**: 80 % oldest / 20 % most recent. Never shuffle, never `train_test_split(shuffle=True)`.
9. **No data leakage**: the target uses `shift(-5)`; the last 5 rows have no target and are excluded from training; the last feature row is used only for prediction.
10. The app must **never crash for the user**: network errors, empty data, corrupt model files, unwritable `models/` all end in a clear French message or a silent retrain (EF12, EF17, RG15).

## Code conventions
- Python ≥ 3.10, type annotations everywhere, docstrings on every public function/class (ENF5).
- Use `@dataclass` for data exchanged between modules (see the stubs in `src/`).
- Identifiers, comments, docstrings in **English**. User-facing text in the UI in **French** (as in the mockups).
- No wildcard imports, no global mutable state outside `st.session_state` / `st.cache_data`.
- Keep functions small and pure where possible; side effects (network, disk) isolated in `pipeline.py` / `model_store.py`.
- Tunable values are named module-level constants (`MIN_BUDGET_USD`, `MODEL_MAX_AGE_DAYS`, ...), never magic numbers.
- Tests with `pytest` in `tests/`. Tests for `validator.py` and `model_store.py` already exist and define the expected behavior: **make them pass, do not weaken or delete them.**

## Allowed small deviations from the spec's class diagram
The stubs already include these additive tweaks; keep them:
- `AssetPrediction.save_failed: bool = False` (to show the RG15 warning).
- `pipeline.run()` returns a `PipelineReport` (predictions + skipped assets with reasons + counts reused/trained) instead of a bare list, so the UI can show "8 réutilisés, 2 entraînés" and the skipped assets (EF12).
- `Recommendation` and `build_recommendation()` live in `pipeline.py`.
- Internal asset type values are `"stocks"` and `"crypto"` (UI labels: "Actions" / "Cryptomonnaies").

## Definition of done
- `pytest` is green.
- `streamlit run app.py` works end to end for Stocks and Crypto.
- 2nd run of the same analysis is clearly faster than the 1st (models loaded from disk), and the UI shows reused vs newly trained.
- Every EF / ENF / RG in `docs/SPEC.md` is covered (see the checklist at the end of that file).

## Workflow
Follow `docs/BUILD_PLAN.md`. After each phase: run the tests, summarise what you did, and stop for my review before the next phase.
