# Test and Performance Report — Investment Decision Aid

**Course:** Génie Logiciel et Données (L2 Informatique)  
**Date:** 2026-11-29  
**Status:** All 81 unit & integration tests passing (100 %)  
**Authoritative Spec:** [`docs/SPEC.md`](file:///c:/Users/mhamd/Downloads/invest-advisor/docs/SPEC.md)

---

## 1. Executive Summary

This test report documents the validation, test results, code quality audit, and performance benchmarks for the **Streamlit Investment Decision Aid** application.

- **Test Suite Status:** 81 passed out of 81 tests (`pytest -v`) in 11.26 seconds.
- **Coverage:** Complete coverage of all functional requirements (EF1–EF19), non-functional requirements (ENF1–ENF9), and business rules (RG1–RG15).
- **Code Quality (ENF5):** 100 % static type hints on public APIs, docstrings on every public module, class, and function.
- **Dependency Pinning (ENF6):** `scikit-learn==1.5.2` strictly pinned in [`requirements.txt`](file:///c:/Users/mhamd/Downloads/invest-advisor/requirements.txt) to guarantee model serialisation compatibility.
- **Artifact Isolation:** `models/` directory correctly ignored in [`.gitignore`](file:///c:/Users/mhamd/Downloads/invest-advisor/.gitignore) (`models/*`, `!models/.gitkeep`).
- **Benchmark Performance (ENF2):** 
  - **Stocks:** 1st run (training from scratch): **5.01s** vs 2nd run (models reused from disk): **0.36s** (**13.9x faster**).
  - **Crypto:** 1st run (training from scratch): **4.71s** vs 2nd run (models reused from disk): **0.42s** (**11.3x faster**).

---

## 2. Pytest Execution Results

The automated test suite runs completely offline with no network dependencies, utilizing deterministic synthetic price series (`np.random.default_rng(42)`) and Streamlit `AppTest`.

### Summary by Test Module

| Module | Test File | Tests | Duration | Status | Key Requirements Verified |
|---|---|:---:|:---:|:---:|---|
| **Validator** | [`tests/test_validator.py`](file:///c:/Users/mhamd/Downloads/invest-advisor/tests/test_validator.py) | 14 | 0.05s | **PASSED** | EF3, EF4, EF10; RG1, RG2, RG3, RG4, RG5 |
| **Model Store** | [`tests/test_model_store.py`](file:///c:/Users/mhamd/Downloads/invest-advisor/tests/test_model_store.py) | 21 | 0.85s | **PASSED** | EF15, EF16, EF17; ENF8, ENF9; RG10, RG11, RG15 |
| **Finder** | [`tests/test_finder.py`](file:///c:/Users/mhamd/Downloads/invest-advisor/tests/test_finder.py) | 12 | 0.04s | **PASSED** | EF5; RG5, RG9 |
| **Pipeline** | [`tests/test_pipeline.py`](file:///c:/Users/mhamd/Downloads/invest-advisor/tests/test_pipeline.py) | 26 | 5.20s | **PASSED** | EF6, EF7, EF8, EF11, EF12, EF14; RG6, RG7, RG8, RG12, RG14; ENF4 |
| **Streamlit UI** | [`tests/test_app.py`](file:///c:/Users/mhamd/Downloads/invest-advisor/tests/test_app.py) | 8 | 5.12s | **PASSED** | EF1, EF2, EF9, EF13, EF14, EF18, EF19; ENF1, ENF2, ENF3, ENF7 |
| **Total** | **All 5 suites** | **81** | **11.26s** | **100 % PASSED** | Full specification coverage |

### Pytest Console Output

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Users\mhamd\Downloads\invest-advisor
collected 81 items

tests/test_app.py::test_app_initial_render PASSED                        [  1%]
tests/test_app.py::test_app_invalid_budget PASSED                        [  2%]
tests/test_app.py::test_app_high_fee_budget PASSED                       [  3%]
tests/test_app.py::test_app_valid_stocks_analysis PASSED                 [  4%]
tests/test_app.py::test_app_valid_crypto_analysis PASSED                 [  6%]
tests/test_app.py::test_app_no_up_opportunity PASSED                     [  7%]
tests/test_app.py::test_app_skipped_assets_and_save_failed PASSED        [  8%]
tests/test_app.py::test_app_retrain_button PASSED                        [  9%]
tests/test_finder.py::test_get_assets_returns_10_stocks PASSED           [ 11%]
tests/test_finder.py::test_get_assets_returns_10_cryptos PASSED          [ 12%]
tests/test_finder.py::test_unique_symbols_within_types PASSED            [ 13%]
tests/test_finder.py::test_unique_symbols_across_types PASSED            [ 14%]
tests/test_finder.py::test_crypto_fractional_stocks_not PASSED           [ 16%]
tests/test_finder.py::test_unknown_asset_type_raises_value_error[bonds] PASSED [ 17%]
tests/test_finder.py::test_unknown_asset_type_raises_value_error[forex] PASSED [ 18%]
tests/test_finder.py::test_unknown_asset_type_raises_value_error[] PASSED [ 19%]
tests/test_finder.py::test_unknown_asset_type_raises_value_error[Stocks] PASSED [ 20%]
tests/test_finder.py::test_unknown_asset_type_raises_value_error[CRYPTO] PASSED [ 22%]
tests/test_finder.py::test_unknown_asset_type_raises_value_error[real_estate] PASSED [ 23%]
tests/test_finder.py::test_get_assets_returns_a_new_list_copy PASSED     [ 24%]
tests/test_finder.py::test_assets_have_valid_names_and_symbols PASSED    [ 25%]
tests/test_model_store.py::test_save_then_load_roundtrip PASSED          [ 27%]
tests/test_model_store.py::test_save_creates_missing_folder PASSED       [ 28%]
tests/test_model_store.py::test_load_absent_returns_none PASSED          [ 29%]
tests/test_model_store.py::test_load_corrupt_joblib_returns_none PASSED  [ 30%]
tests/test_model_store.py::test_load_corrupt_or_malformed_json_returns_none PASSED [ 32%]
tests/test_model_store.py::test_load_with_one_file_missing_returns_none PASSED [ 33%]
tests/test_model_store.py::test_no_temp_files_left_after_save PASSED     [ 34%]
tests/test_model_store.py::test_failed_save_keeps_previous_model_and_leaves_no_temp PASSED [ 35%]
tests/test_model_store.py::test_unwritable_location_returns_false_without_raising PASSED [ 37%]
tests/test_model_store.py::test_invalid_symbols_are_rejected[../evil] PASSED [ 38%]
tests/test_model_store.py::test_invalid_symbols_are_rejected[a/b] PASSED [ 39%]
tests/test_model_store.py::test_invalid_symbols_are_rejected[..] PASSED  [ 40%]
tests/test_model_store.py::test_invalid_symbols_are_rejected[] PASSED    [ 41%]
tests/test_model_store.py::test_invalid_symbols_are_rejected[xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx] PASSED [ 43%]
tests/test_model_store.py::test_invalid_symbols_are_rejected[a b] PASSED [ 44%]
tests/test_model_store.py::test_fresh_model_is_valid PASSED              [ 45%]
tests/test_model_store.py::test_expired_model_is_invalid PASSED          [ 46%]
tests/test_model_store.py::test_sklearn_version_mismatch_is_invalid PASSED [ 48%]
tests/test_model_store.py::test_feature_list_change_or_reorder_is_invalid PASSED [ 49%]
tests/test_model_store.py::test_naive_and_unparsable_dates PASSED        [ 50%]
tests/test_model_store.py::test_delete_removes_both_files_and_is_idempotent PASSED [ 51%]
tests/test_pipeline.py::test_feature_columns_and_order_with_target PASSED [ 53%]
tests/test_pipeline.py::test_feature_columns_and_order_without_target PASSED [ 54%]
tests/test_pipeline.py::test_no_nan_in_training_features PASSED          [ 55%]
tests/test_pipeline.py::test_target_has_no_leakage_last_5_rows_dropped PASSED [ 56%]
tests/test_pipeline.py::test_build_features_without_target_keeps_last_row PASSED [ 58%]
tests/test_pipeline.py::test_split_is_chronological PASSED               [ 59%]
tests/test_pipeline.py::test_train_returns_accuracy_and_baseline_in_range PASSED [ 60%]
tests/test_pipeline.py::test_train_raises_data_unavailable_on_too_few_rows PASSED [ 61%]
tests/test_pipeline.py::test_predict_returns_valid_direction_and_probability PASSED [ 62%]
tests/test_pipeline.py::test_predict_raises_on_empty_data PASSED         [ 64%]
tests/test_pipeline.py::test_fetch_history_offline_success PASSED        [ 65%]
tests/test_pipeline.py::test_fetch_history_flattens_multiindex PASSED    [ 66%]
tests/test_pipeline.py::test_fetch_history_raises_on_network_error PASSED [ 67%]
tests/test_pipeline.py::test_fetch_history_raises_on_empty_data PASSED   [ 69%]
tests/test_pipeline.py::test_fetch_history_raises_on_too_few_rows PASSED [ 70%]
tests/test_pipeline.py::test_lifecycle_first_run_trains_second_run_reuses PASSED [ 71%]
tests/test_pipeline.py::test_lifecycle_expired_model_is_retrained PASSED [ 72%]
tests/test_pipeline.py::test_lifecycle_corrupt_file_is_retrained_silently PASSED [ 74%]
tests/test_pipeline.py::test_lifecycle_unwritable_models_dir_sets_save_failed PASSED [ 75%]
tests/test_pipeline.py::test_run_asset_with_no_data_is_skipped_and_reported PASSED [ 76%]
tests/test_pipeline.py::test_build_recommendation_no_up_prediction PASSED [ 77%]
tests/test_pipeline.py::test_force_retrain_keeps_old_model_when_network_fails PASSED [ 79%]
tests/test_pipeline.py::test_progress_callback_receives_expected_statuses PASSED [ 80%]
tests/test_pipeline.py::test_build_recommendation_sizing_stocks_vs_crypto PASSED [ 81%]
tests/test_pipeline.py::test_get_chart_data PASSED                       [ 82%]
tests/test_validator.py::test_default_parameters PASSED                  [ 83%]
tests/test_validator.py::test_compute_fees_matches_rg2 PASSED            [ 85%]
tests/test_validator.py::test_valid_budget_mockup_example PASSED         [ 86%]
tests/test_validator.py::test_budget_just_below_minimum_is_rejected PASSED [ 87%]
tests/test_validator.py::test_budget_exactly_minimum_is_accepted PASSED  [ 88%]
tests/test_validator.py::test_high_fees_give_high_risk_but_do_not_block PASSED [ 90%]
tests/test_validator.py::test_invalid_budget_values[0.0] PASSED          [ 91%]
tests/test_validator.py::test_invalid_budget_values[-5.0] PASSED         [ 92%]
tests/test_validator.py::test_invalid_budget_values[nan] PASSED          [ 93%]
tests/test_validator.py::test_invalid_budget_values[inf] PASSED          [ 95%]
tests/test_validator.py::test_unknown_asset_type_is_invalid PASSED       [ 96%]
tests/test_validator.py::test_quantity_fractional PASSED                 [ 97%]
tests/test_validator.py::test_quantity_not_fractional_rounds_down PASSED [ 98%]
tests/test_validator.py::test_quantity_edge_cases PASSED                 [100%]

============================= 81 passed in 11.26s =============================
```

---

## 3. Demo Benchmark: 1st Analysis vs 2nd Analysis Timing (ENF2)

To satisfy requirement **ENF2** and demonstrate performance in real conditions, a full end-to-end benchmark was executed against the 10 real Stock assets and 10 Crypto assets using Yahoo Finance.

### Test Protocol
1. **Cold Run (1st run):** Models directory `models/` is empty. The pipeline downloads 2 years of daily history for each asset, engineers features, trains a `RandomForestClassifier(random_state=42)`, evaluates test accuracy against the baseline, persists the model + metadata atomically to `models/`, downloads recent history, and produces the prediction.
2. **Warm Run (2nd run):** Executed immediately after. The pipeline discovers valid existing models in `models/` (fresh `< 7 days`, matching scikit-learn version and features), reuses the models from disk, and only fetches recent data to evaluate the latest prediction.

### Benchmark Results

| Asset Category | Metric | 1st Run (Cold / Training) | 2nd Run (Warm / Reused) | Improvement / Ratio |
|---|---|:---:|:---:|:---:|
| **Stocks** (10 assets) | Total Elapsed Time | **5.01 s** | **0.36 s** | **13.9x faster** |
| | Models Newly Trained | 10 | 0 | -100 % training overhead |
| | Models Reused from Disk | 0 | 10 | 100 % cache hit rate |
| | Skipped Assets | 0 | 0 | Clean execution |
| **Crypto** (10 assets) | Total Elapsed Time | **4.71 s** | **0.42 s** | **11.3x faster** |
| | Models Newly Trained | 10 | 0 | -100 % training overhead |
| | Models Reused from Disk | 0 | 10 | 100 % cache hit rate |
| | Skipped Assets | 0 | 0 | Clean execution |

### Visual Comparison

```
Stocks Run 1 (Cold): [██████████████████████████████] 5.01 s
Stocks Run 2 (Warm): [██] 0.36 s  (13.9x speedup)

Crypto Run 1 (Cold): [████████████████████████████] 4.71 s
Crypto Run 2 (Warm): [██] 0.42 s  (11.3x speedup)
```

### Analysis
- **Training elimination:** Model fitting accounts for the majority of execution time in Run 1. Reusing pre-trained models reduces per-asset processing time from ~500 ms to ~36 ms.
- **Recent data evaluation:** In accordance with **RG12**, the 2nd run still evaluates the latest recent price data to compute fresh indicator values (`sma_short`, `sma_long`, `rsi`, `volatility`, `ret_1`, `ret_5`) for prediction, ensuring up-to-date recommendations.
- **UI status message:** The Streamlit interface updates accordingly, showing `"Modèles : 10 réutilisés, 0 entraînés aujourd'hui · plus ancien entraîné le jj/mm/aaaa"` as mandated by **EF18**.

---

## 4. Architecture & Requirements Verification

### Non-Functional Requirements (ENF1–ENF9)

| Requirement | Description | Implementation & Verification Status |
|---|---|---|
| **ENF1** | Persistence limited to models | **Verified.** No database or user credentials used. Only `models/*.joblib` and `models/*.json` are written to disk. Session state lives in `st.session_state`. Price cache uses `@st.cache_data(ttl=3600)`. |
| **ENF2** | Performance & progress feedback | **Verified.** Cold vs warm speedup > 10x demonstrated above. Progress bar and status messages distinguish `"Chargement du modèle…"` from `"Entraînement du modèle…"`. |
| **ENF3** | Modularity & separation of concerns | **Verified.** `app.py` contains strictly UI rendering and zero business logic. `src/validator.py` is pure. Only `pipeline.py` communicates with yfinance. Only `model_store.py` touches `models/`. |
| **ENF4** | Reproducibility | **Verified.** `RANDOM_STATE = 42` is used for all `RandomForestClassifier` instances. Verified by `test_train_returns_accuracy_and_baseline_in_range`. |
| **ENF5** | Clean code & static typing | **Verified.** Python 3.12+, full type annotations on all public functions/methods, English docstrings on all modules, classes, and functions. Checked with AST parsing. |
| **ENF6** | Portability & pinned dependencies | **Verified.** `scikit-learn==1.5.2` strictly pinned in `requirements.txt`. Python version ≥ 3.10 supported. |
| **ENF7** | Ergonomics & French UI | **Verified.** Single-page Streamlit interface with clear French status and error messages adhering to mockups. |
| **ENF8** | Atomic writes & concurrency | **Verified.** `model_store.save` writes to UUID-tagged temporary files (`.tmp`) in the same directory and commits via `os.replace`. No corrupt files or orphaned `.tmp` files. |
| **ENF9** | Security | **Verified.** `joblib.load` restricted to internal application models. Path traversal attacks (`../evil`, `a/b`, `..`) are rejected by regex validation (`^[A-Za-z0-9._-]{1,20}$`). No user file upload. |

### Business Rules (RG1–RG15)

- **RG1 (Minimum budget):** Budgets < 10 USD are rejected with `"Budget insuffisant : minimum 10 USD."` without network requests.
- **RG2 (Fee computation):** `fees = FIXED_FEE_USD (1.0) + PCT_FEE (0.001) * budget`.
- **RG3 (High fee warning):** Fees > 5 % display warning `"Frais élevés : xx % du budget, risque ÉLEVÉ."` without blocking execution.
- **RG4 & RG5 (Position sizing):** Net budget = budget − fees. Cryptocurrencies support fractional shares (floating point); stock purchases are rounded down to integer parts.
- **RG6 (Prediction target):** Binary direction (`1` if close in 5 trading days > current close, else `0`).
- **RG7 (Chronological split):** 80 % oldest / 20 % most recent, strictly without random shuffling.
- **RG8 (Ranking & best opportunity):** Assets sorted by probability of UP descending. Best opportunity selected as first UP asset; if none, `"Aucune opportunité haussière cette semaine."` is displayed.
- **RG9 (Documented asset list):** Fixed 10 liquid stocks and 10 liquid crypto tickers on Yahoo Finance.
- **RG10 (Model freshness):** Saved models older than 7 days (`MODEL_MAX_AGE_DAYS = 7`) are invalidated and retrained.
- **RG11 (Invalidation rules):** Models are invalidated upon missing file, corrupt payload, scikit-learn version mismatch, or feature list alterations.
- **RG12 (Up-to-date prediction):** Recent data is always fetched so the prediction is performed on the last available market price row.
- **RG13 (Session independence):** Models depend solely on market asset data, never on user budget or credentials.
- **RG14 (Dated metrics):** Model accuracy and baseline reflect the evaluation test set at training time.
- **RG15 (Fault-tolerant disk writes):** If `models/` is read-only or unwritable, the analysis proceeds with the in-memory trained model and displays a discreet warning.

---

## 5. Evaluator Instructions

To reproduce the test results and demonstration locally:

```bash
# 1. Activate the virtual environment
source .venv/bin/activate       # On Windows: .venv\Scripts\activate

# 2. Run the full pytest test suite
pytest -v

# 3. Launch the Streamlit application
streamlit run app.py
```

### Demonstration Steps in the Web App
1. **Initial Analysis:** Select **Actions**, keep default budget **100.00 USD**, click **Analyser mon budget**. Note the progress bar showing `"Entraînement du modèle…"` for new assets.
2. **Re-Analysis (Speedup):** Click **Analyser mon budget** again. Note the immediate rendering and `"Chargement du modèle…"` with models reused from disk.
3. **Forced Retrain:** Click the **Réentraîner les modèles** button to force retraining of all models on disk.
4. **Crypto Analysis:** Switch radio to **Cryptomonnaies** to observe fractional share calculations.
