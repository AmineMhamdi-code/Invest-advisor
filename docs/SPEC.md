# SPEC — Investment Decision Aid (structured from the cahier des charges v1.0, 18 Oct 2026)

Stack: Python ≥ 3.10 · Streamlit · yfinance · Pandas · scikit-learn · joblib.
Author: Mhamdi Amine. Context: L2 Informatique mini-project, "Génie Logiciel et Données".

## 1. Goals
- O1 Validate that a budget (USD) is usable, measuring the impact of fees.
- O2 Among 10 assets (stocks OR crypto), find the one with the most favorable predicted trend for next week.
- O3 Say how many shares/fractions the budget buys.
- O4 Demonstrate a modular architecture, no database, no authentication.
- O5 Do NOT retrain every session: save models on disk and reuse them while valid (saves CPU/time/network).

## 2. Scope
| In | Out |
|---|---|
| Streamlit web UI, open access | Any database (SQL/NoSQL) |
| Budget validation + fee calculation | Sign-up, login, user management |
| yfinance history download | Real orders, broker connection |
| Technical indicators + UP/DOWN classification | Personalised financial advice |
| Session data kept in RAM only | Persisting user data (budget, choices, results) |
| Saving trained models + metadata on disk (one file pair per asset, shared by all sessions) | |
| Reusing valid models across sessions | |

Actors: anonymous user · Yahoo Finance (yfinance, external) · filesystem folder `models/` (not a database, holds no user data).

## 3. Functional requirements
| ID | Requirement | Priority | Module |
|---|---|---|---|
| EF1 | Choose asset type: Stocks or Crypto | Mandatory | app.py |
| EF2 | Enter a budget in USD | Mandatory | app.py |
| EF3 | Reject any budget below the 10 $ minimum | Mandatory | validator.py |
| EF4 | Compute fees, fee share of budget, net budget, and a risk level | Mandatory | validator.py |
| EF5 | Provide the list of 10 assets of the chosen type | Mandatory | finder.py |
| EF6 | Download history per asset: 2 years for training, recent period for prediction (RG12) | Mandatory | pipeline.py |
| EF7 | Compute indicators SMA, RSI, volatility | Mandatory | pipeline.py |
| EF8 | If no valid model exists for the asset, train a RandomForestClassifier; predict UP/DOWN at one week | Mandatory | pipeline.py |
| EF9 | Show the ranking of assets and the best opportunity | Mandatory | app.py |
| EF10 | Compute the number of shares/fractions purchasable | Mandatory | validator.py |
| EF11 | Show model reliability (accuracy vs baseline) | Desirable | pipeline.py |
| EF12 | Handle network errors and empty data with a clear message | Mandatory | finder.py, pipeline.py |
| EF13 | Show a disclaimer: educational tool, not financial advice | Mandatory | app.py |
| EF14 | Chart of price and moving averages | Optional | app.py |
| EF15 | Save each trained model and its metadata on disk | Mandatory | model_store.py |
| EF16 | Reuse a saved model if valid (RG10, RG11) without retraining | Mandatory | pipeline.py, model_store.py |
| EF17 | Detect missing / corrupt / incompatible file and retrain automatically, no visible error | Mandatory | model_store.py |
| EF18 | Show each model's training date and origin (reused or newly trained) | Desirable | app.py |
| EF19 | "Réentraîner les modèles" button forcing retraining | Optional | app.py |
| EF20 | Choose display currency from a fixed list (USD, EUR, GBP, CHF, CAD, JPY) | Desirable | app.py, currency.py |
| EF21 | Enter budget in the chosen currency and convert to USD before validation | Desirable | app.py, currency.py |
| EF22 | Display amounts, ranking prices, and chart in the chosen currency without retraining | Desirable | app.py, currency.py, pipeline.py |
| EF23 | RSI panel under the price chart (shared x-axis, 30/70 thresholds, overbought/oversold shading) | Optional | charts.py, pipeline.py, app.py |
| EF24 | Test-period shading on the price chart (`Période de test`) with training date and stored accuracy vs baseline | Desirable | charts.py, pipeline.py, app.py |
| EF25 | Toggleable past-prediction markers vs reality over the test period with recomputed hit rate | Desirable | charts.py, pipeline.py, app.py |
| EF26 | Horizontal probability gauge (`prob_up` 0–100 %, 50 % mark, plain-language signal strength label) | Desirable | charts.py, app.py |
| EF27 | Multi-asset base-100 comparison tab with window selector (1 / 3 / 6 months), highlighting best/selected assets | Optional | charts.py, pipeline.py, app.py |

## 4. Non-functional requirements
- **ENF1 Persistence limited to models**: no DB, no account, no user data. Only models + metadata written to `models/`. Budget/choice/results in `st.session_state`; price histories in a Streamlit cache with limited TTL.
- **ENF2 Performance**: only the first computation per asset (or first after expiry) is slow. Later sessions, even after closing the app, load models from disk and are much faster. A progress indicator distinguishes "chargement" (loading) from "entraînement" (training).
- **ENF3 Modularity**: one responsibility per module; UI has no business logic; model read/write isolated in `model_store.py`.
- **ENF4 Reproducibility**: fixed `random_state` (42).
- **ENF5 Code quality**: docstrings, type annotations, unit tests on `validator.py` and `model_store.py`.
- **ENF6 Portability**: Python ≥ 3.10; dependencies (incl. joblib) in `requirements.txt` with scikit-learn version pinned.
- **ENF7 Ergonomics**: single-page flow, understandable error messages.
- **ENF8 Integrity & concurrency**: atomic write (temp file then rename) so an interrupted session or two simultaneous sessions never leave a half-written file.
- **ENF9 Security**: only load files the app itself produced in `models/`. No user file upload (joblib/pickle deserialisation can execute code).

Technical constraint: yfinance is a free unofficial API; availability is not guaranteed.
Hosting constraint: persistence assumes a disk surviving restarts. On ephemeral filesystems the app must still work by retraining (no blocking error).

## 5. Business rules
- **RG1** Budget < 10 $ → validation fails and **no data is downloaded**.
- **RG2** fees = fixed fee + percentage of budget. Defaults (working assumption): `FIXED_FEE_USD = 1.0` and `PCT_FEE = 0.001` (0.1 %), editable constants in `validator.py`.
- **RG3** If fees exceed a share threshold of the budget (assumption: 5 %), risk level = "élevé" and a warning is shown, **without blocking** the analysis.
- **RG4** net budget = budget − fees; quantity = net budget / last closing price.
- **RG5** Crypto is fractional. For stocks, a `fractional` parameter decides whether to round down to an integer.
- **RG6** Target = UP (1) if the close 5 days later > today's close, else DOWN (0).
- **RG7** Train/test split is chronological: 80 % oldest, 20 % most recent. Never random.
- **RG8** Assets ranked by probability of UP (descending). Best opportunity = first asset predicted UP. If none is predicted UP, the app says so.
- **RG9** The list of 10 assets per type is fixed and documented (yfinance gives no market ranking).
- **RG10 Freshness**: a saved model is reusable if younger than 7 days (`MODEL_MAX_AGE_DAYS = 7` in `pipeline.py`). Older → retrain and replace.
- **RG11 Invalidation**: retrain if the file is missing or unreadable, the scikit-learn version changed, the feature list changed, or retraining is forced (EF19).
- **RG12 Up-to-date prediction**: even with a reused model, the prediction uses the last feature row built from recent data (downloaded or cached) so it reflects the latest price. Only training is skipped, not the download of recent data.
- **RG13 No user data**: a model depends only on the asset, never on budget or user → shareable across sessions.
- **RG14 Dated metrics**: stored accuracy and baseline are those measured at training time on its test set; displayed with the training date.
- **RG15 Save failure**: if `models/` is not writable, the analysis continues with the in-memory model and a discreet warning is shown.
- **RG16 USD-only ML & validation**: models, features, targets, predictions, the 10 USD minimum, and fixed fees are always computed in USD; changing currency never retrains models or re-downloads asset histories.
- **RG17 FX rate sourcing & fallback**: FX rates (`USD<CCY>=X`) are fetched only via yfinance in `pipeline.py` and cached with `st.cache_data` (TTL = 1 hour). If a rate is unavailable, show a clear French message and fall back to USD without crashing.
- **RG18 Display-only conversion**: currency selection lives only in `st.session_state`; conversions are applied strictly at input/display time and are never written to disk.
- **RG19 Out-of-sample markers only**: past-prediction markers and hit-rate stats are computed strictly on out-of-sample rows (`date >= test_start_date` with a known target, excluding the last 5 days and all training rows). Legacy models without `test_start_date` remain valid (RG11) and show a hint inviting the user to retrain.

## 6. Architecture
```
Utilisateur → app.py (Streamlit)
app.py → validator.py, finder.py, currency.py, charts.py, pipeline.py
pipeline.py → yfinance (external)   and   → model_store.py → models/ (disk)
RAM: st.session_state + Streamlit data cache
```
Only `pipeline.py` talks to the external API and to `model_store.py`; only `model_store.py` reads/writes `models/`.

### Main sequence (per analysis)
1. app: asset type + budget → `validator.validate(UserInput)` → `ValidationResult` (stop if invalid, RG1).
2. app: `finder.get_assets(type)` → 10 `Asset`.
3. app: `pipeline.run(assets)`; for each symbol (loop):
   - `model_store.load(symbol)` → `(model, meta)` or `None`
   - if None / expired / invalid (RG10, RG11): download 2 years → build features → train → `model_store.save(...)`
   - else: reuse
   - download recent data (RG12) → features → predict on last row → `AssetPrediction`
   - asset with no data → skipped and reported (EF12)
4. app: ranking + `build_recommendation` + `validator.compute_quantity(...)` → dashboard.

### Use-case alternatives
- Valid budget: ≥ 10 $, show fees and net budget. Invalid: refusal + message. High fees: warning.
- Run analysis: model absent/expired/corrupt/incompatible → train then save. Asset without data → ignored and reported. No usable asset → error message. Save impossible → continue with warning (RG15).
- Recommendation: best asset, direction, probability, purchasable quantity, model training date. If no UP → "aucune opportunité haussière".
- Retrain models: all models in the list retrained and replaced. If network fails → old models kept.

## 7. Data model
Dataclasses (session lifetime): `UserInput(asset_type, budget_usd)`, `ValidationResult(is_valid, fees_usd, fees_pct, net_budget, risk_level, message)`, `Asset(symbol, name, asset_type, fractional)`, `AssetPrediction(asset, direction, prob_up, last_price, model_accuracy, baseline_accuracy, trained_at, from_cache, save_failed, test_start_date, data_end_date, model)`, `TestPeriodStats(n_days, n_correct, hit_rate, baseline_up)`, `Recommendation(best, quantity, amount_invested, ranking)`.
DataFrames: `PriceHistory` (date, open, high, low, close, volume — cached with TTL), `FeatureTable` (sma_short, sma_long, rsi, volatility, ret_1, ret_5, target — computed on the fly).
Persistent: `TrainedModel` = `models/SYMBOL.joblib` (sklearn model) + `models/SYMBOL.json` (metadata), e.g.:
```json
{
  "symbol": "AAPL",
  "trained_at": "2026-11-29T10:00:00",
  "data_end_date": "2026-11-28",
  "sklearn_version": "1.x.y",
  "features": ["sma_short", "sma_long", "rsi", "volatility", "ret_1", "ret_5"],
  "accuracy": 0.54,
  "baseline": 0.52,
  "random_state": 42,
  "test_start_date": "2025-11-28"
}
```

## 8. ML pipeline
| Element | Choice |
|---|---|
| Features | short & long SMA, RSI, volatility (rolling std of returns), recent returns (`ret_1`, `ret_5`) |
| Target | 1 if close(t+5) > close(t) else 0 (`shift(-5)`) |
| Split | Chronological 80/20, no shuffling |
| Model | `RandomForestClassifier(random_state=42)` |
| Evaluation | Test accuracy compared to baseline "always UP" (= share of 1s in the test set); saved in metadata |
| Lifecycle | Train if model absent, expired or invalid; otherwise load from `models/` |
| Saving | `joblib.dump` to a temp file, then atomic rename |
| Prediction | Last available feature row (recent data) → direction + probability of UP |

Notes:
- The last 5 rows have no target: excluded from training; the last feature row is used only for prediction.
- Features must be computed with the **same code and in the same order** at training and prediction. The list is stored in metadata and checked at load (RG11).
- Recommended implementation detail (not in the PDF, keeps the model scale-free): define `sma_short = close / SMA(10) - 1` and `sma_long = close / SMA(50) - 1` (ratios to price) rather than raw price levels; RSI period 14; volatility = rolling std of daily returns over 10 days. Use a recent-data period long enough to compute the 50-day SMA (≈ `"6mo"`).

## 9. UI (French text), single page
1. Title "Aide à la décision d'investissement" + caption "Outil pédagogique, pas un conseil financier".
2. Radio: Actions / Cryptomonnaies. Number input "Budget (CCY)" (default 100.00; 0 decimals for JPY, 2 for others) alongside a currency selectbox "Devise" (`USD`, `EUR`, `GBP`, `CHF`, `CAD`, `JPY`, default `USD`). When non-USD is active, show a caption with the equivalent 10 USD minimum and indicative rate. Button "Analyser mon budget".
3. Validation result box (converted to chosen currency):
   - OK (success): "Budget valide" · "Frais estimés : 1,10 USD (1,1 % du budget)" · "Budget net : 98,90 USD" · "Risque : FAIBLE"
   - Insufficient (error): "Budget insuffisant : minimum 10 USD." (or `"Budget insuffisant : minimum 10 USD (≈ 9,20 EUR)."` for non-USD).
   - High fees (warning): "Frais élevés : 12 % du budget, risque ÉLEVÉ." (analysis continues)
   - FX rate failure (warning): clear French message and automatic fallback to USD.
4. Progress indicator during analysis, distinguishing "Chargement du modèle…" vs "Entraînement du modèle…" per asset.
5. Results dashboard (all monetary amounts shown in the chosen currency):
   - "MEILLEURE OPPORTUNITÉ : SYMBOLE — Tendance : UP — Probabilité de hausse : xx % — Prix : xxx CCY"
   - "Vous pouvez acheter : x,xxxx parts (montant : xx CCY)"
   - "Modèles : 8 réutilisés, 2 entraînés aujourd'hui · plus ancien entraîné le jj/mm/aaaa"
   - Table "Classement des 10 actifs": # | Symbole | Nom | Prix | Tendance | Prob. hausse | Fiabilité modèle (accuracy, vs baseline) | Entraîné le
   - Button "Réentraîner les modèles"
   - Two tabs (`st.tabs`) inside the same page (changing asset, window, or toggles never retrains or re-runs analysis):
     - **Tab 1 ("Graphique du prix, RSI et prédictions")**:
       - Asset selector, horizontal probability gauge (`EF26`) with 50 % mark and signal strength label (`"Signal faible (proche du hasard)"` vs `"Signal plus marqué"`), training date and stored accuracy vs baseline (`RG14`), out-of-sample hit-rate summary (`"X bonnes prédictions sur N jours de test (Y %) · toujours UP : Z %"`), and checkbox `"Afficher les prédictions passées"` (`EF25`). Legacy models without `test_start_date` display `"Réentraînez le modèle pour afficher la zone de test et les prédictions passées."`.
       - Synchronised Plotly figure (`EF14`, `EF22`, `EF23`, `EF24`, `EF25`):
         - Price + SMA 10 + SMA 50 converted to the chosen currency, shaded `"Période de test"` zone (`[test_start_date, data_end_date]`) with hover explanation, toggleable green/red out-of-sample markers (strictly `date >= test_start_date` with known target, `RG19`), latest ▲/▼ marker and 5-day horizon band (`"Horizon 5j · UP/DOWN"`, no invented future price line).
         - Shared x-axis RSI(14) panel below with horizontal lines at 30 and 70 and overbought/oversold shading.
         - Captions: prediction horizon, USD-calculation/conversion note, RSI explanation, and past-performance disclaimer.
     - **Tab 2 ("Comparaison des actifs (Base 100)")** (`EF27`):
       - Window selector (`1 mois` / `3 mois` / `6 mois`), base-100 lines for all available assets highlighting the best opportunity and currently selected asset, missing assets listed in a notice, and caption `"Performance passée rebasée à 100, indicative."`.
   - Footer disclaimer: "Avertissement : prédictions indicatives, sans garantie." and the section-7 paragraph below.
6. If no asset is UP: "Aucune opportunité haussière cette semaine."

Disclaimer text: *Cette application est un outil pédagogique. Les prédictions issues d'un modèle entraîné sur des données historiques ne garantissent aucun résultat futur et ne constituent pas un conseil en investissement. Réutiliser un modèle sauvegardé économise des ressources mais ne le rend pas plus fiable : son accuracy correspond à la date de son entraînement.*

## 10. Deliverables
Source: `app.py`, `src/validator.py`, `src/finder.py`, `src/currency.py`, `src/charts.py`, `src/pipeline.py`, `src/model_store.py`, `requirements.txt`. Tests for `validator.py`, `model_store.py`, `finder.py`, `currency.py`, `charts.py`, `pipeline.py`, and `app.py`. `models/` excluded from git. Report + demo comparing time of 1st vs 2nd analysis.

## 11. Risks and mitigations
Aging model → 7-day expiry, date shown, forced retrain · Ephemeral host disk → automatic fallback to training · Corrupt/half-written file → atomic write + detect and retrain · scikit-learn upgrade → version in metadata · Malicious `.joblib` → folder not user-writable, no upload · Simultaneous sessions → atomic writes, last write wins · Reuse seen as reliability → dated metrics + disclaimer.

## 12. Coverage checklist (tick when implemented AND tested/verified)
- [x] EF1 [x] EF2 [x] EF3 [x] EF4 [x] EF5 [x] EF6 [x] EF7 [x] EF8 [x] EF9 [x] EF10
- [x] EF11 [x] EF12 [x] EF13 [x] EF14 [x] EF15 [x] EF16 [x] EF17 [x] EF18 [x] EF19
- [x] EF20 [x] EF21 [x] EF22 [x] EF23 [x] EF24 [x] EF25 [x] EF26 [x] EF27
- [x] ENF1 [x] ENF2 [x] ENF3 [x] ENF4 [x] ENF5 [x] ENF6 [x] ENF7 [x] ENF8 [x] ENF9
- [x] RG1 [x] RG2 [x] RG3 [x] RG4 [x] RG5 [x] RG6 [x] RG7 [x] RG8 [x] RG9 [x] RG10
- [x] RG11 [x] RG12 [x] RG13 [x] RG14 [x] RG15 [x] RG16 [x] RG17 [x] RG18 [x] RG19
