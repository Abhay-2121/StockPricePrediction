# Stock Price Prediction — Project Log

This log documents the full experimental history of the prediction model in this repo: what was tried, what the actual results were, and why each decision was made. It's written to be read on its own (no outside chat context needed) so the reasoning behind the current state of the repo is traceable later.

**TL;DR (as of 2026-08-29):** across five independently trained model/objective combinations — a pooled LSTM regressor, a single-ticker LSTM, a fine-tuned LSTM, two gradient-boosted-tree regressors, and three class-balanced classifiers — none shows a directional accuracy edge that survives a day-clustered significance test. The most recent experiment (a classification reframe with proper class balancing) ruled out "the regression objective was masking a real signal" as an explanation: AUC sits at ~0.49–0.53 across every arm and period, indistinguishable from chance. The dashboard (`app.py`) is a stock comparison tool only; it has no prediction feature, since there's no validated signal to serve. **Project parked here (2026-12-06)** — the Nifty 50 / volume feature direction was not pursued.

---

## 1. Architecture history

### v2 (deprecated)
Single-stock model trained only on Reliance. Known flaws: data leakage from random train/test splitting over overlapping sliding windows, a scaler fit on the full dataset (train+test), a broken LR scheduler causing excessive cycles, no early stopping, and inflated test metrics (R² ≈ 0.994 — an artifact of the leakage, not real predictive power).

### v3 (current base architecture)
- **Target:** log returns, not raw price (approximately stationary, comparable across tickers of very different price levels).
- **Model:** `LSTMAttentionSDP` — an LSTM (`hidden_dim=100, num_layers=3, dropout=0.4, bidirectional=True`) followed by `torch.nn.functional.scaled_dot_product_attention` over the LSTM outputs, then dropout + a linear output layer.
- **Training basket:** 30 tickers spanning Indian banks, IT, energy, FMCG, auto, pharma, and metals (deliberately diversified, not one sector).
- **Leakage controls:** chronological (never random) 80/20 split per ticker; windows (`sequence_length=20`) built separately within each ticker's train/test slice, never crossing the train/test boundary or between tickers; `StandardScaler` fit only on concatenated training-period returns, reused everywhere else at inference.
- **Training loop convention** (reused across every notebook in this series): Adam optimizer (`lr=0.001`), `CosineAnnealingLR` scheduler, up to 300 epochs, batch size 256, best-checkpoint restored by test loss at the end.
- **Evaluation metric:** directional accuracy (did the model get the sign of the next-day return right), not MAPE/R² alone — R² is tracked separately as a magnitude sanity check, since price-reconstruction plots anchored to true prior-day prices can look visually convincing even when the model has near-zero predictive power.

---

## 2. Experimental timeline

### 2.1 `training_v3.ipynb` §14 — Robustness validation of the pooled model

Re-evaluated the already-trained pooled model (`model.pth` / `scaler.pkl`) against a day-clustered block-bootstrap significance test — a more conservative alternative to a naive pooled-binomial test, since it resamples whole trading days (not individual ticker-day samples), accounting for the fact that many tickers moving together on the same day are correlated observations, not independent ones. Evaluated across the original 10-ticker unseen panel and 3 historical windows:

| period | directional accuracy | naive pooled p-value | day-clustered CI | day-clustered p-value |
|---|---|---|---|---|
| 2023 H1 | 50.99% | 0.508 (n.s.) | (0.470, 0.549) | 0.606 (n.s.) |
| 2024 H1 (original) | 53.42% | 0.019 (significant) | (0.492, 0.577) | 0.115 (n.s. — CI includes 50%) |
| Post-cutoff (Jul 2025–Jul 2026) | 50.38% | 0.719 (n.s.) | (0.472, 0.534) | 0.823 (n.s.) |

**Result:** the naive test's "significant" 2024 H1 result does not survive clustering — likely a period-specific fluke, not a real edge. This is the significance bar used for every notebook since: **an arm needs ≥2 of 3 evaluation windows to show `ci_low > 0.5` or `p_value < 0.05` under the day-clustered test to count as a real edge.**

### 2.2 `training_comparison.ipynb` — single-ticker vs. pooled vs. fine-tuned

**Question:** would training a model on just one stock be easier/better than the pooled 30-ticker model? (Initial hypothesis was that single-ticker training "would be easier" — this conflates build-complexity with predictive difficulty; with far less data per model, it's plausibly harder, not easier.)

Three arms evaluated on a 5-ticker panel (`COALINDIA.NS, BRITANNIA.NS, TECHM.NS, DIVISLAB.NS, BAJAJ-AUTO.NS`) across the same 3 windows:
- **Arm A — Pooled:** the existing pooled model, unchanged.
- **Arm B — Single-ticker:** trained from scratch per ticker, with its own `StandardScaler`.
- **Arm C — Fine-tuned:** started from the pooled model's weights, continued training at low LR on one ticker's data, using the pooled scaler.

**Result:** A = 0/3, B = 1/3 (one fragile period), C = 0/3 periods cleared the significance bar. **Decision: do not build an on-demand per-ticker training feature into the dashboard** — none of the three approaches shows a reliable edge over the pooled model, and B/C add real complexity (training infrastructure, per-ticker scalers, training time) for no demonstrated benefit.

**Side finding:** some ticker/period cells showed suspiciously identical accuracy across independently-trained models (e.g. `BAJAJ-AUTO.NS`, `COALINDIA.NS`) — flagged as a possible sign-collapse pattern, confirmed later (§2.4).

### 2.3 `training_v4.ipynb` — tree-based architecture vs. feature-quality diagnostic

**Question:** is the ~50–55%-and-not-significant ceiling an LSTM-architecture problem, or does the feature set itself (just historical log returns) not carry a learnable daily signal regardless of model? Three arms, same 10-ticker panel/3-window evaluation as §14:
- **Reference:** the pooled LSTM, reloaded unchanged.
- **Model 1:** gradient-boosted trees on the exact same 20 scaled lagged returns the LSTM sees, flattened — isolates architecture, holding information constant.
- **Model 2:** gradient-boosted trees on raw lags + rolling mean/std (5/10/20 day) + 14-day RSI — isolates feature quality.

**Environment note:** originally built against XGBoost. On this project's macOS setup, `import xgboost` crashed the kernel outright — traced through several rounds (missing Homebrew `libomp` → `libomp` present but keg-only, missing the `/opt/homebrew/opt/libomp` symlink, fixed with `brew link --force` → a genuine binary incompatibility between the OpenMP runtime PyTorch bundles and the one XGBoost's wheel links against, confirmed via an isolated import test that still crashed even with `KMP_DUPLICATE_LIB_OK=TRUE` set and the symlink fixed). **Resolution: switched to `sklearn.ensemble.GradientBoostingRegressor`** — no new native dependency, since torch + scikit-learn had already run together reliably throughout this series. Added early stopping (`n_iter_no_change=15`, `validation_fraction=0.1`, `tol=1e-4`) since sklearn's GBRT isn't histogram-accelerated the way XGBoost is.

**Result (actual run):**

| arm | 2023 H1 | 2024 H1 (original) | Post-cutoff (Jul 2025–Jul 2026) |
|---|---|---|---|
| Reference: Pooled LSTM | acc 50.99%, p=0.606 | acc 53.42%, p=0.115 | acc 50.97%, p=0.531 |
| Model 1: GBRT (raw lags) | acc 53.06%, p=0.110 | acc 52.67%, p=0.215 | acc 50.57%, p=0.699 |
| Model 2: GBRT (engineered) | acc 51.07%, p=0.572 | acc 53.42%, p=0.124 | acc 51.17%, p=0.463 |

All three arms scored **0/3** periods clearing the significance bar. Neither the architecture swap nor the feature-quality upgrade produced a real edge — the third independent experiment to land in the same place.

**Red flag:** in 2024 H1, the Reference (LSTM) and Model 2 (GBRT) scored *exactly* identically (0.534167, 641/1200 correct) despite being completely different, independently-trained model families. R² was ~0 or negative in all 9 rows.

### 2.4 `training_v4.ipynb` §13 — sign-collapse diagnostic

Added a diagnostic cell comparing each model's own predicted-sign distribution (`pred_pos_share`) against the realized base rate of up-days per period, and against a trivial "always guess the period's dominant direction" baseline.

**Result — hypothesis confirmed.** `pred_pos_share` ranged **92.3%–99.9%** across all 9 arm/period rows — every model predicted "up" almost every single time, regardless of the actual recent price history fed in. The gap between each model's accuracy and the trivial always-guess-the-base-rate baseline was essentially zero everywhere (−0.0100 to +0.0190, no larger than noise).

**Root cause:** all three arms are MSE regressors on near-zero-mean, extremely noisy daily log returns. With no per-sample signal strong enough to justify deviating, minimizing squared error is best served by predicting close to the (slightly positive, due to broad market drift) unconditional mean every time. This explained *every* "directional accuracy ≈ 51–53%" number recorded in this project up to that point as likely measuring "did the model's near-constant bet match that period's base rate," not genuine day-to-day predictive skill.

### 2.5 `training_v5.ipynb` — classification reframe

**Question:** is the collapse a property of the MSE regression objective specifically, or does daily price history simply carry no learnable signal regardless of objective? Reframed the task as binary classification (`sign(next-day log return)`, label derived from the **raw/unscaled** return — important, since the scaled value's sign can disagree with the raw sign whenever a scaler's mean-centering crosses zero). Three arms, same panel/evaluation as `training_v4.ipynb`:
- **Model A:** LSTM classifier — same backbone/optimizer/scheduler as the pooled regression model, `BCEWithLogitsLoss` with `pos_weight` instead of MSE.
- **Model B:** GBRT classifier on the same raw scaled lags (architecture comparison).
- **Model C:** GBRT classifier on the engineered features (feature-quality comparison).

Both GBRT models used `sample_weight` from `compute_sample_weight('balanced', ...)`; the LSTM used `pos_weight` — correcting for the mild label imbalance (~51–54% up-days) so none of the three could cheaply minimize loss by leaning on the base rate alone.

**Collapse diagnostic built into the evaluation from the start** this time (not bolted on after the fact): alongside accuracy and the day-clustered CI/p-value, every row also reports `majority_baseline_acc`/`acc_minus_baseline`, `pred_pos_share`, `pred_prob_mean`/`pred_prob_std` (a collapsed model's probabilities cluster tightly around one value; real signal spreads them out), and `auc` (threshold-independent ranking ability — ~0.5 means no signal regardless of where accuracy lands).

**Early-stopping fix:** the LSTM training loop initially only tracked the best checkpoint over a fixed 300-epoch budget without actually stopping, and ran 200+ epochs with no improvement. Patched to stop once test loss hadn't improved by more than `1e-4` for 15 consecutive epochs — the same tolerance/patience convention the GBRT arms already used — restoring the best checkpoint and logging the stopped epoch.

**Result (actual run) — hard collapse resolved, but no signal found underneath it:**

| metric | range across all 9 rows (3 arms × 3 periods) |
|---|---|
| accuracy | 0.496 – 0.517 |
| majority-class baseline accuracy | 0.511 – 0.537 |
| accuracy − baseline | **−0.042 to +0.006** |
| predicted positive-label share | 0.42 – 0.54 |
| predicted-probability std | 0.011 – 0.022 |
| AUC-ROC | **0.491 – 0.534** |
| day-clustered p-value | 0.26 – 0.83 (none significant; `ci_low` never exceeds 0.5) |

Two distinct findings here:
1. **The hard sign-collapse is resolved.** `pred_pos_share` is now 0.42–0.54 (vs. 92–99.9% under regression) — class-balanced loss/sample-weighting worked as intended; no arm defaults to "always guess up" anymore.
2. **No directional signal was found underneath it.** AUC sits at 0.49–0.53 across all nine rows — indistinguishable from a coin flip regardless of threshold. Several arms score *worse* than the trivial baseline. 0/9 rows clear the significance bar.

**This is the fifth independent model/objective combination tested in this project to find no directional edge** (pooled LSTM regression, single-ticker LSTM, fine-tuned LSTM, two GBRT regressors, three balanced classifiers) — and the most conclusive, since it specifically rules out "the regression objective was hiding a real signal behind a degenerate constant prediction." With class imbalance corrected and the models forced to output calibrated probabilities, a real signal would show up as AUC meaningfully above 0.5. It doesn't, anywhere.

---

## 3. Dashboard (`app.py` / `dashboard_utils.py`)

Refined the "Stocks Performance Comparison" page, split out pure/testable logic into `dashboard_utils.py` (14 passing unit tests in `tests/test_dashboard_utils.py`). Changes: fixed broken date defaults, removed a pointless `time.sleep(2)`, added `st.cache_data`, a normalized/rebased-to-100 comparison view, a summary stats table, a return-correlation heatmap, an optional Nifty 50 benchmark overlay, a single-ticker-only candlestick chart, raw OHLCV tables moved into an expander, and a cleaned-up ticker CSV loader.

The refined dashboard replaced the original `app.py`. The original's "Stock Prediction" page was removed: it fit a fresh `MinMaxScaler` to raw prices (not the log-return scaler the model was trained with) and labelled in-sample outputs with future dates, so its "forecasts" weren't meaningful. **The on-demand per-ticker training feature floated early in this project (§2.2) is explicitly not going forward.**

---

## 4. Status: parked

As of the last experiment (`training_v5.ipynb`), "predict tomorrow's direction from a stock's own past price history alone" has been tested five independent ways with no confirmed edge. Two paths were considered; (b) was chosen and the project is parked:

- **(a) Add genuinely new information** — Nifty 50 index return and trading volume as features. This is a different lever than anything tried so far (every prior approach reprocessed the same own-price history), so it isn't undermined by the null results above.
- **(b) Conclude and document the negative result** — "short-horizon directional prediction from a stock's own price history alone shows no exploitable edge, tested across five independent model families and training objectives" is itself a defensible, honestly-reported finding, and a legitimate stopping point for this phase of the project. The README and dashboard's prediction section (if any) should reflect whichever path is taken, rather than presenting a live prediction feature without a validated basis for it.

If the project is resumed, (a) is the next step, along with a larger training basket.

---

## 5. Notebooks reference

| file | purpose | status |
|---|---|---|
| `notebooks/training_v2.ipynb` | single-stock model (Reliance only) | deprecated — known leakage issues, kept for history |
| `notebooks/training_v3.ipynb` | pooled 30-ticker LSTM, current base architecture; §14 adds the day-clustered robustness validation | current base model (`model.pth` / `scaler.pkl`) |
| `notebooks/training_comparison.ipynb` | single-ticker vs. pooled vs. fine-tuned comparison | run — no arm shows an edge |
| `notebooks/training_v4.ipynb` | GBRT architecture/feature-quality diagnostic; §13 adds the sign-collapse diagnostic | run — collapse confirmed, no edge |
| `notebooks/training_v5.ipynb` | classification reframe (LSTM + GBRT classifiers, class-balanced) | run — collapse resolved, still no edge (AUC ≈ 0.5) |
| `app.py` / `dashboard_utils.py` | Streamlit comparison dashboard | working; no prediction feature |
