# Stock Price Prediction (NSE) — a negative result

Can a model predict tomorrow's direction for an Indian large-cap stock using only that stock's own past prices?

I tested this five different ways (pooled LSTM, single-ticker LSTM, fine-tuned LSTM, gradient-boosted trees, and class-balanced classifiers). Each was evaluated on 10 tickers it never trained on, across three separate time windows, with a significance test that accounts for stocks moving together on the same day.

**None of them showed a real edge.** The final classification models had an AUC of 0.49–0.53, no better than a coin flip.

The repo also includes a Streamlit dashboard for comparing NSE stocks.

## Results

| Experiment | Notebook | Periods with a significant edge |
|---|---|---|
| Pooled LSTM regressor (30 tickers) | `training_v3.ipynb` | 0 / 3 |
| Single-ticker LSTM, trained from scratch | `training_comparison.ipynb` | 1 / 3 (fragile) |
| LSTM fine-tuned per ticker | `training_comparison.ipynb` | 0 / 3 |
| GBRT on lagged returns | `training_v4.ipynb` | 0 / 3 |
| GBRT on engineered features (rolling stats, RSI) | `training_v4.ipynb` | 0 / 3 |
| LSTM / GBRT classifiers, class-balanced | `training_v5.ipynb` | 0 / 9 |

An arm counts as having an edge only if the day-clustered bootstrap CI excludes 50% (or p < 0.05) in at least 2 of the 3 periods: 2023 H1, 2024 H1, and Jul 2025 – Jul 2026 (after the training cutoff).

Some findings along the way:

- **A naive test produced a false positive.** The pooled LSTM's 53.4% accuracy in 2024 H1 looked significant under a plain binomial test (p = 0.019). Once observations from the same trading day were resampled together, it wasn't (p = 0.115).
- **The regressors collapsed.** Every MSE model predicted "up" 92–99.9% of the time, so its ~52% accuracy just reflected the share of up-days in each period.
- **Fixing the collapse didn't reveal any signal.** Class-balanced classifiers spread their predictions out properly, but AUC stayed at ~0.5.

The full experiment history, including the reasoning behind each decision, is in [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md).

## Dashboard

`app.py` is a Streamlit app for comparing NSE stocks. It includes:

- normalized (rebased to 100) price comparison, with an optional Nifty 50 benchmark
- summary statistics: total return, annualized volatility, max drawdown
- a correlation heatmap of daily returns
- a candlestick chart for one ticker

It deliberately has no prediction feature, since none of the models above earned one.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py        # dashboard
python -m pytest tests/     # unit tests for dashboard_utils
```

Run the notebooks from inside the `notebooks/` folder. They download data from Yahoo Finance via `yfinance`. `model.pth` and `scaler.pkl` are the trained v3 pooled model and scaler, included so the evaluation notebooks can be reproduced. They are not a working predictor.

## Repo layout

```
app.py                  Streamlit dashboard
dashboard_utils.py      data and chart helpers (unit-tested)
model.py                LSTM + scaled dot-product attention
model.pth, scaler.pkl   trained v3 pooled model + scaler
notebooks/              experiments, v2 → v5 (v2 is deprecated, kept for history)
docs/PROJECT_LOG.md     full write-up
tests/
```

## How this was built

<!-- Edit this so it accurately describes your process. -->
I used Claude (Anthropic) as a coding assistant to implement much of the code. I made the research direction and key decisions: which hypotheses to test, adopting the day-clustered significance bar, not building per-ticker training into the dashboard, and stopping with a documented negative result rather than shipping an unvalidated predictor.

## License

MIT
