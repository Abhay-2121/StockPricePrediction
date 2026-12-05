"""Data and chart helpers for app.py. No Streamlit or network calls, so it can be unit-tested."""

import numpy as np
import pandas as pd
from plotly import graph_objs as go

TRADING_DAYS_PER_YEAR = 252

# colorblind-safe palette, assigned by selection order
CATEGORICAL_COLORS = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]

DIVERGING_COLORSCALE = [
    [0.0, "#e34948"],
    [0.5, "#f0efec"],
    [1.0, "#2a78d6"],
]

BENCHMARK_COLOR = "#898781"


def load_ticker_directory(csv_path="StockStreamTickersData.csv"):
    df = pd.read_csv(csv_path)
    df["Display Name"] = df["Company Name"].str.replace(".NS", "", regex=False)
    return df


def display_names_to_symbols(display_names, ticker_df):
    lookup = dict(zip(ticker_df["Display Name"], ticker_df["Symbol"]))
    return [lookup[name] for name in display_names if name in lookup]


# yf.download with several tickers returns (field, ticker) MultiIndex columns

def extract_field(raw_df, field="Close"):
    if isinstance(raw_df.columns, pd.MultiIndex):
        return raw_df[field].dropna(how="all")
    return raw_df[[field]].dropna(how="all")


def extract_ticker_ohlc(raw_df, ticker):
    if isinstance(raw_df.columns, pd.MultiIndex):
        return raw_df.xs(ticker, level=1, axis=1).dropna(how="all")
    return raw_df.dropna(how="all")


def normalize_to_100(price_df):
    """Rebase each column to 100 at its own first valid value."""
    first_valid = price_df.apply(lambda col: col.dropna().iloc[0] if col.dropna().size else np.nan)
    return price_df.divide(first_valid, axis=1) * 100


def compute_log_returns(price_df):
    return np.log(price_df).diff().dropna(how="all")


def compute_summary_stats(price_df):
    returns = compute_log_returns(price_df)
    rows = []
    for ticker in price_df.columns:
        prices = price_df[ticker].dropna()
        if len(prices) < 2:
            continue
        r = returns[ticker].dropna() if ticker in returns.columns else pd.Series(dtype=float)
        rows.append({
            "Ticker": ticker,
            "Total Return": prices.iloc[-1] / prices.iloc[0] - 1,
            "Annualized Volatility": r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(r) > 1 else np.nan,
            "Max Drawdown": (prices / prices.cummax() - 1).min(),
            "Period High": prices.max(),
            "Period Low": prices.min(),
        })
    return pd.DataFrame(rows)


def compute_correlation_matrix(price_df):
    # correlate returns, not prices -- most prices trend up together
    return compute_log_returns(price_df).corr()


def build_comparison_figure(df, y_title, benchmark_col=None):
    fig = go.Figure()
    tickers = [c for c in df.columns if c != benchmark_col]
    for i, col in enumerate(tickers):
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], mode="lines", name=col,
            line=dict(color=CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)], width=2),
        ))
    if benchmark_col is not None and benchmark_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[benchmark_col], mode="lines", name=benchmark_col,
            line=dict(color=BENCHMARK_COLOR, width=2, dash="dash"),
        ))
    fig.update_layout(xaxis_title="Date", yaxis_title=y_title, hovermode="x unified", height=550)
    return fig


def build_correlation_heatmap(corr_df):
    fig = go.Figure(data=go.Heatmap(
        z=corr_df.values,
        x=list(corr_df.columns),
        y=list(corr_df.index),
        colorscale=DIVERGING_COLORSCALE,
        zmid=0, zmin=-1, zmax=1,
        text=corr_df.round(2).values,
        texttemplate="%{text}",
        colorbar=dict(title="Correlation"),
    ))
    fig.update_layout(title="Return Correlation Between Selected Tickers",
                      height=max(350, 60 * len(corr_df)))
    return fig


def build_candlestick_figure(ohlc_df, ticker_name):
    fig = go.Figure(data=[go.Candlestick(
        x=ohlc_df.index,
        open=ohlc_df["Open"], high=ohlc_df["High"],
        low=ohlc_df["Low"], close=ohlc_df["Close"],
        name=ticker_name,
    )])
    fig.update_layout(title=f"{ticker_name} -- Candlestick", xaxis_title="Date",
                      yaxis_title="Price", height=550)
    return fig
