"""Tests for dashboard_utils.py on synthetic data. Run: python -m pytest tests/"""

import numpy as np
import pandas as pd
import pytest

import dashboard_utils as du


def make_price_df():
    """A has a known drawdown, B = 2*A, C declines steadily."""
    dates = pd.bdate_range("2024-01-01", periods=10)
    a = np.array([100, 105, 110, 90, 50, 60, 80, 100, 110, 120], dtype=float)
    b = a * 2
    c = np.linspace(120, 100, 10)
    return pd.DataFrame({"A": a, "B": b, "C": c}, index=dates)


def test_load_ticker_directory_strips_ns_suffix(tmp_path):
    csv = tmp_path / "tickers.csv"
    csv.write_text("Company Name,Symbol\nReliance Industries Limited,RELIANCE.NS\n")
    df = du.load_ticker_directory(str(csv))
    assert df.loc[0, "Display Name"] == "Reliance Industries Limited"
    assert df.loc[0, "Symbol"] == "RELIANCE.NS"


def test_display_names_to_symbols_preserves_order_and_drops_unknown():
    ticker_df = pd.DataFrame({
        "Display Name": ["Reliance Industries Limited", "Infosys Limited"],
        "Symbol": ["RELIANCE.NS", "INFY.NS"],
    })
    result = du.display_names_to_symbols(
        ["Infosys Limited", "Reliance Industries Limited", "Nonexistent Co"], ticker_df
    )
    assert result == ["INFY.NS", "RELIANCE.NS"]


def test_extract_field_from_multiindex():
    dates = pd.bdate_range("2024-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["AAA.NS", "BBB.NS"]])
    raw = pd.DataFrame(np.arange(12).reshape(3, 4), index=dates, columns=cols)
    close = du.extract_field(raw, "Close")
    assert list(close.columns) == ["AAA.NS", "BBB.NS"]
    assert close.shape == (3, 2)


def test_extract_ticker_ohlc_from_multiindex():
    dates = pd.bdate_range("2024-01-01", periods=3)
    fields = ["Open", "High", "Low", "Close"]
    cols = pd.MultiIndex.from_product([fields, ["AAA.NS", "BBB.NS"]])
    raw = pd.DataFrame(np.arange(3 * 8).reshape(3, 8), index=dates, columns=cols)
    ohlc = du.extract_ticker_ohlc(raw, "AAA.NS")
    assert set(ohlc.columns) == set(fields)
    assert ohlc.shape == (3, 4)


def test_normalize_to_100_starts_at_100_and_is_price_level_invariant():
    price_df = make_price_df()
    norm = du.normalize_to_100(price_df)

    assert norm.iloc[0].round(6).tolist() == [100.0, 100.0, 100.0]

    # B = 2*A, so normalized they should match
    pd.testing.assert_series_equal(norm["A"], norm["B"], check_names=False)

    assert norm["A"].iloc[4] == pytest.approx(50.0)


def test_normalize_to_100_handles_different_start_availability():
    dates = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame({"A": [np.nan, 50, 100, 150, 200]}, index=dates)
    norm = du.normalize_to_100(df)
    assert np.isnan(norm["A"].iloc[0])
    assert norm["A"].iloc[1] == pytest.approx(100.0)
    assert norm["A"].iloc[2] == pytest.approx(200.0)


def test_compute_log_returns_matches_manual_calculation():
    df = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
    returns = du.compute_log_returns(df)
    expected = [np.log(110 / 100), np.log(99 / 110)]
    assert returns["A"].tolist() == pytest.approx(expected)


def test_compute_summary_stats_total_return_and_drawdown():
    price_df = make_price_df()
    stats = du.compute_summary_stats(price_df).set_index("Ticker")

    assert stats.loc["A", "Total Return"] == pytest.approx(120 / 100 - 1)

    # peak 110 -> trough 50
    assert stats.loc["A", "Max Drawdown"] == pytest.approx(50 / 110 - 1)

    assert stats.loc["A", "Period High"] == pytest.approx(120.0)
    assert stats.loc["A", "Period Low"] == pytest.approx(50.0)

    assert stats.loc["B", "Total Return"] == pytest.approx(stats.loc["A", "Total Return"])
    assert stats.loc["B", "Max Drawdown"] == pytest.approx(stats.loc["A", "Max Drawdown"])

    # C only falls, so drawdown == total return
    assert stats.loc["C", "Max Drawdown"] == pytest.approx(stats.loc["C", "Total Return"])


def test_compute_summary_stats_volatility_is_nonnegative_and_zero_for_constant_price():
    dates = pd.bdate_range("2024-01-01", periods=5)
    flat = pd.DataFrame({"FLAT": [100.0] * 5}, index=dates)
    stats = du.compute_summary_stats(flat).set_index("Ticker")
    assert stats.loc["FLAT", "Annualized Volatility"] == pytest.approx(0.0)

    price_df = make_price_df()
    stats2 = du.compute_summary_stats(price_df).set_index("Ticker")
    assert (stats2["Annualized Volatility"] >= 0).all()


def test_correlation_matrix_diagonal_is_one_and_scale_invariant():
    price_df = make_price_df()
    corr = du.compute_correlation_matrix(price_df)

    assert corr.loc["A", "A"] == pytest.approx(1.0)
    assert corr.loc["B", "B"] == pytest.approx(1.0)

    assert corr.loc["A", "B"] == pytest.approx(1.0)

    pd.testing.assert_frame_equal(corr, corr.T)


def test_build_comparison_figure_uses_fixed_categorical_colors_in_order():
    price_df = make_price_df()
    fig = du.build_comparison_figure(price_df, y_title="Price")
    assert len(fig.data) == 3
    assert [trace.line.color for trace in fig.data] == du.CATEGORICAL_COLORS[:3]
    assert [trace.name for trace in fig.data] == ["A", "B", "C"]


def test_build_comparison_figure_draws_benchmark_separately_in_muted_gray():
    price_df = make_price_df().rename(columns={"C": "^NSEI"})
    fig = du.build_comparison_figure(price_df, y_title="Indexed", benchmark_col="^NSEI")
    names = [trace.name for trace in fig.data]
    colors = {trace.name: trace.line.color for trace in fig.data}
    assert "^NSEI" in names
    assert colors["^NSEI"] == du.BENCHMARK_COLOR
    assert colors["A"] == du.CATEGORICAL_COLORS[0]
    assert colors["B"] == du.CATEGORICAL_COLORS[1]


def test_build_correlation_heatmap_is_diverging_and_zero_centered():
    price_df = make_price_df()
    corr = du.compute_correlation_matrix(price_df)
    fig = du.build_correlation_heatmap(corr)
    heatmap = fig.data[0]
    assert heatmap.zmid == 0
    assert heatmap.zmin == -1 and heatmap.zmax == 1
    assert len(heatmap.colorscale) == 3


def test_build_candlestick_figure_single_ticker():
    dates = pd.bdate_range("2024-01-01", periods=3)
    ohlc = pd.DataFrame({
        "Open": [100, 101, 102], "High": [105, 106, 107],
        "Low": [95, 96, 97], "Close": [102, 103, 104],
    }, index=dates)
    fig = du.build_candlestick_figure(ohlc, "AAA")
    assert len(fig.data) == 1
    assert fig.data[0].type == "candlestick"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
