import datetime

import pandas as pd
import streamlit as st
import yfinance as yf

import dashboard_utils as du

BENCHMARK_SYMBOL = "^NSEI"  # Nifty 50
NORMALIZED = 'Normalized (rebased to 100)'

st.set_page_config(layout="wide", initial_sidebar_state="expanded", page_title="CGXchange", page_icon=':📈:')

today = datetime.date.today()
default_start = today - datetime.timedelta(days=180)

st.write('# NSE Stock Comparison')

st.sidebar.write("### Historical Data")
historical_start = st.sidebar.date_input('Start', default_start)
historical_end = st.sidebar.date_input('End', today)


@st.cache_data
def get_ticker_directory():
    return du.load_ticker_directory("StockStreamTickersData.csv")


@st.cache_data(ttl=3600, show_spinner="Downloading price data...")
def load_price_data(symbols, start, end):
    # symbols is a tuple so it can be used as a cache key
    if not symbols:
        return pd.DataFrame()
    return yf.download(list(symbols), start=start, end=end)


ticker_df = get_ticker_directory()

dropdown = st.multiselect('Pick your assets', ticker_df["Display Name"])
symb_list = du.display_names_to_symbols(dropdown, ticker_df)

if not symb_list:
    st.info('Pick at least one asset above to see the comparison.')
    st.stop()

col_a, col_b = st.columns(2)
with col_a:
    view = st.radio('Comparison view', [NORMALIZED, 'Raw price / volume'], horizontal=True)
with col_b:
    include_benchmark = st.checkbox('Include Nifty 50 as a benchmark', value=False,
                                    disabled=(view != NORMALIZED))

download_symbols = list(symb_list)
if include_benchmark and view == NORMALIZED:
    download_symbols.append(BENCHMARK_SYMBOL)

raw_df = load_price_data(tuple(download_symbols), historical_start, historical_end)

if raw_df.empty:
    st.warning('No data returned for the selected tickers/date range.')
    st.stop()

symbol_to_display = dict(zip(symb_list, dropdown))
symbol_to_display[BENCHMARK_SYMBOL] = 'Nifty 50'

close_all = du.extract_field(raw_df, 'Close').rename(columns=symbol_to_display)
present_tickers = [symbol_to_display[s] for s in symb_list if symbol_to_display[s] in close_all.columns]
close_df = close_all[present_tickers]

if view == NORMALIZED:
    benchmark_col = 'Nifty 50' if ('Nifty 50' in close_all.columns and include_benchmark) else None
    plot_df = close_all[present_tickers + ([benchmark_col] if benchmark_col else [])]
    st.subheader('Normalized Price Comparison (Start = 100)')
    st.plotly_chart(
        du.build_comparison_figure(du.normalize_to_100(plot_df), y_title='Indexed Value (Start = 100)',
                                   benchmark_col=benchmark_col),
        width='stretch',
    )
else:
    feature_selected = st.selectbox('Select the feature to plot:', ['Close', 'Open', 'High', 'Low', 'Volume'])
    feature_df = du.extract_field(raw_df, feature_selected).rename(columns=symbol_to_display)[present_tickers]
    st.subheader(f'{feature_selected} Comparison')
    st.plotly_chart(du.build_comparison_figure(feature_df, y_title=feature_selected), width='stretch')

st.subheader('Summary Statistics')
st.caption(f"{historical_start} to {historical_end}")
display_stats = du.compute_summary_stats(close_df)
for pct_col in ['Total Return', 'Annualized Volatility', 'Max Drawdown']:
    display_stats[pct_col] = (display_stats[pct_col] * 100).map(lambda v: f'{v:.2f}%')
for price_col in ['Period High', 'Period Low']:
    display_stats[price_col] = display_stats[price_col].map(lambda v: f'{v:.2f}')
st.dataframe(display_stats.set_index('Ticker'), width='stretch')

if len(present_tickers) > 1:
    st.subheader('Return Correlation')
    st.caption("Correlation of daily returns, not prices.")
    st.plotly_chart(du.build_correlation_heatmap(du.compute_correlation_matrix(close_df)),
                    width='stretch')
else:
    st.caption('Select 2 or more assets to see a return-correlation heatmap.')

st.subheader('Candlestick Chart')
candle_display = st.selectbox('Pick one asset for the candlestick view', dropdown)
candle_symbol = du.display_names_to_symbols([candle_display], ticker_df)[0]
try:
    ohlc = du.extract_ticker_ohlc(raw_df, candle_symbol)
    st.plotly_chart(du.build_candlestick_figure(ohlc, candle_display), width='stretch')
except KeyError:
    st.warning(f"Data for {candle_display} not found.")

with st.expander('Raw historical data'):
    for display_name, symbol in zip(dropdown, symb_list):
        st.write(f'**{display_name}**')
        try:
            st.dataframe(du.extract_ticker_ohlc(raw_df, symbol))
        except KeyError:
            st.warning(f"Data for {display_name} not found.")
