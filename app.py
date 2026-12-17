"""Supertrend Stock Return & Fundamental Quantitative Analysis Dashboard.

Interactive Streamlit Application to analyze historical Supertrend strategy returns
(implementing the 10 Supertrend strategies from Stock Market Analysis, excluding Weekly EMA filter)
and their relationships with fundamental metrics (Sector, Market Cap, P/E, Beta, etc.).
Page design and settings modeled after Vegas Chart Analysis.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import importlib

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.config as _src_config_mod
import src.analysis as _src_analysis_mod
import src.supertrend_engine as _src_st_engine_mod
importlib.reload(_src_config_mod)
importlib.reload(_src_analysis_mod)
importlib.reload(_src_st_engine_mod)

from src.analysis import (
    analyze_by_industry,
    analyze_by_market_cap,
    analyze_by_month,
    analyze_by_pe,
    analyze_by_sector,
    analyze_by_year,
    analyze_correlations,
    analyze_ema200_distance,
    attach_ema200_distance_columns,
    attach_historical_market_cap,
    calculate_group_metrics,
    calculate_target_strategy_metrics,
    compute_pbix_group_summary,
    compute_pbix_split_period_comparison,
    compute_pbix_yearly_compounded,
    compute_wave_aware_candidates,
    filter_signals_by_criteria,
    find_best_factor_combinations,
    find_best_factor_combinations_target,
    generate_executive_summary,
    merge_signals_with_fundamentals,
    screen_pbix_stocks,
)
from src.config import (
    BENCHMARK_TICKER,
    CLASSIC_PRIME_2000_2016_TICKERS,
    CROSS_CAP_UNIVERSE,
    DEFAULT_ADX_THRESHOLD,
    DEFAULT_ADX_TREND_LOOKBACK,
    DEFAULT_ATR_LENGTH,
    DEFAULT_EMA_LENGTH,
    DEFAULT_FACTOR,
    DEFAULT_FORWARD_DAYS,
    DEFAULT_MAX_TRADES,
    DEFAULT_SWING_LOOKBACK,
    DEFAULT_TP_MULTIPLIER,
    HK_TOP_TICKERS,
    HSI_MAINLAND_TICKERS,
    REFERENCE_49_TICKERS,
    REPORTS_DIR,
    SP100_TICKERS,
    SP500_TICKERS,
    SUPERTREND_STRATEGIES,
    TECH_EXPANDED_TICKERS,
)
from src.data_collector import fetch_batch_stock_prices, fetch_stock_prices
from src.fundamental_collector import fetch_batch_fundamentals
from src.supertrend_engine import (
    analyze_tp_multiplier_sensitivity,
    compare_all_supertrend_strategies,
    detect_supertrend_signals,
    signals_to_dataframe,
)
from src.visualizer import (
    create_cap_bar_chart_plotly,
    create_compounded_equity_plotly,
    create_industry_bar_chart_plotly,
    create_monthly_seasonality_plotly,
    create_pbix_stock_quadrant_plotly,
    create_pe_bar_chart_plotly,
    create_return_distribution_plotly,
    create_scatter_regression_plotly,
    create_sector_bar_chart_plotly,
    create_strategy_comparison_plotly,
    create_timeline_scatter_plotly,
    create_tp_sensitivity_plotly,
    create_yearly_bar_chart_plotly,
    generate_signal_candlestick_chart,
)

# Streamlit Page Config
st.set_page_config(
    page_title="Supertrend Quantitative Stock Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (matching Vegas Chart Analysis)
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #1e293b;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #334155;
        text-align: center;
    }
    .metric-value {
        font-size: 26px;
        font-weight: bold;
        margin-top: 4px;
    }
    .metric-label {
        font-size: 13px;
        color: #94a3b8;
    }
    .win-color { color: #22c55e; }
    .loss-color { color: #ef4444; }
    .blue-color { color: #38bdf8; }
    .gold-color { color: #f59e0b; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_cached_analysis() -> pd.DataFrame:
    """Load previously saved signals dataset if available."""
    signals_csv = REPORTS_DIR / "supertrend_signals_detailed.csv"
    if signals_csv.exists():
        try:
            return pd.read_csv(signals_csv)
        except Exception:
            pass
    return pd.DataFrame()


# Sidebar Controls
st.sidebar.title("⚙️ Supertrend Analysis Controls")
st.sidebar.markdown("---")

universe_option = st.sidebar.selectbox(
    "Stock Universe",
    [
        "Reference 49 Stocks (Chart Pattern Recognition)",
        "Classic Prime Era (2000–2016 Reliability Validation - 36 Stocks)",
        "Hang Seng Index (HSI) Top 56 Stocks (Mainland China + HK)",
        "HSI Mainland China Leaders Only (50 H-Shares, Red Chips & Tech)",
        "S&P 100 Index (Top 100 US Blue Chips)",
        "Expanded Technology Focus (Semis, Software, Hardware)",
        "Full S&P 500 Index (500+ Stocks)",
        "Cross-Cap Diverse Universe (Mega, Large, Mid, Small)",
        "Top 10 Mega-Cap Tech",
        "Custom Ticker List",
    ],
    index=0,
)

if universe_option == "Reference 49 Stocks (Chart Pattern Recognition)":
    selected_tickers = REFERENCE_49_TICKERS
elif universe_option == "Classic Prime Era (2000–2016 Reliability Validation - 36 Stocks)":
    selected_tickers = CLASSIC_PRIME_2000_2016_TICKERS
elif universe_option == "Hang Seng Index (HSI) Top 56 Stocks (Mainland China + HK)":
    selected_tickers = HK_TOP_TICKERS
elif universe_option == "HSI Mainland China Leaders Only (50 H-Shares, Red Chips & Tech)":
    selected_tickers = HSI_MAINLAND_TICKERS
elif universe_option == "S&P 100 Index (Top 100 US Blue Chips)":
    selected_tickers = SP100_TICKERS
elif universe_option == "Expanded Technology Focus (Semis, Software, Hardware)":
    selected_tickers = TECH_EXPANDED_TICKERS
elif universe_option == "Full S&P 500 Index (500+ Stocks)":
    selected_tickers = SP500_TICKERS
elif universe_option == "Cross-Cap Diverse Universe (Mega, Large, Mid, Small)":
    selected_tickers = CROSS_CAP_UNIVERSE
elif universe_option == "Top 10 Mega-Cap Tech":
    selected_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "QCOM"]
else:
    custom_input = st.sidebar.text_area(
        "Enter comma-separated tickers",
        value="NVDA, AAPL, MSFT, AMZN, GOOGL, META, TSLA, JPM, LLY, AMD",
    )
    selected_tickers = [t.strip().upper() for t in custom_input.split(",") if t.strip()]

st.sidebar.caption(f"Selected tickers: {len(selected_tickers)}")

# Strategy Selection (10 Supertrend Strategies from Stock Market Analysis, excluding Weekly EMA filter)
st.sidebar.markdown("---")
st.sidebar.subheader("🚀 Supertrend Strategy Mode")

strategy_keys = list(SUPERTREND_STRATEGIES.keys())
strategy_labels = [SUPERTREND_STRATEGIES[k]["name"] for k in strategy_keys]
selected_strategy_label = st.sidebar.selectbox(
    "Select Supertrend Strategy (from Stock Market Analysis):",
    options=strategy_labels,
    index=0,
    help="Includes all Supertrend strategies from Stock Market Analysis except Weekly EMA filter strategies.",
)
selected_strategy_key = strategy_keys[strategy_labels.index(selected_strategy_label)]
selected_strategy_meta = SUPERTREND_STRATEGIES[selected_strategy_key]
st.sidebar.caption(f"📌 *{selected_strategy_meta['description']}*")

# Backtest & Indicator Parameters
st.sidebar.markdown("---")
st.sidebar.subheader("📅 Historical Window & Date Filter")
is_prime_2000_universe = (
    universe_option == "Classic Prime Era (2000–2016 Reliability Validation - 36 Stocks)"
)
use_custom_dates = st.sidebar.checkbox(
    "Enable Custom Start / End Date Filter",
    value=is_prime_2000_universe,
    key=f"use_custom_dates_{'prime' if is_prime_2000_universe else 'std'}",
    help="Filter signal detection & exits strictly within a historical window (pre-start warmup bars are automatically included for EMA200).",
)

if use_custom_dates:
    d_col1, d_col2 = st.sidebar.columns(2)
    with d_col1:
        start_dt_input = st.date_input(
            "Start Date",
            value=date(2000, 1, 1),
            min_value=date(1985, 1, 1),
            max_value=date.today(),
        )
    with d_col2:
        end_dt_input = st.date_input(
            "End Date",
            value=date(2016, 12, 31) if is_prime_2000_universe else date.today(),
            min_value=date(1985, 1, 2),
            max_value=date.today(),
        )
    start_date_str = start_dt_input.strftime("%Y-%m-%d")
    end_date_str = end_dt_input.strftime("%Y-%m-%d")
    period_choice = "max"
    st.sidebar.caption(f"🔎 Active Window: **{start_date_str}** → **{end_date_str}** (with EMA200 warmup)")
else:
    start_date_str = None
    end_date_str = None
    period_choice = st.sidebar.selectbox("Historical Price Period", ["3y", "5y", "10y", "max"], index=1)

st.sidebar.markdown("---")
st.sidebar.subheader("📐 Supertrend & EMA Settings")
atr_length_choice = st.sidebar.slider("Supertrend ATR Period", min_value=5, max_value=30, value=DEFAULT_ATR_LENGTH, step=1)
factor_choice = st.sidebar.slider("Supertrend Factor / Multiplier", min_value=1.0, max_value=6.0, value=float(DEFAULT_FACTOR), step=0.1)
ema_length_choice = st.sidebar.slider("EMA Baseline Length", min_value=20, max_value=300, value=DEFAULT_EMA_LENGTH, step=10)
swing_lookback_choice = st.sidebar.slider("Swing Lookback (Bars for SL/Risk)", min_value=3, max_value=40, value=DEFAULT_SWING_LOOKBACK, step=1)

is_tp_strategy = (selected_strategy_meta["exit_mode"] == "tp")
tp_multiplier_choice = st.sidebar.slider(
    "Long TP Multiplier (Risk-Reward Ratio)" if not st.session_state.get("long_only_mode_cb", True) else "TP Multiplier (Risk-Reward Ratio)",
    min_value=0.5,
    max_value=5.0,
    value=float(DEFAULT_TP_MULTIPLIER),
    step=0.1,
    help="Used by Swing TP/SL exit strategies for Long entries: TP = Entry + TP_Multiplier * (Entry - Swing_Low).",
)

is_adx_strategy = selected_strategy_meta["entry_mode"] in ("adx_anytime", "adx_uptrend")
if is_adx_strategy:
    adx_threshold_choice = st.sidebar.slider(
        "ADX Minimum Threshold",
        min_value=10.0,
        max_value=50.0,
        value=float(DEFAULT_ADX_THRESHOLD),
        step=1.0,
    )
    adx_lookback_choice = st.sidebar.slider(
        "ADX Rising Lookback (Bars)",
        min_value=1,
        max_value=15,
        value=DEFAULT_ADX_TREND_LOOKBACK,
        step=1,
    )
else:
    adx_threshold_choice = float(DEFAULT_ADX_THRESHOLD)
    adx_lookback_choice = DEFAULT_ADX_TREND_LOOKBACK

max_trades_choice = st.sidebar.slider(
    "Long Max Trades per EMA Trend Wave" if not st.session_state.get("long_only_mode_cb", True) else "Max Trades per EMA Trend Wave",
    min_value=1,
    max_value=10,
    value=DEFAULT_MAX_TRADES,
    step=1,
)
trade_count_logic_label = st.sidebar.selectbox(
    "Trade Count Reset Logic",
    options=[
        "legacy (Reset when Flat on EMA Cross)",
        "reset_on_ema_cross (Always Reset on EMA200 Cross)",
    ],
    index=0,
)
trade_count_logic_choice = "reset_on_ema_cross" if "reset_on_ema_cross" in trade_count_logic_label else "legacy"
default_wave_gain = float(selected_strategy_meta.get("default_min_wave_gain_pct", 0.0))
min_wave_gain_choice = st.sidebar.slider(
    "📈 Min Post-EMA200 Cross Gain to Unlock (%)",
    min_value=0.0,
    max_value=60.0,
    value=default_wave_gain,
    step=5.0,
    key=f"min_wave_gain_slider_{selected_strategy_key}",
    help=(
        "After price crosses EMA200, require the stock to cumulatively rise by at least this % (e.g., +30%) "
        "from the EMA200 crossover price before the Supertrend strategy is allowed to start taking trades."
    ),
)
if min_wave_gain_choice > 0.0:
    skip_wave_gain_days_choice = st.sidebar.slider(
        "⚡ Skip +30% Wait If Below EMA200 ≤ N Days (After Prior +30% Wave)",
        min_value=0,
        max_value=120,
        value=0,
        step=5,
        key="skip_wave_gain_days_slider",
        help=(
            "Confirmed-Wave Short-Dip Bypass: If the wave BEFORE the dip had ALREADY risen >= +30% AND the dip below EMA200 "
            "lasted <= N trading days (e.g., 15-20d), unlock immediately on reclaim without waiting for another +30% rise. "
            "Sideways chop that never rose +30% still waits for +30%."
        ),
    )
else:
    skip_wave_gain_days_choice = 0
long_only_choice = st.sidebar.checkbox("Long Only Mode (Equities Default)", value=True, key="long_only_mode_cb")

if not long_only_choice:
    st.sidebar.markdown("##### 🔻 Short-Side Settings (Below EMA200)")
    short_tp_multiplier_choice = st.sidebar.slider(
        "Short TP Multiplier (Risk-Reward Ratio)",
        min_value=0.5,
        max_value=5.0,
        value=float(DEFAULT_TP_MULTIPLIER),
        step=0.1,
        help="Used by Swing TP/SL exit strategies for Short entries: TP = Entry - Short_TP_Multiplier * (Swing_High - Entry).",
    )
    short_max_trades_choice = st.sidebar.slider(
        "Short Max Trades per EMA Trend Wave",
        min_value=1,
        max_value=10,
        value=DEFAULT_MAX_TRADES,
        step=1,
        help="Maximum Short entries allowed during a bearish EMA200 wave before resetting.",
    )
else:
    short_tp_multiplier_choice = tp_multiplier_choice
    short_max_trades_choice = max_trades_choice

# Global Return Evaluation Mode Setting (Applied to All Pages)
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Global Evaluation Metric")
eval_metric_mode = st.sidebar.radio(
    "Return Metric (Applied to All Pages):",
    options=[
        "🚀 Supertrend Strategy Realized Exit (Trend Change / Swing TP-SL)",
        "📅 Fixed Holding Horizon (X-Day Forward Return)",
    ],
    index=0,
    key="global_eval_metric_mode",
)
is_strategy_exit_mode = ("Realized Exit" in eval_metric_mode)

forward_days_options = [5, 10, 20, 30, 60, 90, 120]
if not is_strategy_exit_mode:
    forward_days_selected = st.sidebar.multiselect(
        "Forward Holding Horizons (X Days)",
        options=forward_days_options,
        default=DEFAULT_FORWARD_DAYS,
    )
    if not forward_days_selected:
        forward_days_selected = [20]
    primary_horizon = st.sidebar.selectbox(
        "Primary Horizon for Analysis",
        options=forward_days_selected,
        index=min(2, len(forward_days_selected) - 1),
    )
else:
    forward_days_selected = DEFAULT_FORWARD_DAYS
    primary_horizon = 20

force_refresh = st.sidebar.checkbox("Force Refresh Cache (from Yahoo Finance)", value=False)
run_btn = st.sidebar.button("🚀 Run Supertrend Quantitative Analysis", type="primary", use_container_width=True)

# Main Page Header
st.title("📈 Supertrend Indicator Quantitative Stock Analysis")
st.markdown(
    """
    Analyze the historical trade performance and forward returns of the **10 Supertrend + EMA200 Strategies**
    *(from Stock Market Analysis, excluding Weekly EMA filter strategies)* across equities and investigate
    relationships with fundamental metrics (**Sector, Sub-Industry, Market Capitalization, P/E Ratio, Beta, Seasonality**).
    """
)

# Initialize or load data into session state
if "price_dict" not in st.session_state:
    st.session_state["price_dict"] = {}
if "fund_df" not in st.session_state:
    st.session_state["fund_df"] = pd.DataFrame()
if "spy_df" not in st.session_state:
    st.session_state["spy_df"] = pd.DataFrame()
if "merged_df" not in st.session_state:
    st.session_state["merged_df"] = load_cached_analysis()
if "last_run_signature" not in st.session_state:
    st.session_state["last_run_signature"] = None


def execute_supertrend_scan(show_progress: bool = False) -> None:
    """Run price/fundamental collection and Supertrend strategy signal detection."""
    progress_bar = st.progress(0) if show_progress else None
    status_text = st.empty() if show_progress else None

    try:
        if status_text:
            status_text.text(f"Fetching benchmark {BENCHMARK_TICKER} data...")
        spy_df = fetch_stock_prices(
            BENCHMARK_TICKER,
            period=period_choice,
            start=start_date_str,
            end=end_date_str,
            force_refresh=force_refresh,
        )
        st.session_state["spy_df"] = spy_df
        if progress_bar:
            progress_bar.progress(10)

        if status_text:
            status_text.text(f"Fetching prices for {len(selected_tickers)} stocks...")

        def p_cb(curr, tot, sym):
            if status_text:
                status_text.text(f"Fetching prices [{curr}/{tot}]: {sym}...")
            if progress_bar:
                progress_bar.progress(10 + int(40 * (curr / tot)))

        price_dict = fetch_batch_stock_prices(
            selected_tickers,
            period=period_choice,
            start=start_date_str,
            end=end_date_str,
            force_refresh=force_refresh,
            progress_callback=p_cb if show_progress else None,
        )
        st.session_state["price_dict"] = price_dict

        if status_text:
            status_text.text(f"Fetching fundamentals for {len(selected_tickers)} stocks...")

        def f_cb(curr, tot, sym):
            if status_text:
                status_text.text(f"Fetching fundamentals [{curr}/{tot}]: {sym}...")
            if progress_bar:
                progress_bar.progress(50 + int(25 * (curr / tot)))

        fund_df = fetch_batch_fundamentals(
            selected_tickers,
            force_refresh=force_refresh,
            progress_callback=f_cb if show_progress else None,
        )
        st.session_state["fund_df"] = fund_df

        if status_text:
            status_text.text(f"Running {selected_strategy_meta['short_name']} across {len(price_dict)} stocks...")

        all_events = []
        for sym, p_df in price_dict.items():
            evs = detect_supertrend_signals(
                df=p_df,
                ticker=sym,
                strategy_mode=selected_strategy_key,
                atr_length=atr_length_choice,
                factor=factor_choice,
                ema_length=ema_length_choice,
                swing_lookback=swing_lookback_choice,
                tp_multiplier=tp_multiplier_choice,
                max_trades=max_trades_choice,
                adx_threshold=adx_threshold_choice,
                adx_trend_lookback=adx_lookback_choice,
                long_only=long_only_choice,
                trade_count_logic=trade_count_logic_choice,
                benchmark_df=spy_df,
                forward_days=forward_days_selected,
                start_date=start_date_str,
                end_date=end_date_str,
                short_tp_multiplier=short_tp_multiplier_choice,
                short_max_trades=short_max_trades_choice,
                min_wave_gain_pct=min_wave_gain_choice,
                skip_wave_gain_max_days_below=skip_wave_gain_days_choice,
            )
            all_events.extend(evs)

        if progress_bar:
            progress_bar.progress(90)

        if all_events:
            sig_df = signals_to_dataframe(all_events, forward_days=forward_days_selected)
            merged_df = merge_signals_with_fundamentals(sig_df, fund_df, price_dict=price_dict)
            st.session_state["merged_df"] = merged_df
            merged_df.to_csv(REPORTS_DIR / "supertrend_signals_detailed.csv", index=False)
            if status_text:
                status_text.success(
                    f"Analysis complete! Detected {len(all_events)} trades using {selected_strategy_meta['name']}."
                )
        else:
            st.session_state["merged_df"] = pd.DataFrame()
            if status_text:
                status_text.warning("No Supertrend signals triggered with current parameters.")

        if progress_bar:
            progress_bar.progress(100)
    except Exception as exc:
        if status_text:
            status_text.error(f"Error executing analysis: {exc}")
        st.exception(exc)


current_signature = (
    tuple(selected_tickers),
    period_choice,
    start_date_str,
    end_date_str,
    selected_strategy_key,
    atr_length_choice,
    factor_choice,
    ema_length_choice,
    swing_lookback_choice,
    tp_multiplier_choice,
    max_trades_choice,
    short_tp_multiplier_choice,
    short_max_trades_choice,
    adx_threshold_choice,
    adx_lookback_choice,
    long_only_choice,
    trade_count_logic_choice,
    min_wave_gain_choice,
    skip_wave_gain_days_choice,
    tuple(forward_days_selected),
)

if run_btn:
    execute_supertrend_scan(show_progress=True)
    st.session_state["last_run_signature"] = current_signature
elif st.session_state["price_dict"] and st.session_state.get("last_run_signature") != current_signature:
    # Fast re-evaluation when user switches strategy mode or parameters in the sidebar
    with st.spinner(f"Updating signals for {selected_strategy_meta['name']}..."):
        execute_supertrend_scan(show_progress=False)
        st.session_state["last_run_signature"] = current_signature
elif (
    st.session_state["merged_df"].empty
    or not st.session_state["price_dict"]
    or "trade_count_in_wave" not in st.session_state["merged_df"].columns
    or "days_below_ema200_before_cross" not in st.session_state["merged_df"].columns
):
    # Auto-load from local SQLite cache on first launch or when new engine columns are added
    with st.spinner("Loading cached stock data and running initial Supertrend strategy scan..."):
        execute_supertrend_scan(show_progress=False)
        st.session_state["last_run_signature"] = current_signature

df = st.session_state.get("merged_df", pd.DataFrame())
price_dict = st.session_state.get("price_dict", {})
fund_df = st.session_state.get("fund_df", pd.DataFrame())
if not df.empty:
    _needs_save = False
    if "signal_date" in df.columns and "_dt" not in df.columns:
        df["_dt"] = pd.to_datetime(df["signal_date"], errors="coerce")
        _needs_save = True
    if "historical_market_cap" not in df.columns and "market_cap" in df.columns:
        df = attach_historical_market_cap(df, price_dict=price_dict)
        _needs_save = True
    if "ema200_dist_pct" not in df.columns or "id" not in df.columns:
        df = attach_ema200_distance_columns(df)
        _needs_save = True
    if _needs_save:
        st.session_state["merged_df"] = df

# Fragment decorator for isolated sub-page reruns (Streamlit >= 1.37 st.fragment / >= 1.33 experimental_fragment)
_st_fragment = getattr(st, "fragment", getattr(st, "experimental_fragment", lambda fn: fn))

if is_strategy_exit_mode:
    active_df = df
    ret_col = "target_return"
    t_summary = calculate_target_strategy_metrics(active_df)
    if is_tp_strategy:
        if long_only_choice:
            exit_desc = f"Swing TP (`{tp_multiplier_choice:.1f}R`) / Swing SL (`{swing_lookback_choice}d`) | Max Trades: `{max_trades_choice}`"
        else:
            exit_desc = (
                f"Long TP/Max: `{tp_multiplier_choice:.1f}R` / `{max_trades_choice}` | "
                f"Short TP/Max: `{short_tp_multiplier_choice:.1f}R` / `{short_max_trades_choice}` | "
                f"Swing SL (`{swing_lookback_choice}d`)"
            )
    else:
        if long_only_choice:
            exit_desc = f"Supertrend Trend-Flip Exit | Max Trades: `{max_trades_choice}`"
        else:
            exit_desc = f"Supertrend Trend-Flip Exit | Long Max: `{max_trades_choice}`, Short Max: `{short_max_trades_choice}`"
    st.info(
        f"🚀 **Active Strategy: `{selected_strategy_meta['name']}`** | "
        f"ATR: **`{atr_length_choice}`** | Factor: **`{factor_choice:.1f}x`** | "
        f"EMA: **`{ema_length_choice}`** | Exit Rule: **{exit_desc}** | "
        f"Direction: **`{'Long Only' if long_only_choice else 'Long & Short'}`** | "
        f"Total Signals: **`{len(active_df):,}`**"
    )
else:
    active_df = df
    ret_col = f"return_{primary_horizon}d"
    t_summary = {}
    st.info(
        f"📅 **Active Strategy: `{selected_strategy_meta['name']}` (Evaluated at Fixed `{primary_horizon}-Day` Horizon)** | "
        f"ATR: **`{atr_length_choice}`** | Factor: **`{factor_choice:.1f}x`** | "
        f"EMA: **`{ema_length_choice}`** | Total Signals: **`{len(active_df):,}`**"
    )

if active_df.empty or ret_col not in active_df.columns:
    st.info(
        "👋 Select your stock universe and Supertrend strategy on the sidebar, then click "
        "**'Run Supertrend Quantitative Analysis'** to begin."
    )
    st.stop()

# ----------------- DASHBOARD TABS (MATCHING VEGAS CHART ANALYSIS + PBIX STOCK SELECTOR) -----------------
tab1, tab_opt, tab_pbix, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Executive Overview",
    "🎯 Strategy Optimizer & Best Combos",
    "🏆 Stock Selector & PBIX Validator",
    "🏢 Sector & Sub-Industry",
    "📅 Time & Seasonality",
    "💰 Market Cap & P/E Analysis",
    "🔗 Factor Correlations",
    "🔍 Signal Explorer & Supertrend Charts",
    "📥 Data & Export",
])

summary = generate_executive_summary(active_df, return_col=ret_col)
overall = summary["overall"]

# ----------------- TAB 1: EXECUTIVE OVERVIEW -----------------
with tab1:
    if is_strategy_exit_mode:
        st.subheader(f"Overview: {selected_strategy_meta['name']}")

        kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
        with kpi1:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Total Trades</div>
                    <div class="metric-value blue-color">{t_summary['count']}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi2:
            win_lbl = "🟢 Wins (TP Hit)" if is_tp_strategy else "🟢 Wins (Trend Win)"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">{win_lbl}</div>
                    <div class="metric-value win-color">{t_summary['target_hits']} ({t_summary['target_hit_rate']:.1f}%)</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi3:
            loss_lbl = "🔴 Losses (SL Hit)" if is_tp_strategy else "🔴 Losses (Trend Loss)"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">{loss_lbl}</div>
                    <div class="metric-value loss-color">{t_summary['stop_hits']} ({t_summary['stop_rate']:.1f}%)</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi4:
            ret_class = "win-color" if t_summary["mean_return"] >= 0 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Mean Trade Return</div>
                    <div class="metric-value {ret_class}">{t_summary['mean_return']:+.2f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi5:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Avg Days Held</div>
                    <div class="metric-value blue-color">{t_summary['avg_days_to_target']:.1f}d</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi6:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Profit Factor</div>
                    <div class="metric-value gold-color">{t_summary['profit_factor']:.2f}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        col_chart1, col_chart2 = st.columns([1, 1])
        with col_chart1:
            outcome_counts = active_df["target_outcome"].value_counts().reset_index()
            outcome_counts.columns = ["Outcome", "Count"]
            fig_donut = px.pie(
                outcome_counts,
                names="Outcome",
                values="Count",
                hole=0.45,
                title=f"Trade Outcome Distribution ({selected_strategy_meta['short_name']})",
                color="Outcome",
                color_discrete_map={
                    "Target Hit": "#22c55e",
                    "Supertrend Win": "#22c55e",
                    "Supertrend Loss": "#f97316",
                    "Stop Loss": "#ef4444",
                    "Timeout": "#64748b",
                },
            )
            fig_donut.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_donut, use_container_width=True)

        with col_chart2:
            dist_fig = create_return_distribution_plotly(active_df, return_col=ret_col)
            st.plotly_chart(dist_fig, use_container_width=True)

        st.markdown(
            f"""
            > **Executive Takeaway**:
            > - **Active Strategy**: `{selected_strategy_meta['name']}` (ATR `{atr_length_choice}`, Factor `{factor_choice:.1f}x`, EMA `{ema_length_choice}`)
            > - **Win Rate**: `{t_summary['target_hit_rate']:.1f}%` | **Profit Factor**: `{t_summary['profit_factor']:.2f}` | **Mean Return**: `{t_summary['mean_return']:+.2f}%`
            > - **Top Performing Sector**: `{summary['best_sector']}` (Avg: `{summary['best_sector_mean_return']:+.2f}%`)
            > - **Top Market Cap Tier**: `{summary['best_cap_tier']}`
            > - **Top Valuation Tier**: `{summary['best_pe_tier']}`
            """
        )
    else:
        st.subheader(f"Overview for {primary_horizon}-Day Holding Period ({selected_strategy_meta['short_name']})")

        kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
        with kpi1:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Total Signals</div>
                    <div class="metric-value blue-color">{overall['count']}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi2:
            win_class = "win-color" if overall["win_rate"] >= 50 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Win Rate</div>
                    <div class="metric-value {win_class}">{overall['win_rate']:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi3:
            ret_class = "win-color" if overall["mean_return"] >= 0 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Mean Return</div>
                    <div class="metric-value {ret_class}">{overall['mean_return']:+.2f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi4:
            med_class = "win-color" if overall["median_return"] >= 0 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Median Return</div>
                    <div class="metric-value {med_class}">{overall['median_return']:+.2f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi5:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Profit Factor</div>
                    <div class="metric-value gold-color">{overall['profit_factor']:.2f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with kpi6:
            alpha_val = summary.get("avg_alpha")
            alpha_str = f"{alpha_val:+.2f}%" if alpha_val is not None else "N/A"
            alpha_class = "win-color" if (alpha_val or 0) >= 0 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Alpha vs SPY</div>
                    <div class="metric-value {alpha_class}">{alpha_str}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        col_chart1, col_chart2 = st.columns([1, 1])
        with col_chart1:
            dist_fig = create_return_distribution_plotly(active_df, return_col=ret_col)
            st.plotly_chart(dist_fig, use_container_width=True)

        with col_chart2:
            st.subheader("Performance Across All Holding Horizons")
            horizon_rows = []
            for d in forward_days_selected:
                c = f"return_{d}d"
                if c in active_df.columns:
                    m = calculate_group_metrics(active_df, c)
                    a_col = f"alpha_{d}d"
                    a_val = active_df[a_col].mean() if a_col in active_df.columns else None
                    horizon_rows.append({
                        "Horizon": f"{d} Days",
                        "Win Rate (%)": f"{m['win_rate']:.1f}%",
                        "Mean Return (%)": f"{m['mean_return']:+.2f}%",
                        "Median Return (%)": f"{m['median_return']:+.2f}%",
                        "Avg Peak Gain (MFE)": f"{m['avg_mfe']:+.2f}%",
                        "Avg Max Drawdown (MAE)": f"{m['avg_mae']:+.2f}%",
                        "Profit Factor": m["profit_factor"],
                        "Alpha vs SPY": f"{a_val:+.2f}%" if pd.notna(a_val) else "N/A",
                    })
            st.dataframe(pd.DataFrame(horizon_rows), use_container_width=True, hide_index=True)

    # All 10 Supertrend Strategies Comparison Section
    st.markdown("---")
    st.subheader("🏆 All 10 Supertrend Strategies Benchmark Comparison (Excluding Weekly EMA Filter)")
    st.markdown(
        "Compare all 10 Supertrend entry & exit strategy variations from **Stock Market Analysis** across the current stock universe:"
    )
    if price_dict:
        with st.spinner("Benchmarking all 10 Supertrend strategies across loaded tickers..."):
            comp_df = compare_all_supertrend_strategies(
                price_dict=price_dict,
                atr_length=atr_length_choice,
                factor=factor_choice,
                ema_length=ema_length_choice,
                swing_lookback=swing_lookback_choice,
                tp_multiplier=tp_multiplier_choice,
                max_trades=max_trades_choice,
                adx_threshold=adx_threshold_choice,
                adx_trend_lookback=adx_lookback_choice,
                long_only=long_only_choice,
                trade_count_logic=trade_count_logic_choice,
                start_date=start_date_str,
                end_date=end_date_str,
                short_tp_multiplier=short_tp_multiplier_choice,
                short_max_trades=short_max_trades_choice,
                min_wave_gain_pct=min_wave_gain_choice,
                skip_wave_gain_max_days_below=skip_wave_gain_days_choice,
            )
        if not comp_df.empty:
            st.session_state["strategy_comp_df"] = comp_df
            comp_fig = create_strategy_comparison_plotly(comp_df)
            st.plotly_chart(comp_fig, use_container_width=True)

            disp_comp = comp_df[[
                "strategy_name", "entry_mode", "exit_mode", "count", "wins", "losses", "timeouts",
                "win_rate", "mean_return", "median_return", "profit_factor", "avg_days_held", "supertrend_score"
            ]].rename(
                columns={
                    "strategy_name": "Strategy Name",
                    "entry_mode": "Entry Rule",
                    "exit_mode": "Exit Rule",
                    "count": "Total Trades",
                    "wins": "🟢 Wins",
                    "losses": "🔴 Losses",
                    "timeouts": "⚪ Timeouts",
                    "win_rate": "Win Rate (%)",
                    "mean_return": "Mean Return (%)",
                    "median_return": "Median Return (%)",
                    "profit_factor": "Profit Factor",
                    "avg_days_held": "Avg Days Held",
                    "supertrend_score": "Composite Score",
                }
            )
            st.dataframe(
                disp_comp.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                .format({
                    "Win Rate (%)": "{:.1f}%",
                    "Mean Return (%)": "{:+.2f}%",
                    "Median Return (%)": "{:+.2f}%",
                    "Profit Factor": "{:.2f}",
                    "Avg Days Held": "{:.1f}d",
                    "Composite Score": "{:.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

# ----------------- TAB: STRATEGY OPTIMIZER & BEST COMBOS -----------------
with tab_opt:
    st.subheader("🎯 Multi-Factor Strategy Optimizer & Best Combinations")

    min_sig_date = str(df["signal_date"].min())[:10] if "signal_date" in df.columns else "N/A"
    max_sig_date = str(df["signal_date"].max())[:10] if "signal_date" in df.columns else "N/A"
    all_sig_years = sorted(pd.to_datetime(df["signal_date"]).dt.year.unique().tolist()) if "signal_date" in df.columns else []
    st.info(
        f"📅 **Active Historical Window**: `{min_sig_date}` to `{max_sig_date}` ({len(all_sig_years)} years: {', '.join(str(y) for y in all_sig_years)}). "
        f"Total Analyzed Signals: **{len(df):,}** | Strategy: **`{selected_strategy_meta['name']}`**"
    )

    eval_df = active_df
    if is_strategy_exit_mode:
        t_summary = calculate_target_strategy_metrics(eval_df)
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Total Trades</div>
                    <div class="metric-value blue-color">{t_summary['count']}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Strategy Win Rate</div>
                    <div class="metric-value win-color">{t_summary['target_hit_rate']:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Loss Rate (SL/Exit)</div>
                    <div class="metric-value loss-color">{t_summary['stop_rate']:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Mean Return</div>
                    <div class="metric-value {'win-color' if t_summary['mean_return'] >= 0 else 'loss-color'}">{t_summary['mean_return']:+.2f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k5:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Avg Days to Exit</div>
                    <div class="metric-value blue-color">{t_summary['avg_days_to_target']:.1f}d</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k6:
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Profit Factor</div>
                    <div class="metric-value gold-color">{t_summary['profit_factor']:.2f}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        out_col1, out_col2 = st.columns([1, 1])
        with out_col1:
            outcome_counts = eval_df["target_outcome"].value_counts().reset_index()
            outcome_counts.columns = ["Outcome", "Count"]
            fig_donut = px.pie(
                outcome_counts,
                names="Outcome",
                values="Count",
                hole=0.45,
                title=f"Outcome Distribution ({selected_strategy_meta['short_name']})",
                color="Outcome",
                color_discrete_map={
                    "Target Hit": "#22c55e",
                    "Supertrend Win": "#22c55e",
                    "Supertrend Loss": "#f97316",
                    "Stop Loss": "#ef4444",
                    "Timeout": "#64748b",
                },
            )
            fig_donut.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_donut, use_container_width=True)

        with out_col2:
            winning_targets = eval_df[eval_df["target_outcome"].isin(["Target Hit", "Supertrend Win"])]
            if not winning_targets.empty:
                fig_hist = px.histogram(
                    winning_targets,
                    x="target_days",
                    nbins=25,
                    title=f"Days Held for Winning Trades (Median: {t_summary['median_days_to_target']:.0f} Days)",
                    labels={"target_days": "Trading Days to Exit"},
                    color_discrete_sequence=["#38bdf8"],
                )
                fig_hist.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("No winning trades recorded under current settings.")

    st.markdown("---")

    # Factor Combination Leaderboard
    opt_col1, opt_col2 = st.columns([1, 1])
    with opt_col1:
        combo_mode = st.selectbox(
            "Factor Combination Scheme:",
            options=[
                "3-Factor: Sector + Market Cap + P/E Tier",
                "2-Factor: Sector + P/E Valuation Tier",
                "2-Factor: Sector + Market Cap Tier",
                "Granular: Sub-Industry + P/E Tier",
                "Seasonality: Sector + Calendar Month",
            ],
            index=0,
        )
    with opt_col2:
        c_sub1, c_sub2 = st.columns(2)
        with c_sub1:
            min_sig = st.slider("Min Signal Sample Size (N):", min_value=2, max_value=30, value=4, step=1)
        with c_sub2:
            top_n_combos = st.slider("Top N Combinations to Show:", min_value=5, max_value=25, value=10, step=1)

    factor_map = {
        "3-Factor: Sector + Market Cap + P/E Tier": ["sector", "cap_category", "pe_category"],
        "2-Factor: Sector + P/E Valuation Tier": ["sector", "pe_category"],
        "2-Factor: Sector + Market Cap Tier": ["sector", "cap_category"],
        "Granular: Sub-Industry + P/E Tier": ["industry", "pe_category"],
        "Seasonality: Sector + Calendar Month": ["sector", "month"],
    }
    selected_factors = factor_map[combo_mode]

    if is_strategy_exit_mode:
        best_combos_df = find_best_factor_combinations_target(
            df=eval_df,
            factor_cols=selected_factors,
            min_signals=min_sig,
            top_n=top_n_combos,
        )
        if not best_combos_df.empty:
            st.markdown(f"#### 🏆 Top Winning Combinations for {selected_strategy_meta['short_name']}")
            plot_df = best_combos_df.sort_values(by="target_score", ascending=True)
            hit_lbl = "Strategy Win Rate (%)"
            days_lbl = "Avg Days Held"
            fig_combo = px.bar(
                plot_df,
                x="target_hit_rate",
                y="combination",
                orientation="h",
                color="avg_days_to_target",
                color_continuous_scale="Viridis_r",
                labels={"target_hit_rate": hit_lbl, "combination": "Combination", "avg_days_to_target": days_lbl},
                title=f"Top {len(plot_df)} Multi-Factor Formulas Ranked by Score (Color = {days_lbl})",
                text="target_hit_rate",
            )
            fig_combo.update_traces(texttemplate="%{text:.1f}% Win", textposition="outside")
            fig_combo.update_layout(
                template="plotly_dark",
                margin=dict(l=10, r=10, t=40, b=10),
                height=350 + (len(plot_df) * 20),
                xaxis_title=hit_lbl,
                yaxis_title="",
            )
            st.plotly_chart(fig_combo, use_container_width=True)

            display_combos = best_combos_df[[
                "combination", "count", "target_hit_rate", "avg_days_to_target", "stop_rate", "timeout_rate", "profit_factor", "mean_return"
            ]].rename(
                columns={
                    "combination": "Multi-Factor Combination",
                    "count": "Signals (N)",
                    "target_hit_rate": "Win Rate (%)",
                    "avg_days_to_target": "Avg Days Held",
                    "stop_rate": "Loss Rate (%)",
                    "timeout_rate": "Timeout Rate (%)",
                    "profit_factor": "Profit Factor",
                    "mean_return": "Strategy Return (%)",
                }
            )
            st.dataframe(
                display_combos.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                .background_gradient(subset=["Avg Days Held"], cmap="YlOrRd_r")
                .format({
                    "Win Rate (%)": "{:.1f}%",
                    "Avg Days Held": "{:.1f}d",
                    "Loss Rate (%)": "{:.1f}%",
                    "Timeout Rate (%)": "{:.1f}%",
                    "Profit Factor": "{:.2f}",
                    "Strategy Return (%)": "{:+.2f}%",
                }),
                use_container_width=True,
                hide_index=True,
            )
    else:
        best_combos_df = find_best_factor_combinations(
            df=eval_df,
            return_col=ret_col,
            factor_cols=selected_factors,
            min_signals=min_sig,
            top_n=top_n_combos,
        )
        if not best_combos_df.empty:
            st.markdown("#### 🏆 Top Winning Combinations Leaderboard")
            plot_df = best_combos_df.sort_values(by="supertrend_score", ascending=True)
            fig_combo = px.bar(
                plot_df,
                x="supertrend_score",
                y="combination",
                orientation="h",
                color="win_rate",
                color_continuous_scale="Viridis",
                labels={"supertrend_score": "Composite Supertrend Score", "combination": "Combination", "win_rate": "Win Rate (%)"},
                title=f"Top {len(plot_df)} Multi-Factor Formulas Ranked by Supertrend Score",
                text="win_rate",
            )
            fig_combo.update_traces(texttemplate="%{text:.1f}% Win", textposition="outside")
            fig_combo.update_layout(
                template="plotly_dark",
                margin=dict(l=10, r=10, t=40, b=10),
                height=350 + (len(plot_df) * 20),
                xaxis_title="Supertrend Score = (Win% / 100) * min(Profit Factor, 10) * log10(N + 1)",
                yaxis_title="",
            )
            st.plotly_chart(fig_combo, use_container_width=True)

            display_combos = best_combos_df[[
                "combination", "count", "win_rate", "mean_return", "median_return", "profit_factor", "avg_mfe", "avg_mae", "supertrend_score"
            ]].rename(
                columns={
                    "combination": "Multi-Factor Combination",
                    "count": "Signals (N)",
                    "win_rate": "Win Rate (%)",
                    "mean_return": "Mean Return (%)",
                    "median_return": "Median (%)",
                    "profit_factor": "Profit Factor",
                    "avg_mfe": "Avg Max Gain (%)",
                    "avg_mae": "Avg Max Drawdown (%)",
                    "supertrend_score": "Supertrend Score",
                }
            )
            st.dataframe(
                display_combos.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                .format({
                    "Win Rate (%)": "{:.1f}%",
                    "Mean Return (%)": "{:+.2f}%",
                    "Median (%)": "{:+.2f}%",
                    "Profit Factor": "{:.2f}",
                    "Avg Max Gain (%)": "{:+.2f}%",
                    "Avg Max Drawdown (%)": "{:+.2f}%",
                    "Supertrend Score": "{:.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

    # Interactive Custom Strategy Builder & Final Filter
    st.markdown("---")
    st.markdown("### 🛠️ Interactive Custom Strategy Builder & Final Filter")
    st.markdown("Test your own custom multi-criteria filter rules and evaluate backtested performance against the baseline.")

    preset_choice = st.selectbox(
        "Choose a Pre-Configured 'Golden Setup' Recipe or Build Custom:",
        options=[
            "Custom Filter (Configure below)",
            "🚀 Mega-Cap Growth: Technology & Healthcare + Mega-Cap + Growth/High Growth PE",
            "🛡️ Defensive Deep Value: Utilities & Financials + Large Cap + Deep Value PE (<15)",
            "🍂 Q4 Autumn Momentum: Industrials & Tech + Oct & Nov Triggered Signals",
        ],
        index=0,
    )

    def_sectors = []
    def_caps = []
    def_pes = []
    def_months = []

    all_sectors = sorted([s for s in eval_df["sector"].dropna().unique() if str(s).strip() and s != "Unknown"])
    all_caps = [c for c in ["Mega Cap (>$200B)", "Large Cap ($10B-$200B)", "Mid Cap ($2B-$10B)", "Small Cap (<$2B)"] if c in eval_df["cap_category"].unique()]
    all_pes = [p for p in ["Deep Value (<15)", "Fair Value (15-25)", "Growth (25-50)", "High Growth (>50)", "Unprofitable / N/A"] if p in eval_df["pe_category"].unique()]
    df_months = pd.to_datetime(eval_df["signal_date"]).dt.month_name()
    all_months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    avail_months = [m for m in all_months if m in df_months.unique()]

    if "Mega-Cap Growth" in preset_choice:
        def_sectors = [s for s in ["Technology", "Healthcare"] if s in all_sectors]
        def_caps = [c for c in ["Mega Cap (>$200B)"] if c in all_caps]
        def_pes = [p for p in ["Growth (25-50)", "High Growth (>50)"] if p in all_pes]
    elif "Defensive Deep Value" in preset_choice:
        def_sectors = [s for s in ["Utilities", "Financial Services"] if s in all_sectors]
        def_caps = [c for c in ["Large Cap ($10B-$200B)"] if c in all_caps]
        def_pes = [p for p in ["Deep Value (<15)"] if p in all_pes]
    elif "Q4 Autumn" in preset_choice:
        def_sectors = [s for s in ["Industrials", "Technology"] if s in all_sectors]
        def_months = [m for m in ["October", "November"] if m in avail_months]

    filt_c1, filt_c2, filt_c3, filt_c4, filt_c5 = st.columns(5)
    with filt_c1:
        sel_sectors = st.multiselect("Filter Sectors (leave blank for all):", options=all_sectors, default=def_sectors)
    with filt_c2:
        sel_caps = st.multiselect("Filter Market Cap Tiers:", options=all_caps, default=def_caps)
    with filt_c3:
        sel_pes = st.multiselect("Filter P/E Valuation Tiers:", options=all_pes, default=def_pes)
    with filt_c4:
        sel_months = st.multiselect("Filter Entry Months:", options=avail_months, default=def_months)
    with filt_c5:
        sel_years = st.multiselect("Filter Specific Years:", options=all_sig_years, default=[])

    custom_filtered = filter_signals_by_criteria(
        df=eval_df,
        sectors=sel_sectors if sel_sectors else None,
        cap_categories=sel_caps if sel_caps else None,
        pe_categories=sel_pes if sel_pes else None,
        months=sel_months if sel_months else None,
        years=sel_years if sel_years else None,
    )

    if not custom_filtered.empty:
        st.markdown("#### 📊 Strategy Performance Comparison: Filtered Recipe vs Full Market Baseline")

        if is_strategy_exit_mode:
            f_t_metrics = calculate_target_strategy_metrics(custom_filtered)
            b_t_metrics = calculate_target_strategy_metrics(eval_df)

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            with k1:
                st.metric("Total Signals", f"{f_t_metrics['count']}", delta=f"{f_t_metrics['count'] - b_t_metrics['count']} vs All")
            with k2:
                diff_hit = f_t_metrics["target_hit_rate"] - b_t_metrics["target_hit_rate"]
                st.metric(
                    "🟢 Wins",
                    f"{f_t_metrics['target_hits']} ({f_t_metrics['target_hit_rate']:.1f}%)",
                    delta=f"{diff_hit:+.1f}% vs All",
                )
            with k3:
                diff_stop = f_t_metrics["stop_rate"] - b_t_metrics["stop_rate"]
                st.metric(
                    "🔴 Losses (SL/Exit)",
                    f"{f_t_metrics['stop_hits']} ({f_t_metrics['stop_rate']:.1f}%)",
                    delta=f"{diff_stop:+.1f}% vs All",
                    delta_color="inverse",
                )
            with k4:
                diff_ret = f_t_metrics["mean_return"] - b_t_metrics["mean_return"]
                st.metric(
                    "Mean Return",
                    f"{f_t_metrics['mean_return']:+.2f}%",
                    delta=f"{diff_ret:+.2f}% vs All",
                )
            with k5:
                diff_days = f_t_metrics["avg_days_to_target"] - b_t_metrics["avg_days_to_target"]
                st.metric("Avg Days Held", f"{f_t_metrics['avg_days_to_target']:.1f}d", delta=f"{diff_days:+.1f}d vs All", delta_color="inverse")
            with k6:
                diff_pf = f_t_metrics["profit_factor"] - b_t_metrics["profit_factor"]
                st.metric("Profit Factor", f"{f_t_metrics['profit_factor']:.2f}", delta=f"{diff_pf:+.2f} vs All")

            # Sector & Market Cap Breakdown Grid
            breakdown_records = []
            for (s_name, c_name), s_grp in custom_filtered.groupby(["sector", "cap_category"]):
                sm = calculate_target_strategy_metrics(s_grp)
                if sm["count"] > 0:
                    breakdown_records.append({
                        "Sector": s_name,
                        "Market Cap Tier": c_name,
                        "Total Signals": sm["count"],
                        "Wins": sm["target_hits"],
                        "Losses": sm["stop_hits"],
                        "Timeouts": sm["timeouts"],
                        "Win Rate (%)": sm["target_hit_rate"],
                        "Loss Rate (%)": sm["stop_rate"],
                        "Mean Return (%)": sm["mean_return"],
                        "Avg Days Held": sm["avg_days_to_target"],
                        "Profit Factor": sm["profit_factor"],
                    })
            if breakdown_records:
                st.markdown("##### 🏢 Sector & Market Cap Win/Loss Breakdown for Current Filters")
                bd_df = pd.DataFrame(breakdown_records).sort_values(by=["Wins", "Win Rate (%)"], ascending=[False, False])
                st.dataframe(
                    bd_df.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                    .background_gradient(subset=["Loss Rate (%)"], cmap="Reds")
                    .format({
                        "Win Rate (%)": "{:.1f}%",
                        "Loss Rate (%)": "{:.1f}%",
                        "Mean Return (%)": "{:+.2f}%",
                        "Avg Days Held": "{:.1f}d",
                        "Profit Factor": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            filt_metrics = calculate_group_metrics(custom_filtered, ret_col)
            base_metrics = calculate_group_metrics(df, ret_col)

            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                st.metric("Signals Triggered", f"{filt_metrics['count']}", delta=f"{filt_metrics['count'] - base_metrics['count']} vs All")
            with k2:
                wr_diff = filt_metrics["win_rate"] - base_metrics["win_rate"]
                st.metric("Win Rate", f"{filt_metrics['win_rate']:.1f}%", delta=f"{wr_diff:+.1f}% vs All")
            with k3:
                ret_diff = filt_metrics["mean_return"] - base_metrics["mean_return"]
                st.metric(f"Mean Return ({primary_horizon}d)", f"{filt_metrics['mean_return']:+.2f}%", delta=f"{ret_diff:+.2f}% vs All")
            with k4:
                pf_diff = filt_metrics["profit_factor"] - base_metrics["profit_factor"]
                st.metric("Profit Factor", f"{filt_metrics['profit_factor']:.2f}", delta=f"{pf_diff:+.2f} vs All")
            with k5:
                st.metric("Avg Max Gain / Drawdown", f"{filt_metrics['avg_mfe']:+.1f}% / {filt_metrics['avg_mae']:+.1f}%")

        with st.expander(f"📋 View All {len(custom_filtered)} Matching Trades"):
            cols_to_show = [
                "ticker", "signal_date", "side", "entry_reason", "entry_price",
                "target_outcome", "target_days", "target_return", "target_exit_date",
                "tp_price", "sl_price", "adx", "sector", "industry", "cap_category", "pe_category"
            ]
            valid_cols = [c for c in cols_to_show if c in custom_filtered.columns]
            st.dataframe(custom_filtered[valid_cols].sort_values(by="signal_date", ascending=False), use_container_width=True)

        # Candlestick Visualizer for Strategy Optimizer Trades
        st.markdown("---")
        st.subheader("🕯️ Candlestick & ADX Chart Plotter for Strategy Optimizer")
        st.markdown(
            f"Plot the price action with **Supertrend Bands (ATR {atr_length_choice}, Factor {factor_choice:.1f}x)**, "
            f"**EMA({ema_length_choice}) Baseline**, **Swing TP/SL Lines**, and **ADX({atr_length_choice}) Panel**:"
        )

        chart_source_options = ["Filtered Recipe Trades"]
        if not best_combos_df.empty:
            chart_source_options.append("Leaderboard Top Winning Combo Trades")

        chart_src_col1, chart_src_col2 = st.columns([1, 1])
        with chart_src_col1:
            chart_source = st.radio(
                "Signals to Plot From:",
                options=chart_source_options,
                horizontal=True,
                key="opt_chart_source",
            )

        combo_signals_df = custom_filtered
        if chart_source == "Leaderboard Top Winning Combo Trades" and not best_combos_df.empty:
            with chart_src_col2:
                sel_combo_name = st.selectbox(
                    "Choose Winning Combination from Leaderboard:",
                    options=best_combos_df["combination"].tolist(),
                    key="opt_sel_combo_name",
                )
            matched_combo_row = best_combos_df[best_combos_df["combination"] == sel_combo_name].iloc[0]

            c_sec = [matched_combo_row["sector"]] if "sector" in matched_combo_row else None
            c_cap = [matched_combo_row["cap_category"]] if "cap_category" in matched_combo_row else None
            c_pe = [matched_combo_row["pe_category"]] if "pe_category" in matched_combo_row else None
            c_ind = [matched_combo_row["industry"]] if "industry" in matched_combo_row else None
            c_mon = [matched_combo_row["month"]] if "month" in matched_combo_row else None

            combo_signals_df = filter_signals_by_criteria(
                df=eval_df,
                sectors=c_sec,
                cap_categories=c_cap,
                pe_categories=c_pe,
                industries=c_ind,
                months=c_mon,
            )

        if not combo_signals_df.empty:
            plot_ctrl_c1, plot_ctrl_c2 = st.columns([2, 1])
            with plot_ctrl_c2:
                sort_mode = st.selectbox(
                    "Sort Trades By:",
                    ["Highest Realized Return", "Fastest Exit First", "Most Recent Date", "Stopped Out / Losses"],
                    key="opt_sort_mode",
                )

            sort_df = combo_signals_df.copy()
            if sort_mode == "Highest Realized Return":
                sort_df = sort_df.sort_values(by=ret_col, ascending=False)
            elif sort_mode == "Fastest Exit First":
                sort_df = sort_df.sort_values(by="target_days", ascending=True)
            elif sort_mode == "Stopped Out / Losses":
                sort_df = sort_df[sort_df["target_outcome"].isin(["Stop Loss", "Supertrend Loss"])].sort_values(by="signal_date", ascending=False)
                if sort_df.empty:
                    sort_df = combo_signals_df.copy()
            else:
                sort_df = sort_df.sort_values(by="signal_date", ascending=False)

            trade_choices = [
                f"{row['ticker']} | {row['signal_date']} | {str(row.get('side', 'long')).upper()} @ ${row['entry_price']:.2f} | {row['target_outcome']} (Day {row['target_days']}) | Return: {row.get(ret_col, 0):+.2f}%"
                for _, row in sort_df.iterrows()
            ]

            with plot_ctrl_c1:
                selected_trade_str = st.selectbox(
                    f"Select Trade to Inspect ({len(trade_choices)} Available):",
                    options=trade_choices,
                    key="opt_selected_trade_str",
                )

            if selected_trade_str:
                sel_ticker = selected_trade_str.split(" | ")[0]
                sel_date = selected_trade_str.split(" | ")[1]
                trade_record = sort_df[(sort_df["ticker"] == sel_ticker) & (sort_df["signal_date"] == sel_date)].iloc[0]

                m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
                with m_c1:
                    st.metric("Ticker & Sector", f"{sel_ticker}", f"{trade_record.get('sector', 'N/A')}")
                with m_c2:
                    st.metric("Entry Date & Price", f"{sel_date}", f"${trade_record['entry_price']:.2f} ({str(trade_record.get('side', 'long')).upper()})")
                with m_c3:
                    st.metric(
                        "Exit Outcome",
                        f"{trade_record['target_outcome']}",
                        f"Day {trade_record['target_days']} ({trade_record.get('target_return', 0):+.2f}%)",
                    )
                with m_c4:
                    st.metric(
                        "Exit Date & Price",
                        f"{trade_record.get('target_exit_date', 'N/A')}",
                        f"${trade_record.get('target_exit_price', 0):.2f}",
                    )
                with m_c5:
                    pe_val = trade_record.get("trailing_pe")
                    pe_str = f"P/E: {pe_val:.1f}" if pd.notna(pe_val) else "P/E: N/A"
                    st.metric("Valuation & ADX", pe_str, f"ADX: {trade_record.get('adx', 0):.1f}")

                t_price_df = price_dict.get(sel_ticker)
                if t_price_df is None or t_price_df.empty:
                    with st.spinner(f"Fetching historical prices for {sel_ticker}..."):
                        t_price_df = fetch_stock_prices(
                        sel_ticker,
                        period=period_choice,
                        start=start_date_str,
                        end=end_date_str,
                    )

                if not t_price_df.empty:
                    opt_chart_fig = generate_signal_candlestick_chart(
                        df=t_price_df,
                        signal_date=sel_date,
                        ticker=sel_ticker,
                        forward_days=primary_horizon,
                        atr_length=atr_length_choice,
                        factor=factor_choice,
                        ema_length=ema_length_choice,
                        swing_lookback=swing_lookback_choice,
                        adx_threshold=adx_threshold_choice,
                        trade_record=trade_record,
                        evaluation_mode="strategy" if is_strategy_exit_mode else "horizon",
                    )
                    st.pyplot(opt_chart_fig)
    else:
        st.warning("No signals match the specified combination of filters.")

# ----------------- TAB PBIX: HIGH-WINRATE & HIGH-RETURN STOCK SELECTOR (POWER BI REPLICA) -----------------
@_st_fragment
def _render_pbix_selector_tab() -> None:
    pbix_mode_lbl = selected_strategy_meta["short_name"] if is_strategy_exit_mode else f"{primary_horizon}-Day Horizon"
    hdr_c1, hdr_c2 = st.columns([2.7, 1.3])
    with hdr_c1:
        st.subheader(f"🏆 High-Winrate & Return Stock Selector & Split-Period Validator ({pbix_mode_lbl})")
    with hdr_c2:
        pbix_batch_mode = st.toggle(
            "📝 Batch Filter Mode (Click 'Apply' Once)",
            value=False,
            key="pbix_batch_mode_toggle",
            help="Turn ON when changing multiple sliders/dates at once so Page 1 & Page 2 only refresh when you click 'Apply Filters'.",
        )
    st.markdown(
        "Replicates the **Power BI (`analysis - supertrend - Copy.pbix`)** multi-stage workflow to shortlist "
        "**repeatable, high-winrate, high-return stocks** from large stock universe runs (e.g., S&P 500, S&P 100, HSI), "
        "inspect **Sector → Industry → Ticker** concentration (`Top Win Contribution %`), compound annual equity (`Compounded Line ($)`), "
        "and validate **Bounded Period 1 vs. Period 2 Out-of-Sample stability**."
    )

    # Cache full-universe ticker summary per scan signature + metric
    all_cache_key = (current_signature, ret_col)
    if st.session_state.get("_pbix_all_cache_key") != all_cache_key:
        _, _cached_all_t = screen_pbix_stocks(
            active_df,
            return_col=ret_col,
            min_cum_return=-9999.0,
            min_win_rate=0.0,
            min_profit_factor=0.0,
            min_market_cap_b=0.0,
            min_signals=1,
            max_top_win_contrib=100.0,
        )
        st.session_state["_pbix_all_cache_key"] = all_cache_key
        st.session_state["_pbix_all_tickers_df"] = _cached_all_t
    pbix_all_tickers_df = st.session_state["_pbix_all_tickers_df"]

    pbix_exact_matches = pbix_all_tickers_df[
        (pbix_all_tickers_df["target_return"] >= 80.0)
        & (pbix_all_tickers_df["market_cap_b"].fillna(0.0) >= 50.0)
    ] if not pbix_all_tickers_df.empty and "market_cap_b" in pbix_all_tickers_df.columns else pd.DataFrame()

    if st.session_state.get("pbix_init_sig") != current_signature:
        if len(pbix_exact_matches) >= 3:
            st.session_state["pbix_min_ret"] = 80.0
            st.session_state["pbix_min_mcap"] = 50.0
            st.session_state["pbix_min_wr"] = 50.0
            st.session_state["pbix_min_pf"] = 1.2
            st.session_state["pbix_min_sig"] = 2
            st.session_state["pbix_max_twc"] = 100.0
        else:
            st.session_state["pbix_min_ret"] = 20.0
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_min_wr"] = 50.0
            st.session_state["pbix_min_pf"] = 1.2
            st.session_state["pbix_min_sig"] = 2
            st.session_state["pbix_max_twc"] = 100.0
        st.session_state["pbix_init_sig"] = current_signature

    st.session_state.setdefault("pbix_top_n_mode", "All Passing Stocks (No Limit)")
    st.session_state.setdefault("pbix_rank_by_mode", "Composite Score (Return × WR^1.5)")
    st.session_state.setdefault("pbix_screener_window_mode", "Page 1 Date Window (Start → End)")

    # Pre-parsed _dt bounds
    all_sig_dates = active_df["_dt"].dropna() if "_dt" in active_df.columns else pd.to_datetime(active_df["signal_date"], errors="coerce").dropna()
    min_sig_date = all_sig_dates.min().date() if not all_sig_dates.empty else date(2016, 1, 1)
    max_sig_date = all_sig_dates.max().date() if not all_sig_dates.empty else date.today()

    ten_yr_ago_jan1 = date(max(min_sig_date.year, max_sig_date.year - 10), 1, 1)
    default_yr_start = max(min_sig_date, ten_yr_ago_jan1)

    pbix_default_p1_end = date(2021, 1, 1)
    if min_sig_date < pbix_default_p1_end < max_sig_date:
        default_p1_start = max(min_sig_date, date(2016, 1, 1))
        default_p1_end = pbix_default_p1_end
    else:
        mid_ord = (min_sig_date.toordinal() + max_sig_date.toordinal()) // 2
        default_p1_start = default_yr_start
        default_p1_end = max(default_p1_start, date.fromordinal(mid_ord))
    default_p2_start = min(max_sig_date, default_p1_end + timedelta(days=1))
    default_p2_end = max_sig_date

    st.session_state.setdefault("pbix_lj_top_n_sel", "All Filtered P1 Stocks")
    st.session_state.setdefault("pbix_lj_p1_filter_sel", "All Period 1 Stocks (With ≥1 P1 Signal)")

    def _sync_step1_top_n_to_p2() -> None:
        val = st.session_state.get("pbix_top_n_mode", "All Passing Stocks (No Limit)")
        map_to_p2 = {
            "All Passing Stocks (No Limit)": "All Filtered P1 Stocks",
            "Top 5 Stocks": "Top 5 P1 Stocks",
            "Top 10 Stocks": "Top 10 P1 Stocks",
            "Top 15 Stocks": "Top 15 P1 Stocks",
            "Top 20 Stocks": "Top 20 P1 Stocks",
            "Top 30 Stocks": "Top 30 P1 Stocks",
        }
        st.session_state["pbix_lj_top_n_sel"] = map_to_p2.get(val, "All Filtered P1 Stocks")

    def _sync_p2_top_n_to_step1() -> None:
        val = st.session_state.get("pbix_lj_top_n_sel", "All Filtered P1 Stocks")
        map_to_s1 = {
            "All Filtered P1 Stocks": "All Passing Stocks (No Limit)",
            "Top 5 P1 Stocks": "Top 5 Stocks",
            "Top 10 P1 Stocks": "Top 10 Stocks",
            "Top 15 P1 Stocks": "Top 15 Stocks",
            "Top 20 P1 Stocks": "Top 20 Stocks",
            "Top 30 P1 Stocks": "Top 30 Stocks",
        }
        st.session_state["pbix_top_n_mode"] = map_to_s1.get(val, "All Passing Stocks (No Limit)")

    def _sync_p2_rule_to_step1() -> None:
        rule = st.session_state.get("pbix_lj_p1_filter_sel", "")
        if "Top 10 P1 Walk-Forward Rule" in rule:
            st.session_state["pbix_min_ret"] = 0.0
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_min_wr"] = 60.0
            st.session_state["pbix_min_pf"] = 0.0
            st.session_state["pbix_min_sig"] = 4
            st.session_state["pbix_max_twc"] = 65.0
            st.session_state["pbix_top_n_mode"] = "Top 10 Stocks"
            st.session_state["pbix_lj_top_n_sel"] = "Top 10 P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "Composite Score (Return × WR^1.5)"
            st.session_state["pbix_screener_window_mode"] = "Page 2 Period 1 Window Only (Out-of-Sample P1 → P2)"
        elif "Top 10 P1 2Y Rule" in rule:
            st.session_state["pbix_min_ret"] = 0.0
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_min_wr"] = 60.0
            st.session_state["pbix_min_pf"] = 0.0
            st.session_state["pbix_min_sig"] = 2
            st.session_state["pbix_max_twc"] = 65.0
            st.session_state["pbix_top_n_mode"] = "Top 10 Stocks"
            st.session_state["pbix_lj_top_n_sel"] = "Top 10 P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "Composite Score (Return × WR^1.5)"
            st.session_state["pbix_screener_window_mode"] = "Page 2 Period 1 Window Only (Out-of-Sample P1 → P2)"
        elif "Wave-Aware Fresh 6M Trend" in rule:
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_top_n_mode"] = "Top 10 Stocks"
            st.session_state["pbix_lj_top_n_sel"] = "Top 10 P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "🌊 Wave-Aware Fresh 6M Trend (Price > EMA200 + 12M Reset, No P1 ST)"
            st.session_state["pbix_screener_window_mode"] = "Page 2 Period 1 Window Only (Out-of-Sample P1 → P2)"

    # 1-Click Filter Presets (placed BEFORE slider/form instantiation so session_state updates cleanly)
    st.markdown("#### 1️⃣ Step 1: Multi-Factor Stock Screening Filters")
    pre_c1, pre_c2, pre_c3, pre_c4, pre_c5 = st.columns([1.05, 1.15, 1.2, 1.25, 0.75])
    with pre_c1:
        if st.button("🎯 Exact Power BI Preset (>80% Ret, >$50B Cap)", use_container_width=True):
            st.session_state["pbix_min_ret"] = 80.0
            st.session_state["pbix_min_mcap"] = 50.0
            st.session_state["pbix_min_wr"] = 0.0
            st.session_state["pbix_min_pf"] = 0.0
            st.session_state["pbix_min_sig"] = 1
            st.session_state["pbix_max_twc"] = 100.0
            st.session_state["pbix_top_n_mode"] = "All Passing Stocks (No Limit)"
            st.session_state["pbix_lj_top_n_sel"] = "All Filtered P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "Composite Score (Return × WR^1.5)"
    with pre_c2:
        if st.button("🏆 Consistent Winners (>=60% WR, PF>=2.0, <=75% Outlier)", use_container_width=True):
            st.session_state["pbix_min_ret"] = 40.0
            st.session_state["pbix_min_mcap"] = 10.0
            st.session_state["pbix_min_wr"] = 60.0
            st.session_state["pbix_min_pf"] = 2.0
            st.session_state["pbix_min_sig"] = 3
            st.session_state["pbix_max_twc"] = 75.0
            st.session_state["pbix_top_n_mode"] = "All Passing Stocks (No Limit)"
            st.session_state["pbix_lj_top_n_sel"] = "All Filtered P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "Composite Score (Return × WR^1.5)"
    with pre_c3:
        if st.button("🔥 Top 10 Walk-Forward (P1 → P2, WR>=60%, Sig>=4, No Cap)", use_container_width=True):
            st.session_state["pbix_min_ret"] = 0.0
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_min_wr"] = 60.0
            st.session_state["pbix_min_pf"] = 0.0
            st.session_state["pbix_min_sig"] = 4
            st.session_state["pbix_max_twc"] = 65.0
            st.session_state["pbix_top_n_mode"] = "Top 10 Stocks"
            st.session_state["pbix_lj_top_n_sel"] = "Top 10 P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "Composite Score (Return × WR^1.5)"
            st.session_state["pbix_screener_window_mode"] = "Page 2 Period 1 Window Only (Out-of-Sample P1 → P2)"
    with pre_c4:
        if st.button("🌊 Wave-Aware Fresh 6M Trend (No P1 ST, Reset + <=1 Trade)", use_container_width=True):
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_top_n_mode"] = "Top 10 Stocks"
            st.session_state["pbix_lj_top_n_sel"] = "Top 10 P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "🌊 Wave-Aware Fresh 6M Trend (Price > EMA200 + 12M Reset, No P1 ST)"
            st.session_state["pbix_lj_p1_filter_sel"] = "🌊 Wave-Aware Fresh 6M Trend (No P1 ST, 12M Reset + <=1 Wave Trade)"
            st.session_state["pbix_screener_window_mode"] = "Page 2 Period 1 Window Only (Out-of-Sample P1 → P2)"
    with pre_c5:
        if st.button("🔄 Show All Stocks (Reset)", use_container_width=True):
            st.session_state["pbix_min_ret"] = -100.0
            st.session_state["pbix_min_mcap"] = 0.0
            st.session_state["pbix_min_wr"] = 0.0
            st.session_state["pbix_min_pf"] = 0.0
            st.session_state["pbix_min_sig"] = 1
            st.session_state["pbix_max_twc"] = 100.0
            st.session_state["pbix_top_n_mode"] = "All Passing Stocks (No Limit)"
            st.session_state["pbix_lj_top_n_sel"] = "All Filtered P1 Stocks"
            st.session_state["pbix_rank_by_mode"] = "Composite Score (Return × WR^1.5)"

    # Instant-response Top-N & Ranking controls (kept outside batch form so selecting Top 10 updates Page 1 & Page 2 immediately)
    topn_c1, topn_c2, topn_c3 = st.columns([1.15, 1.35, 1.5])
    with topn_c1:
        pbix_top_n_mode = st.selectbox(
            "🏅 Top-N Stock Limit (Applies to Page 1 & Page 2)",
            options=[
                "All Passing Stocks (No Limit)",
                "Top 5 Stocks",
                "Top 10 Stocks",
                "Top 15 Stocks",
                "Top 20 Stocks",
                "Top 30 Stocks",
            ],
            key="pbix_top_n_mode",
            on_change=_sync_step1_top_n_to_p2,
            help="Keep only the Top N highest-ranked stocks (e.g., Top 10). Immediately updates both PBIX Page 1 and PBIX Page 2.",
        )
    with topn_c2:
        pbix_rank_by_mode = st.selectbox(
            "📐 Top-N Ranking Metric / Selection Mode",
            options=[
                "Composite Score (Return × WR^1.5)",
                "🌊 Wave-Aware Fresh 6M Trend (Price > EMA200 + 12M Reset, No P1 ST)",
                "Cumulative Return (%)",
                "Win Rate (%)",
                "Profit Factor",
            ],
            key="pbix_rank_by_mode",
            help=(
                "Choose '🌊 Wave-Aware Fresh 6M Trend' to select stocks using pure Daily Price + EMA200 structure "
                "(Fresh 6M trend after a 12M EMA200 reset, with <=1 wave trade used) without relying on P1 Supertrend win rate or return."
            ),
        )
    with topn_c3:
        pbix_screener_window_mode = st.selectbox(
            "📅 Stock Screening & Ranking Date Window",
            options=[
                "Page 1 Date Window (Start → End)",
                "Page 2 Period 1 Window Only (Out-of-Sample P1 → P2)",
                "Full Dataset (All Dates)",
            ],
            key="pbix_screener_window_mode",
            help=(
                "Controls which date range is used to evaluate Step 1 filters & Top-N ranking. "
                "Choose 'Page 2 Period 1 Window Only' to select the Top 10 stocks strictly inside Period 1 and test them out-of-sample in Period 2."
            ),
        )

    sec_opts_pbix = sorted(active_df["sector"].dropna().astype(str).unique().tolist()) if "sector" in active_df.columns else []

    filter_ctx = st.form("pbix_batch_filters_form") if pbix_batch_mode else st.container()
    with filter_ctx:
        sc1, sc2, sc3, sc4, sc5, sc6 = st.columns(6)
        with sc1:
            pbix_min_ret = st.slider(
                "Min Cumul. Return (%)",
                min_value=-100.0,
                max_value=300.0,
                step=5.0,
                key="pbix_min_ret",
                help="Power BI Report Filter: Ticker Cumulative Return > 80%.",
            )
        with sc2:
            pbix_min_wr = st.slider(
                "Min Win Rate (%)",
                min_value=0.0,
                max_value=100.0,
                step=5.0,
                key="pbix_min_wr",
                help="Power BI Win Rate Filter table threshold (Win Rate_S%).",
            )
        with sc3:
            pbix_min_pf = st.slider(
                "Min Profit Factor",
                min_value=0.0,
                max_value=6.0,
                step=0.1,
                key="pbix_min_pf",
                help="Power BI Profit Factor Filter table threshold (Gross Wins / Gross Losses).",
            )
        with sc4:
            pbix_min_mcap = st.slider(
                "Min Market Cap ($B USD)",
                min_value=0.0,
                max_value=250.0,
                step=5.0,
                key="pbix_min_mcap",
                help=(
                    "Point-in-Time Historical Market Cap filter: evaluates Historical Share Price(t) × Split-Adjusted Shares Outstanding "
                    "at the active screening date window (no lookahead bias from today's market cap)."
                ),
            )
        with sc5:
            pbix_min_sig = st.slider(
                "Min Signals / Stock",
                min_value=1,
                max_value=15,
                step=1,
                key="pbix_min_sig",
                help="Minimum trade signals required per ticker to avoid 1-trade flukes.",
            )
        with sc6:
            pbix_max_twc = st.slider(
                "Max Top-Win Share (%)",
                min_value=20.0,
                max_value=100.0,
                step=5.0,
                key="pbix_max_twc",
                help="Caps Top Win Contribution_S % so single-outlier-trade flukes can be excluded.",
            )

        pbix_sectors = st.multiselect(
            "Filter Sectors (Optional)",
            options=sec_opts_pbix,
            default=[],
            key="pbix_sector_multiselect",
        )

        st.markdown("---")
        st.markdown("#### 2️⃣ Step 2: Date Windows (Yearly Return Start Date & PBIX Page 2 Split Ranges) & Portfolio Sizing")

        yr_c1, yr_c2, yr_c4, yr_c5 = st.columns([1.15, 1.15, 1.0, 1.1])
        with yr_c1:
            pbix_yr_start_dt = st.date_input(
                "Page 1 Yearly Return Start Date",
                value=default_yr_start,
                min_value=min_sig_date,
                max_value=max_sig_date,
                key=f"pbix_yr_start_{min_sig_date}_{max_sig_date}",
                help="Sets the starting date for the Yearly Return table & Compounded Line ($) so earlier years are excluded.",
            )
        with yr_c2:
            pbix_yr_end_dt = st.date_input(
                "Page 1 Yearly Return End Date",
                value=max_sig_date,
                min_value=min_sig_date,
                max_value=max_sig_date,
                key=f"pbix_yr_end_{min_sig_date}_{max_sig_date}",
                help="Sets the ending date for Page 1 Yearly Return & Compounded Line ($).",
            )
        with yr_c4:
            pbix_init_cap = st.number_input(
                "Initial Capital ($)",
                min_value=100.0,
                max_value=1_000_000.0,
                value=10000.0,
                step=1000.0,
                key="pbix_init_cap",
            )
        with yr_c5:
            pbix_alloc_pct = st.slider(
                "Sleeve Exposure (%)",
                min_value=10,
                max_value=100,
                value=100,
                step=10,
                key="pbix_sleeve_exposure_pct",
                help="Each selected stock gets an equal capital sleeve ($Initial / N stocks); 100% invests the full stock sleeve on each signal.",
            )

        sp_c1, sp_c2, sp_c3, sp_c4, sp_c5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.4])
        with sp_c1:
            p1_start_dt = st.date_input(
                "Page 2 Period 1 Start",
                value=default_p1_start,
                min_value=min_sig_date,
                max_value=max_sig_date,
                key=f"pbix_p1_start_{min_sig_date}_{max_sig_date}",
                help="Start date of Period 1 on PBIX Page 2 (prevents taking all ancient years before this date).",
            )
        with sp_c2:
            p1_end_dt = st.date_input(
                "Page 2 Period 1 End",
                value=max(p1_start_dt, default_p1_end),
                min_value=min_sig_date,
                max_value=max_sig_date,
                key=f"pbix_p1_end_{min_sig_date}_{max_sig_date}",
                help="End/Cutoff date of Period 1 on PBIX Page 2 (e.g., 2021-01-01).",
            )
        with sp_c3:
            auto_p2_min = min(max_sig_date, p1_end_dt + timedelta(days=1))
            p2_start_dt = st.date_input(
                "Page 2 Period 2 Start",
                value=max(auto_p2_min, default_p2_start) if default_p2_start >= p1_end_dt else auto_p2_min,
                min_value=min_sig_date,
                max_value=max_sig_date,
                key=f"pbix_p2_start_{min_sig_date}_{max_sig_date}",
                help="Start date of Period 2 (Out-of-Sample validation window) on PBIX Page 2.",
            )
        with sp_c4:
            p2_end_dt = st.date_input(
                "Page 2 Period 2 End",
                value=max(p2_start_dt, default_p2_end),
                min_value=min_sig_date,
                max_value=max_sig_date,
                key=f"pbix_p2_end_{min_sig_date}_{max_sig_date}",
                help="End date of Period 2 on PBIX Page 2.",
            )
        with sp_c5:
            require_both_periods = st.checkbox(
                "✅ Keep Only Stocks Profitable & >=50% WR in BOTH P1 & P2",
                value=False,
                key="pbix_req_both_periods",
                help="Restricts candidates to stocks achieving >0% return and >=50% win rate inside BOTH [Period 1 Start..End] and [Period 2 Start..End].",
            )

        if pbix_batch_mode:
            st.form_submit_button("🚀 Apply Filters & Refresh Page 1 & Page 2", type="primary", use_container_width=True)

    pbix_yr_start_str = pbix_yr_start_dt.strftime("%Y-%m-%d")
    pbix_yr_end_str = pbix_yr_end_dt.strftime("%Y-%m-%d")
    p1_start_str = p1_start_dt.strftime("%Y-%m-%d")
    p1_end_str = p1_end_dt.strftime("%Y-%m-%d")
    p2_start_str = p2_start_dt.strftime("%Y-%m-%d")
    p2_end_str = p2_end_dt.strftime("%Y-%m-%d")

    top_n_map = {
        "All Passing Stocks (No Limit)": None,
        "Top 5 Stocks": 5,
        "Top 10 Stocks": 10,
        "Top 15 Stocks": 15,
        "Top 20 Stocks": 20,
        "Top 30 Stocks": 30,
    }
    pbix_top_n_val = top_n_map.get(pbix_top_n_mode, None)

    rank_by_map = {
        "Composite Score (Return × WR^1.5)": "composite_score",
        "Cumulative Return (%)": "target_return",
        "Win Rate (%)": "win_rate",
        "Profit Factor": "profit_factor",
    }
    pbix_rank_by_val = rank_by_map.get(pbix_rank_by_mode, "composite_score")

    # Cache windowed base_df & pre-aggregated ticker summary so slider changes run in <1ms!
    win_cache_key = (
        current_signature,
        ret_col,
        pbix_screener_window_mode,
        pbix_yr_start_str,
        pbix_yr_end_str,
        p1_start_str,
        p1_end_str,
    )
    if st.session_state.get("_pbix_win_cache_key") != win_cache_key:
        _dt_ser = active_df["_dt"] if "_dt" in active_df.columns else pd.to_datetime(active_df["signal_date"], errors="coerce")
        _p1_yr_df = active_df.loc[
            (_dt_ser >= pd.to_datetime(pbix_yr_start_str)) & (_dt_ser <= pd.to_datetime(pbix_yr_end_str))
        ]
        _p1_yr_all_t = compute_pbix_group_summary(_p1_yr_df, group_cols=["ticker"], return_col=ret_col)
        if "Page 1 Date Window" in pbix_screener_window_mode:
            _w_base_df = _p1_yr_df
            _w_all_t = _p1_yr_all_t
        elif "Page 2 Period 1 Window Only" in pbix_screener_window_mode:
            _w_base_df = active_df.loc[
                (_dt_ser >= pd.to_datetime(p1_start_str)) & (_dt_ser <= pd.to_datetime(p1_end_str))
            ]
            _w_all_t = compute_pbix_group_summary(_w_base_df, group_cols=["ticker"], return_col=ret_col)
        else:
            _w_base_df = active_df
            _w_all_t = pbix_all_tickers_df
        st.session_state["_pbix_win_cache_key"] = win_cache_key
        st.session_state["_pbix_win_base_df"] = _w_base_df
        st.session_state["_pbix_win_all_tickers_df"] = _w_all_t
        st.session_state["_pbix_p1_yr_df"] = _p1_yr_df
        st.session_state["_pbix_p1_yr_all_t"] = _p1_yr_all_t

    pbix_base_df = st.session_state["_pbix_win_base_df"]
    pbix_window_all_tickers_df = st.session_state["_pbix_win_all_tickers_df"]
    pbix_page1_window_df = st.session_state.get("_pbix_p1_yr_df", pbix_base_df)
    pbix_page1_window_all_t = st.session_state.get("_pbix_p1_yr_all_t", pbix_window_all_tickers_df)

    is_wave_aware_mode = "Wave-Aware" in pbix_rank_by_mode
    wave_candidates_df = pd.DataFrame()

    if is_wave_aware_mode:
        wave_cutoff_str = (
            p1_end_str
            if "Page 2 Period 1 Window Only" in pbix_screener_window_mode
            else pbix_yr_end_str
        )
        wave_cache_key = (
            current_signature,
            wave_cutoff_str,
            tuple(pbix_sectors) if pbix_sectors else (),
            float(pbix_min_mcap),
            pbix_top_n_val,
        )
        if st.session_state.get("_pbix_wave_cache_key") != wave_cache_key:
            st.session_state["_pbix_wave_candidates_df"] = compute_wave_aware_candidates(
                price_dict=price_dict,
                signals_df=active_df,
                cutoff_date=wave_cutoff_str,
                sectors=pbix_sectors if pbix_sectors else None,
                min_market_cap_b=float(pbix_min_mcap),
                min_last_6m_ret=15.0,
                min_pct_above_ema200_6m=70.0,
                max_prior_12m_above_ema200=55.0,
                max_wave_trades_used=1,
                top_n=pbix_top_n_val,
            )
            st.session_state["_pbix_wave_cache_key"] = wave_cache_key
        wave_candidates_df = st.session_state.get("_pbix_wave_candidates_df", pd.DataFrame())
        candidate_tickers = wave_candidates_df["ticker"].tolist() if not wave_candidates_df.empty else []
        screened_tickers_df = wave_candidates_df.copy()
    else:
        # Screen without top_n first so require_both_periods (if checked) filters before taking Top N
        screened_tickers_df, _ = screen_pbix_stocks(
            pbix_base_df,
            return_col=ret_col,
            min_cum_return=pbix_min_ret,
            min_win_rate=pbix_min_wr,
            min_profit_factor=pbix_min_pf,
            min_market_cap_b=pbix_min_mcap,
            min_signals=pbix_min_sig,
            max_top_win_contrib=pbix_max_twc,
            sectors=pbix_sectors if pbix_sectors else None,
            precomputed_all_tickers_df=pbix_window_all_tickers_df,
        )

        if not screened_tickers_df.empty:
            screened_tickers_df = screened_tickers_df.copy()
            if "composite_score" not in screened_tickers_df.columns:
                _c_arr = screened_tickers_df["target_return"].to_numpy(dtype=float)
                _w_arr = screened_tickers_df["win_rate"].to_numpy(dtype=float)
                screened_tickers_df["composite_score"] = np.round(
                    np.where(_c_arr > 0.0, _c_arr * np.power(np.maximum(_w_arr, 0.0) / 100.0, 1.5), _c_arr), 2
                )

            if require_both_periods:
                pre_split_check = compute_pbix_split_period_comparison(
                    active_df.loc[active_df["ticker"].isin(screened_tickers_df["ticker"].tolist())],
                    return_col=ret_col,
                    initial_capital=float(pbix_init_cap),
                    alloc_pct=float(pbix_alloc_pct),
                    p1_start=p1_start_str,
                    p1_end=p1_end_str,
                    p2_start=p2_start_str,
                    p2_end=p2_end_str,
                )["combined_tickers"]
                if not pre_split_check.empty:
                    both_ok = set(pre_split_check.loc[pre_split_check["both_high_winrate"], "ticker"].tolist())
                    screened_tickers_df = screened_tickers_df[screened_tickers_df["ticker"].isin(both_ok)].copy()

            # Sort by chosen ranking metric & strictly slice Top N (e.g. Top 10)
            if pbix_rank_by_val == "composite_score":
                screened_tickers_df.sort_values(by=["composite_score", "win_rate", "target_return"], ascending=[False, False, False], inplace=True)
            elif pbix_rank_by_val == "win_rate":
                screened_tickers_df.sort_values(by=["win_rate", "target_return", "composite_score"], ascending=[False, False, False], inplace=True)
            elif pbix_rank_by_val == "profit_factor":
                screened_tickers_df.sort_values(by=["profit_factor", "target_return", "win_rate"], ascending=[False, False, False], inplace=True)
            else:
                screened_tickers_df.sort_values(by=["target_return", "win_rate", "composite_score"], ascending=[False, False, False], inplace=True)

            if pbix_top_n_val is not None and int(pbix_top_n_val) > 0:
                screened_tickers_df = screened_tickers_df.head(int(pbix_top_n_val)).reset_index(drop=True)

        candidate_tickers = screened_tickers_df["ticker"].tolist() if not screened_tickers_df.empty else []

    total_denom_tickers = len(pbix_window_all_tickers_df) if not pbix_window_all_tickers_df.empty else len(pbix_all_tickers_df)
    if not candidate_tickers:
        st.warning(
            f"No stocks out of **{total_denom_tickers}** active tickers matched the current screening thresholds & date range. "
            "Try clicking **🔄 Show All Stocks (Reset)**, adjusting the **Start/End Dates**, or lowering **Min Cumul. Return (%)** / **Min Market Cap ($B)**."
        )
        return

    if is_wave_aware_mode and not wave_candidates_df.empty:
        wave_cutoff_lbl = p1_end_str if "Page 2 Period 1 Window Only" in pbix_screener_window_mode else pbix_yr_end_str
        with st.expander(
            f"🌊 Wave-Aware Price Trend Shortlist as of {wave_cutoff_lbl} ({len(wave_candidates_df)} Stocks — Fresh 6M Trend + Prior 12M EMA200 Reset + <=1 Wave Trade Used)",
            expanded=True,
        ):
            st.caption(
                "**Pure Price & Wave State Selection (Zero P1 Supertrend Reliance):** "
                "Requires `Close & EMA50 > EMA200`, `Last 6M Return >= +15%`, `Last 6M Days > EMA200 >= 70%`, "
                "`Prior 12M Days > EMA200 <= 55%` (true EMA200 reset), and `Wave Trades Used <= 1` (not exhausted)."
            )
            wave_disp = wave_candidates_df.rename(
                columns={
                    "ticker": "Ticker",
                    "name": "Company",
                    "sector": "Sector",
                    "market_cap_b": "Hist Market Cap ($B)",
                    "ret_last_6m": "Last 6M Return (%)",
                    "pct_above_200_last_6m": "Last 6M Days > EMA200 (%)",
                    "pct_above_200_prior_12m": "Prior 12M Days > EMA200 (%)",
                    "er_last_6m": "Efficiency Ratio (6M)",
                    "wave_trades_used": "Wave Trades Used",
                    "last_ema200_reset_date": "Last EMA200 Reset Date",
                    "wave_trend_score": "Wave Trend Score",
                }
            )
            wave_cols = [
                c for c in [
                    "Ticker", "Company", "Sector", "Hist Market Cap ($B)",
                    "Last 6M Return (%)", "Last 6M Days > EMA200 (%)", "Prior 12M Days > EMA200 (%)",
                    "Wave Trades Used", "Last EMA200 Reset Date", "Efficiency Ratio (6M)", "Wave Trend Score"
                ]
                if c in wave_disp.columns
            ]
            st.dataframe(wave_disp[wave_cols], use_container_width=True, hide_index=True)

    slicer_sig = "_".join(candidate_tickers[:12]) + f"_{len(candidate_tickers)}"
    with st.expander(
        f"🎯 Ticker Slicer & Portfolio Shortlist ({len(candidate_tickers)} / {total_denom_tickers} Stocks Selected) — Click to Refine or Copy Tickers",
        expanded=False,
    ):
        selected_pbix_tickers = st.multiselect(
            "Active Selected Tickers (Uncheck any stock to exclude it from Matrices, KPI Cards & Compounded Curves):",
            options=candidate_tickers,
            default=candidate_tickers,
            key=f"pbix_ticker_slicer_{slicer_sig}",
        )
        if selected_pbix_tickers:
            st.caption("📋 **Copyable Shortlisted Ticker Basket** (paste directly into *Custom Ticker List* or TradingView):")
            st.code(", ".join(selected_pbix_tickers), language="text")
    if not selected_pbix_tickers:
        selected_pbix_tickers = candidate_tickers

    sel_set = set(selected_pbix_tickers)
    pbix_df = pbix_page1_window_df.loc[pbix_page1_window_df["ticker"].isin(sel_set)]
    pbix_full_sel_df = active_df.loc[active_df["ticker"].isin(sel_set)]
    pbix_sel_ticker_summary = pbix_page1_window_all_t.loc[
        pbix_page1_window_all_t["ticker"].isin(sel_set)
    ].copy()
    if not pbix_sel_ticker_summary.empty and "composite_score" not in pbix_sel_ticker_summary.columns:
        _c_a = pbix_sel_ticker_summary["target_return"].to_numpy(dtype=float)
        _w_a = pbix_sel_ticker_summary["win_rate"].to_numpy(dtype=float)
        pbix_sel_ticker_summary["composite_score"] = np.round(
            np.where(_c_a > 0.0, _c_a * np.power(np.maximum(_w_a, 0.0) / 100.0, 1.5), _c_a), 2
        )
    pbix_sel_ticker_summary.reset_index(drop=True, inplace=True)

    # Cache Yearly Compounding + Split-Period results keyed by selected portfolio & dates
    sel_tuple = tuple(selected_pbix_tickers)
    yr_comp_key = (current_signature, ret_col, sel_tuple, float(pbix_init_cap), float(pbix_alloc_pct), pbix_yr_start_str, pbix_yr_end_str)
    if st.session_state.get("_pbix_yr_comp_key") != yr_comp_key:
        st.session_state["_pbix_yr_comp_res"] = compute_pbix_yearly_compounded(
            pbix_full_sel_df,
            return_col=ret_col,
            initial_capital=float(pbix_init_cap),
            alloc_pct=float(pbix_alloc_pct),
            start_date=pbix_yr_start_str,
            end_date=pbix_yr_end_str,
            portfolio_tickers=selected_pbix_tickers,
        )
        st.session_state["_pbix_yr_comp_key"] = yr_comp_key
    pbix_yearly_df, pbix_trade_curve_df = st.session_state["_pbix_yr_comp_res"]

    split_comp_key = (
        current_signature,
        ret_col,
        sel_tuple,
        float(pbix_init_cap),
        float(pbix_alloc_pct),
        p1_start_str,
        p1_end_str,
        p2_start_str,
        p2_end_str,
        is_wave_aware_mode,
    )
    if st.session_state.get("_pbix_split_comp_key") != split_comp_key:
        _anchor_df = (
            wave_candidates_df[wave_candidates_df["ticker"].isin(sel_set)]
            if is_wave_aware_mode and not wave_candidates_df.empty
            else None
        )
        st.session_state["_pbix_split_comp_res"] = compute_pbix_split_period_comparison(
            pbix_full_sel_df,
            return_col=ret_col,
            initial_capital=float(pbix_init_cap),
            alloc_pct=float(pbix_alloc_pct),
            p1_start=p1_start_str,
            p1_end=p1_end_str,
            p2_start=p2_start_str,
            p2_end=p2_end_str,
            anchor_tickers_df=_anchor_df,
        )
        st.session_state["_pbix_split_comp_key"] = split_comp_key
    pbix_split = st.session_state["_pbix_split_comp_res"]

    # Fast Vectorized Power BI Matrix Row Color_S conditional formatting (<1ms)
    def _style_pbix_matrix(mat_df: pd.DataFrame, format_map: dict):
        if mat_df.empty:
            return mat_df
        tiers_arr = (
            mat_df["quality_tier"].to_numpy(dtype=str)
            if "quality_tier" in mat_df.columns
            else np.full(len(mat_df), "Profitable / Concentrated", dtype=object)
        )
        disp_df = mat_df.drop(columns=["quality_tier"], errors="ignore")
        color_cols = [
            c for c in ["Cumul. Return (%)", "target_return", "Win Rate_S%", "win_rate", "Top Win Contrib %", "top_win_contribution"]
            if c in disp_df.columns
        ]
        css_col = np.where(
            tiers_arr == "Consistent Winner",
            "background-color: rgba(22, 101, 52, 0.55); color: #86efac; font-weight: 600;",
            np.where(
                tiers_arr == "Profitable / Concentrated",
                "background-color: rgba(30, 58, 138, 0.45); color: #bae6fd;",
                "background-color: rgba(127, 29, 29, 0.55); color: #fca5a5;",
            ),
        )

        def _row_colors(row_idx_df: pd.DataFrame) -> pd.DataFrame:
            styles = pd.DataFrame("", index=row_idx_df.index, columns=row_idx_df.columns)
            for c_name in color_cols:
                styles[c_name] = css_col
            return styles

        return disp_df.style.apply(_row_colors, axis=None).format(format_map, na_rep="N/A")

    # Overall Portfolio KPI Strip
    p_rets = pd.to_numeric(pbix_df[ret_col], errors="coerce").dropna().to_numpy(dtype=float)
    p_wins = p_rets[p_rets > 0]
    p_losses = p_rets[p_rets < 0]
    p_wr = (len(p_wins) / len(p_rets) * 100.0) if len(p_rets) > 0 else 0.0
    p_sum = float(np.sum(p_rets)) if len(p_rets) > 0 else 0.0
    p_pf = (float(np.sum(p_wins)) / abs(float(np.sum(p_losses)))) if len(p_losses) > 0 else (99.0 if len(p_wins) > 0 else 0.0)
    p_final_eq = float(pbix_yearly_df["compounded_equity"].iloc[-1]) if not pbix_yearly_df.empty else float(pbix_init_cap)

    pk1, pk2, pk3, pk4, pk5, pk6 = st.columns(6)
    with pk1:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Selected Stocks</div>
                <div class="metric-value blue-color">{len(selected_pbix_tickers)} / {total_denom_tickers}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with pk2:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Total Signals</div>
                <div class="metric-value blue-color">{len(p_rets):,}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with pk3:
        wr_cls = "win-color" if p_wr >= 55 else ("gold-color" if p_wr >= 45 else "loss-color")
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Win Rate_S%</div>
                <div class="metric-value {wr_cls}">{p_wr:.1f}%</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with pk4:
        sum_cls = "win-color" if p_sum >= 0 else "loss-color"
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Sum of target_return</div>
                <div class="metric-value {sum_cls}">{p_sum:+.1f}%</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with pk5:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Profit Factor</div>
                <div class="metric-value gold-color">{p_pf:.2f}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with pk6:
        eq_cls = "win-color" if p_final_eq >= pbix_init_cap else "loss-color"
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Compounded Equity ($)</div>
                <div class="metric-value {eq_cls}">${p_final_eq:,.0f}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    pbix_sub1, pbix_sub2, pbix_sub_ema, pbix_sub3 = st.tabs([
        "📊 PBIX Page 1: Matrix & Yearly Compounding",
        "⚖️ PBIX Page 2: Bounded Split Validator",
        "📏 PBIX Page 3: Entry Price vs. EMA 200 & Trade-Level Analysis",
        "🎯 Stock Quadrant & Export Basket",
    ])

    # ---- SUB-TAB 1: REPLICA OF PBIX PAGE 1 ----
    with pbix_sub1:
        ctrl_m1, ctrl_m2, ctrl_m3 = st.columns([1.3, 1.3, 1.4])
        with ctrl_m1:
            hierarchy_mode = st.selectbox(
                "Matrix Row Hierarchy (Drilldown Level):",
                options=[
                    "Sector → Industry → Ticker (Full PBIX Hierarchy)",
                    "Ticker Summary Only",
                    "Sector → Industry Rollup",
                    "Sector Rollup Only",
                ],
                index=0,
                key="pbix_hierarchy_mode",
            )
        with ctrl_m2:
            pbix_sort_col = st.selectbox(
                "Sort Matrix By:",
                options=[
                    "Composite Score (Return × WR^1.5) [High → Low]",
                    "Cumul. Return (%) [High → Low]",
                    "Win Rate_S% [High → Low]",
                    "Top Win Contrib % [High → Low (PBIX Default)]",
                    "Top Win Contrib % [Low → High (Most Consistent)]",
                    "Profit Factor [High → Low]",
                ],
                index=0,
                key="pbix_sort_col",
            )
        with ctrl_m3:
            curve_granularity = st.radio(
                "Compounded Line ($) X-Axis:",
                options=["Yearly (PBIX signal_date Year)", "Trade-by-Trade Chronological"],
                horizontal=True,
                key="pbix_curve_gran",
            )

        if hierarchy_mode == "Ticker Summary Only":
            p1_main_mat = pbix_sel_ticker_summary.copy()
        else:
            if hierarchy_mode == "Sector → Industry → Ticker (Full PBIX Hierarchy)":
                grp_cols = ["sector", "industry", "ticker"]
            elif hierarchy_mode == "Sector → Industry Rollup":
                grp_cols = ["sector", "industry"]
            else:
                grp_cols = ["sector"]
            p1_main_mat = compute_pbix_group_summary(pbix_df, group_cols=grp_cols, return_col=ret_col)

        if not p1_main_mat.empty:
            if "Composite Score" in pbix_sort_col and "composite_score" in p1_main_mat.columns:
                p1_main_mat.sort_values(by=["composite_score", "win_rate", "target_return"], ascending=[False, False, False], inplace=True)
            elif "Top Win Contrib % [High → Low" in pbix_sort_col:
                p1_main_mat.sort_values(by=["top_win_contribution", "target_return"], ascending=[False, False], inplace=True)
            elif "Top Win Contrib % [Low → High" in pbix_sort_col:
                p1_main_mat.sort_values(by=["top_win_contribution", "target_return"], ascending=[True, False], inplace=True)
            elif "Win Rate_S%" in pbix_sort_col:
                p1_main_mat.sort_values(by=["win_rate", "target_return"], ascending=[False, False], inplace=True)
            elif "Profit Factor" in pbix_sort_col:
                p1_main_mat.sort_values(by=["profit_factor", "target_return"], ascending=[False, False], inplace=True)
            else:
                p1_main_mat.sort_values(by=["target_return", "win_rate"], ascending=[False, False], inplace=True)

        st.caption(
            "🎨 **Matrix Row Color Legend (`Matrix Row Color_S`)**: "
            "🟢 **Green (`Consistent Winner`)** = Cumul. Return > 0%, Win Rate ≥ 60%, Signals ≥ 2, Top Win Share ≤ 75% | "
            "🔵 **Blue (`Profitable / Concentrated`)** = Cumul. Return > 0% (moderate WR or single big outlier trade) | "
            "🔴 **Red (`Weak / Unprofitable`)** = Cumul. Return ≤ 0%"
        )

        col_mat_left, col_yr_right = st.columns([2.65, 1.05])
        with col_mat_left:
            st.markdown("##### 📋 Sector / Industry / Stock Performance Matrix (`pivotTable`)")
            if not p1_main_mat.empty:
                rename_p1 = {
                    "sector": "Sector",
                    "industry": "Industry",
                    "ticker": "Ticker",
                    "name": "Company",
                    "composite_score": "Score (Ret×WR^1.5)",
                    "target_return": "Cumul. Return (%)",
                    "total_signal": "total_signal",
                    "win_rate": "Win Rate_S%",
                    "top_win_contribution": "Top Win Contrib %",
                    "profit_factor": "Profit Factor",
                    "mean_return": "Avg Trade (%)",
                    "max_win": "Max Win (%)",
                    "market_cap_b": "Mkt Cap ($B)",
                }
                ordered_p1_cols = [
                    c for c in [
                        "sector", "industry", "ticker", "name",
                        "composite_score", "target_return", "total_signal", "win_rate", "top_win_contribution",
                        "profit_factor", "mean_return", "max_win", "market_cap_b", "quality_tier"
                    ]
                    if c in p1_main_mat.columns
                ]
                disp_p1 = p1_main_mat[ordered_p1_cols].rename(columns=rename_p1).reset_index(drop=True)
                fmt_p1 = {
                    "Score (Ret×WR^1.5)": "{:+.1f}",
                    "Cumul. Return (%)": "{:+.2f}%",
                    "Win Rate_S%": "{:.1f}%",
                    "Top Win Contrib %": "{:.1f}%",
                    "Profit Factor": "{:.2f}",
                    "Avg Trade (%)": "{:+.2f}%",
                    "Max Win (%)": "{:+.2f}%",
                    "Mkt Cap ($B)": "${:,.1f}B",
                }
                st.dataframe(
                    _style_pbix_matrix(disp_p1, fmt_p1),
                    use_container_width=True,
                    height=440,
                    hide_index=True,
                )

        with col_yr_right:
            st.markdown(f"##### 📅 Yearly Return (`{pbix_yr_start_str}` → `{pbix_yr_end_str}`)")
            if not pbix_yearly_df.empty:
                yr_table = pbix_yearly_df[pbix_yearly_df["total_signal"] > 0][
                    ["year", "total_signal", "win_rate", "sum_return", "compounded_equity"]
                ].rename(
                    columns={
                        "year": "signal_date Year",
                        "total_signal": "Signals",
                        "win_rate": "Win Rate %",
                        "sum_return": "Sum of target_return",
                        "compounded_equity": "Equity ($)",
                    }
                )
                st.dataframe(
                    yr_table.style.background_gradient(subset=["Sum of target_return"], cmap="RdYlGn")
                    .format({
                        "Win Rate %": "{:.1f}%",
                        "Sum of target_return": "{:+.2f}%",
                        "Equity ($)": "${:,.0f}",
                    }),
                    use_container_width=True,
                    height=440,
                    hide_index=True,
                )

        fig_comp_p1 = create_compounded_equity_plotly(
            yearly_df=pbix_yearly_df,
            trade_curve_df=pbix_trade_curve_df,
            title=f"Compounded Line ($)_S [{pbix_yr_start_str} → {pbix_yr_end_str}] — Start ${pbix_init_cap:,.0f} @ {pbix_alloc_pct}% Alloc",
            initial_capital=float(pbix_init_cap),
            granularity="yearly" if "Yearly" in curve_granularity else "trade",
            height=390,
        )
        st.plotly_chart(fig_comp_p1, use_container_width=True)

        with st.expander(f"🔍 Drill Down to Individual Ticker → Signal Date Trades ({len(pbix_df):,} trades)"):
            if st.checkbox("Load individual trade-level table", value=False, key="pbix_lazy_drill_trades"):
                drill_cols = [
                    c for c in [
                        "sector", "industry", "ticker", "name", "signal_date", "side",
                        "trade_count_in_wave", "days_below_ema200_before_cross",
                        "entry_price", "target_outcome", ret_col, "target_days", "target_exit_date"
                    ]
                    if c in pbix_df.columns
                ]
                st.dataframe(
                    pbix_df[drill_cols].sort_values(by=["ticker", "signal_date"], ascending=[True, False]),
                    use_container_width=True,
                    hide_index=True,
                )

    # ---- SUB-TAB 2: REPLICA OF PBIX PAGE 2 (SPLIT-PERIOD OUT-OF-SAMPLE VALIDATOR) ----
    with pbix_sub2:
        st.markdown(
            f"##### ⚖️ Bounded Split-Period Stability Test: **Period 1 (`{p1_start_str}` → `{p1_end_str}`)** vs. **Period 2 (`{p2_start_str}` → `{p2_end_str}`)**"
        )

        lj_c1, lj_c2, lj_c3, lj_c4 = st.columns([1.25, 1.35, 0.85, 1.05])
        with lj_c1:
            lj_scope = st.radio(
                "Period 1 Portfolio Scope:",
                options=[
                    "📋 Current Shortlisted Stocks (Step 1 Selection)",
                    "🌐 All Period 1 Stocks in Universe (No Period 2 Lookahead)",
                ],
                index=0,
                key="pbix_lj_scope_radio",
                help="Choose 'All Period 1 Stocks in Universe' to screen Period 1 winners directly on Page 2 without any Period 2 lookahead.",
            )
        with lj_c2:
            lj_p1_filter = st.selectbox(
                "Filter Period 1 Rows:",
                options=[
                    "All Period 1 Stocks (With ≥1 P1 Signal)",
                    "🌊 Wave-Aware Fresh 6M Trend (No P1 ST, 12M Reset + <=1 Wave Trade)",
                    "🔥 Top 10 P1 Walk-Forward Rule (P1 WR ≥ 60%, P1 Signals ≥ 4, TopWin ≤ 65%)",
                    "⚡ Top 10 P1 2Y Rule (P1 WR ≥ 60%, P1 Signals ≥ 2, TopWin ≤ 65%)",
                    "🟢 Period 1 Winners Only (P1 Return > 0% & P1 Win Rate ≥ 50%)",
                    "🏆 Period 1 Strong Winners (P1 Return ≥ 30%, P1 WR ≥ 60%, P1 Signals ≥ 2)",
                    "🎯 Apply Step 1 Slider Thresholds to Period 1 Only",
                ],
                index=0,
                key="pbix_lj_p1_filter_sel",
                on_change=_sync_p2_rule_to_step1,
            )
        with lj_c3:
            lj_top_n_sel = st.selectbox(
                "🏅 Period 1 Top-N Limit:",
                options=[
                    "All Filtered P1 Stocks",
                    "Top 5 P1 Stocks",
                    "Top 10 P1 Stocks",
                    "Top 15 P1 Stocks",
                    "Top 20 P1 Stocks",
                    "Top 30 P1 Stocks",
                ],
                index=0,
                key="pbix_lj_top_n_sel",
                on_change=_sync_p2_top_n_to_step1,
                help="Keep only the Top N Period 1 stocks (e.g. Top 10). Automatically updates Page 2 KPIs, Matrices, Equity Curves & Page 1.",
            )
        with lj_c4:
            lj_sort_by = st.selectbox(
                "Sort Left-Joined Table By:",
                options=[
                    "Period 1 Composite Score (Return × WR^1.5)",
                    "Period 1 Return % (High → Low)",
                    "Period 2 Return % (High → Low)",
                    "Period 1 Win Rate % (High → Low)",
                    "Period 2 Win Rate % (High → Low)",
                    "Ticker (A → Z)",
                ],
                index=0,
                key="pbix_lj_sort_sel",
            )

        if "All Period 1 Stocks" in lj_scope:
            full_lj_key = (
                current_signature,
                ret_col,
                p1_start_str,
                p1_end_str,
                p2_start_str,
                p2_end_str,
                float(pbix_init_cap),
                float(pbix_alloc_pct),
                tuple(pbix_sectors) if pbix_sectors else (),
            )
            if st.session_state.get("_pbix_full_lj_key") != full_lj_key:
                _u_df = active_df[active_df["sector"].isin(pbix_sectors)] if pbix_sectors and "sector" in active_df.columns else active_df
                _u_split = compute_pbix_split_period_comparison(
                    _u_df,
                    return_col=ret_col,
                    initial_capital=float(pbix_init_cap),
                    alloc_pct=float(pbix_alloc_pct),
                    p1_start=p1_start_str,
                    p1_end=p1_end_str,
                    p2_start=p2_start_str,
                    p2_end=p2_end_str,
                )
                st.session_state["_pbix_full_lj_key"] = full_lj_key
                st.session_state["_pbix_full_lj_df"] = _u_split.get("p1_left_join_p2", pd.DataFrame())
            lj_df = st.session_state.get("_pbix_full_lj_df", pd.DataFrame()).copy()
        else:
            lj_df = pbix_split.get("p1_left_join_p2", pd.DataFrame()).copy()

        if not lj_df.empty and "p1_composite_score" not in lj_df.columns:
            _r_arr = lj_df["p1_return"].to_numpy(dtype=float)
            _w_arr = lj_df["p1_win_rate"].to_numpy(dtype=float)
            lj_df["p1_composite_score"] = np.round(
                np.where(_r_arr > 0.0, _r_arr * np.power(np.maximum(_w_arr, 0.0) / 100.0, 1.5), _r_arr), 2
            )

        auto_top10_rule = False
        if not lj_df.empty:
            if "Top 10 P1 Walk-Forward Rule" in lj_p1_filter:
                lj_df = lj_df[
                    (lj_df["p1_return"] > 0.0)
                    & (lj_df["p1_win_rate"] >= 60.0)
                    & (lj_df["p1_signals"] >= 4)
                    & (lj_df["p1_top_win_contrib"] <= 65.0)
                ]
                auto_top10_rule = True
            elif "Top 10 P1 2Y Rule" in lj_p1_filter:
                lj_df = lj_df[
                    (lj_df["p1_return"] > 0.0)
                    & (lj_df["p1_win_rate"] >= 60.0)
                    & (lj_df["p1_signals"] >= 2)
                    & (lj_df["p1_top_win_contrib"] <= 65.0)
                ]
                auto_top10_rule = True
            elif "Period 1 Winners Only" in lj_p1_filter:
                lj_df = lj_df[(lj_df["p1_return"] > 0.0) & (lj_df["p1_win_rate"] >= 50.0)]
            elif "Period 1 Strong Winners" in lj_p1_filter:
                lj_df = lj_df[
                    (lj_df["p1_return"] >= 30.0)
                    & (lj_df["p1_win_rate"] >= 60.0)
                    & (lj_df["p1_signals"] >= 2)
                ]
            elif "Apply Step 1 Slider Thresholds" in lj_p1_filter:
                lj_df = lj_df[
                    (lj_df["p1_return"] >= pbix_min_ret)
                    & (lj_df["p1_win_rate"] >= pbix_min_wr)
                    & (lj_df["p1_profit_factor"] >= pbix_min_pf)
                    & (lj_df["p1_signals"] >= pbix_min_sig)
                    & (lj_df["p1_top_win_contrib"] <= pbix_max_twc)
                ]
                if "market_cap_b" in lj_df.columns and pbix_min_mcap > 0:
                    lj_df = lj_df[lj_df["market_cap_b"].fillna(0.0) >= pbix_min_mcap]

        if not lj_df.empty:
            if is_wave_aware_mode and not wave_candidates_df.empty and "wave_trend_score" in wave_candidates_df.columns:
                _w_score_map = dict(zip(wave_candidates_df["ticker"], wave_candidates_df["wave_trend_score"]))
                lj_df["wave_trend_score"] = lj_df["ticker"].map(_w_score_map).fillna(0.0)
                lj_df["p1_composite_score"] = lj_df["wave_trend_score"]

            # First rank by P1 Composite Score (or Wave Trend Score in Wave-Aware mode) if a Top-N limit is active
            lj_top_map = {
                "All Filtered P1 Stocks": 10 if auto_top10_rule else pbix_top_n_val,
                "Top 5 P1 Stocks": 5,
                "Top 10 P1 Stocks": 10,
                "Top 15 P1 Stocks": 15,
                "Top 20 P1 Stocks": 20,
                "Top 30 P1 Stocks": 30,
            }
            eff_lj_top_n = lj_top_map.get(lj_top_n_sel, pbix_top_n_val)
            if eff_lj_top_n is not None and int(eff_lj_top_n) > 0:
                if is_wave_aware_mode and "wave_trend_score" in lj_df.columns:
                    lj_df.sort_values(by=["wave_trend_score", "p2_return"], ascending=[False, False], inplace=True)
                else:
                    lj_df.sort_values(by=["p1_composite_score", "p1_win_rate", "p1_return"], ascending=[False, False, False], inplace=True)
                lj_df = lj_df.head(int(eff_lj_top_n)).copy()

            if "Period 1 Composite Score" in lj_sort_by:
                lj_df.sort_values(by=["p1_composite_score", "p1_win_rate", "p1_return"], ascending=[False, False, False], inplace=True)
            elif "Period 2 Return %" in lj_sort_by:
                lj_df.sort_values(by=["p2_return", "p1_return"], ascending=[False, False], inplace=True)
            elif "Period 1 Win Rate %" in lj_sort_by:
                lj_df.sort_values(by=["p1_win_rate", "p1_return"], ascending=[False, False], inplace=True)
            elif "Period 2 Win Rate %" in lj_sort_by:
                lj_df.sort_values(by=["p2_win_rate", "p2_return"], ascending=[False, False], inplace=True)
            elif "Ticker" in lj_sort_by:
                lj_df.sort_values(by="ticker", ascending=True, inplace=True)
            else:
                lj_df.sort_values(by=["p1_return", "p1_win_rate"], ascending=[False, False], inplace=True)

        # Ensure Page 2 KPI Cards, Period 1 & 2 Matrices, and Compounded Equity Curves reflect the exact active Page 2 tickers!
        p2_active_tickers = lj_df["ticker"].tolist() if not lj_df.empty else selected_pbix_tickers
        st.session_state["_pbix_active_test_tickers"] = list(selected_pbix_tickers)
        st.session_state["_pbix_active_p2_tickers"] = list(p2_active_tickers)
        st.session_state["_pbix_active_yr_start"] = pbix_yr_start_str
        st.session_state["_pbix_active_yr_end"] = pbix_yr_end_str
        st.session_state["_pbix_active_p1_start"] = p1_start_str
        st.session_state["_pbix_active_p1_end"] = p1_end_str
        st.session_state["_pbix_active_p2_start"] = p2_start_str
        st.session_state["_pbix_active_p2_end"] = p2_end_str
        st.session_state["_pbix_active_window_mode"] = pbix_screener_window_mode
        if set(p2_active_tickers) != sel_set and p2_active_tickers:
            p2_dyn_key = (
                current_signature,
                ret_col,
                tuple(sorted(p2_active_tickers)),
                float(pbix_init_cap),
                float(pbix_alloc_pct),
                p1_start_str,
                p1_end_str,
                p2_start_str,
                p2_end_str,
            )
            if st.session_state.get("_pbix_p2_dyn_key") != p2_dyn_key:
                st.session_state["_pbix_p2_dyn_res"] = compute_pbix_split_period_comparison(
                    active_df.loc[active_df["ticker"].isin(set(p2_active_tickers))],
                    return_col=ret_col,
                    initial_capital=float(pbix_init_cap),
                    alloc_pct=float(pbix_alloc_pct),
                    p1_start=p1_start_str,
                    p1_end=p1_end_str,
                    p2_start=p2_start_str,
                    p2_end=p2_end_str,
                )
                st.session_state["_pbix_p2_dyn_key"] = p2_dyn_key
            page2_split = st.session_state["_pbix_p2_dyn_res"]
        else:
            page2_split = pbix_split

        p1_k = page2_split["p1_kpis"]
        p2_k = page2_split["p2_kpis"]

        sc_k1, sc_k2, sc_k3, sc_k4 = st.columns(4)
        with sc_k1:
            c1_cls = "win-color" if p1_k["win_rate"] >= 55 else ("gold-color" if p1_k["win_rate"] >= 45 else "loss-color")
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Period 1 Win Rate_S% ({len(p2_active_tickers)} Stocks | {p1_start_str} → {p1_end_str})</div>
                    <div class="metric-value {c1_cls}">{p1_k['win_rate']:.1f}%</div>
                    <div class="metric-label">{p1_k['total_signal']} signals | PF {p1_k['profit_factor']:.2f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with sc_k2:
            c2_cls = "win-color" if p2_k["win_rate"] >= 55 else ("gold-color" if p2_k["win_rate"] >= 45 else "loss-color")
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Period 2 Win Rate_S% ({len(p2_active_tickers)} Stocks | {p2_start_str} → {p2_end_str})</div>
                    <div class="metric-value {c2_cls}">{p2_k['win_rate']:.1f}%</div>
                    <div class="metric-label">{p2_k['total_signal']} signals | PF {p2_k['profit_factor']:.2f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with sc_k3:
            c3_cls = "win-color" if p1_k["sum_return"] >= 0 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Period 1 Sum Return ({p1_start_str} → {p1_end_str})</div>
                    <div class="metric-value {c3_cls}">{p1_k['sum_return']:+.1f}%</div>
                    <div class="metric-label">Final Equity: ${p1_k['final_equity']:,.0f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with sc_k4:
            c4_cls = "win-color" if p2_k["sum_return"] >= 0 else "loss-color"
            st.markdown(
                f"""<div class="metric-card">
                    <div class="metric-label">Period 2 Sum Return ({p2_start_str} → {p2_end_str})</div>
                    <div class="metric-value {c4_cls}">{p2_k['sum_return']:+.1f}%</div>
                    <div class="metric-label">Final Equity: ${p2_k['final_equity']:,.0f}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        split_left, split_right = st.columns(2)
        split_fmt = {
            "Cumul. Return (%)": "{:+.2f}%",
            "Win Rate_S%": "{:.1f}%",
            "Top Win Contrib %": "{:.1f}%",
            "Profit Factor": "{:.2f}",
        }
        split_ren = {
            "ticker": "ticker",
            "target_return": "Cumul. Return (%)",
            "total_signal": "total_signal",
            "win_rate": "Win Rate_S%",
            "top_win_contribution": "Top Win Contrib %",
            "profit_factor": "Profit Factor",
        }
        split_keep_cols = ["ticker", "target_return", "total_signal", "win_rate", "top_win_contribution", "profit_factor", "quality_tier"]

        with split_left:
            st.markdown(f"##### ⬅️ Period 1 Matrix (`{p1_start_str}` → `{p1_end_str}`, `{len(page2_split['p1_matrix'])}` Stocks)")
            p1_m = page2_split["p1_matrix"]
            if not p1_m.empty:
                p1_disp = p1_m[[c for c in split_keep_cols if c in p1_m.columns]].rename(columns=split_ren)
                st.dataframe(
                    _style_pbix_matrix(p1_disp, split_fmt),
                    use_container_width=True,
                    height=360,
                    hide_index=True,
                )
            else:
                st.info(f"No signals inside {p1_start_str} → {p1_end_str}.")

            if not page2_split["p1_yearly"].empty:
                fig_s1 = create_compounded_equity_plotly(
                    yearly_df=page2_split["p1_yearly"],
                    trade_curve_df=page2_split["p1_trades"],
                    title=f"Period 1 Compounded Line ($) [{p1_start_str} → {p1_end_str}]",
                    initial_capital=float(pbix_init_cap),
                    granularity="yearly",
                    height=340,
                )
                st.plotly_chart(fig_s1, use_container_width=True)

        with split_right:
            st.markdown(f"##### ➡️ Period 2 Matrix (`{p2_start_str}` → `{p2_end_str}`, `{len(page2_split['p2_matrix'])}` Active Stocks)")
            p2_m = page2_split["p2_matrix"]
            if not p2_m.empty:
                p2_disp = p2_m[[c for c in split_keep_cols if c in p2_m.columns]].rename(columns=split_ren)
                st.dataframe(
                    _style_pbix_matrix(p2_disp, split_fmt),
                    use_container_width=True,
                    height=360,
                    hide_index=True,
                )
            else:
                st.info(f"No signals inside {p2_start_str} → {p2_end_str}.")

            if not page2_split["p2_yearly"].empty:
                fig_s2 = create_compounded_equity_plotly(
                    yearly_df=page2_split["p2_yearly"],
                    trade_curve_df=page2_split["p2_trades"],
                    title=f"Period 2 Compounded Line ($) [{p2_start_str} → {p2_end_str}]",
                    initial_capital=float(pbix_init_cap),
                    granularity="yearly",
                    height=340,
                )
                st.plotly_chart(fig_s2, use_container_width=True)

        st.markdown("---")
        st.markdown(
            f"##### 🔗 Period 1 (`{p1_start_str}` → `{p1_end_str}`) LEFT JOIN Period 2 (`{p2_start_str}` → `{p2_end_str}`) Follow-Through Table"
        )
        st.caption(
            "Anchors strictly on **Period 1 stocks** (left table) and left-joins their **Period 2 performance** (right table) "
            "so you can directly test whether stocks that performed well in Period 1 continued to perform well in Period 2."
        )

        if not lj_df.empty:
            # Follow-Through Summary KPIs for the filtered Period 1 stocks
            n_p1_total = len(lj_df)
            p2_active = lj_df[lj_df["p2_signals"] > 0]
            n_p2_active = len(p2_active)
            n_p2_prof = int((p2_active["p2_return"] > 0.0).sum()) if n_p2_active > 0 else 0
            n_p2_cons = int(((p2_active["p2_return"] > 0.0) & (p2_active["p2_win_rate"] >= 50.0)).sum()) if n_p2_active > 0 else 0
            pct_p2_prof = (n_p2_prof / n_p2_active * 100.0) if n_p2_active > 0 else 0.0
            pct_p2_cons = (n_p2_cons / n_p2_active * 100.0) if n_p2_active > 0 else 0.0
            avg_p1_ret = float(lj_df["p1_return"].mean())
            avg_p2_ret = float(p2_active["p2_return"].mean()) if n_p2_active > 0 else 0.0
            avg_p2_wr = float(p2_active["p2_win_rate"].mean()) if n_p2_active > 0 else 0.0

            st.info(
                f"📊 **Period 1 → Period 2 Continuation Summary ({n_p1_total} P1 Stocks, {n_p2_active} with P2 Signals)**: "
                f"**`{n_p2_prof}/{n_p2_active}` (`{pct_p2_prof:.1f}%`)** stayed profitable in Period 2 | "
                f"**`{n_p2_cons}/{n_p2_active}` (`{pct_p2_cons:.1f}%`)** achieved `>0% Return & ≥50% Win Rate` in Period 2 | "
                f"Avg P1 Return: **`{avg_p1_ret:+.2f}%`** → Avg P2 Return: **`{avg_p2_ret:+.2f}%`** (Avg P2 Win Rate: **`{avg_p2_wr:.1f}%`**)"
            )

            lj_cols = [
                c for c in [
                    "ticker", "name", "sector",
                    "p1_composite_score", "p1_return", "p1_signals", "p1_win_rate", "p1_top_win_contrib", "p1_profit_factor",
                    "p2_return", "p2_signals", "p2_win_rate", "p2_top_win_contrib", "p2_profit_factor",
                    "return_delta", "follow_through_status"
                ]
                if c in lj_df.columns
            ]
            lj_disp = lj_df[lj_cols].rename(
                columns={
                    "ticker": "Ticker",
                    "name": "Company",
                    "sector": "Sector",
                    "p1_composite_score": "P1 Score",
                    "p1_return": "P1 Return %",
                    "p1_signals": "P1 Signals",
                    "p1_win_rate": "P1 Win Rate_S%",
                    "p1_top_win_contrib": "P1 Top Win %",
                    "p1_profit_factor": "P1 PF",
                    "p2_return": "P2 Return %",
                    "p2_signals": "P2 Signals",
                    "p2_win_rate": "P2 Win Rate_S%",
                    "p2_top_win_contrib": "P2 Top Win %",
                    "p2_profit_factor": "P2 PF",
                    "return_delta": "Return Δ (P2 - P1)",
                    "follow_through_status": "P1 → P2 Follow-Through",
                }
            ).reset_index(drop=True)

            st.dataframe(
                lj_disp.style.background_gradient(subset=["P1 Return %", "P2 Return %"], cmap="RdYlGn")
                .background_gradient(subset=["P1 Win Rate_S%", "P2 Win Rate_S%"], cmap="Greens")
                .format({
                    "P1 Score": "{:+.1f}",
                    "P1 Return %": "{:+.2f}%",
                    "P1 Win Rate_S%": "{:.1f}%",
                    "P1 Top Win %": "{:.1f}%",
                    "P1 PF": "{:.2f}",
                    "P2 Return %": "{:+.2f}%",
                    "P2 Win Rate_S%": "{:.1f}%",
                    "P2 Top Win %": "{:.1f}%",
                    "P2 PF": "{:.2f}",
                    "Return Δ (P2 - P1)": "{:+.2f}%",
                }),
                use_container_width=True,
                height=440,
                hide_index=True,
            )

            st.download_button(
                label="📥 Download Period 1 LEFT JOIN Period 2 Table (CSV)",
                data=lj_disp.to_csv(index=False).encode("utf-8"),
                file_name=f"pbix_p1_left_join_p2_{p1_start_str}_to_{p2_end_str}.csv",
                mime="text/csv",
                key="pbix_dl_p1_lj_p2_csv",
            )
        else:
            st.info("No Period 1 stocks match the selected Period 1 filter criteria.")

    # ---- SUB-TAB 3 (PBIX PAGE 3): ENTRY PRICE vs. EMA 200 DISTANCE & TRADE-LEVEL ANALYSIS ----
    with pbix_sub_ema:
        st.markdown("##### 📏 Power BI Page 3: Entry Price vs. `EMA 200` Distance (`EMA200_Dist_Pct`) & Trade-Level Analysis")
        st.caption(
            "Analyzes the exact relationship between **`EMA200_Dist_Pct = ((entry_price - ema200) / ema200) × 100`** "
            "and **`target_return`** down to each individual trade (`id = ticker_signal_date`), including bucketed "
            "`Win Rate_S%`, `Profit Factor_S`, `Sector × EMA200_Dist_Bucket` heatmap, and interactive range filtering."
        )

        ema_c1, ema_c2, ema_c3 = st.columns([1.35, 1.45, 1.0])
        with ema_c1:
            ema_scope_sel = st.radio(
                "Trade Analysis Scope:",
                options=[
                    f"📋 Current Shortlisted Portfolio ({len(selected_pbix_tickers)} Stocks | {pbix_yr_start_str} → {pbix_yr_end_str})",
                    f"⚖️ Page 2 Out-of-Sample Period 2 Trades Only ({p2_start_str} → {p2_end_str})",
                    "🌐 Full Universe (All Stocks & All Dates)",
                ],
                index=0,
                key="pbix_ema_scope_radio",
            )
        with ema_c2:
            ema_range_sel = st.slider(
                "Filter Entry Distance Above EMA 200 (`EMA200_Dist_Pct` %):",
                min_value=-10.0,
                max_value=100.0,
                value=(-10.0, 100.0),
                step=1.0,
                key="pbix_ema_dist_slider",
                help="Drag the upper handle down (e.g., to 20% or 25%) to test excluding overextended entries far above EMA 200.",
            )
        with ema_c3:
            ema_color_by = st.selectbox(
                "Color Trade Scatter Dots By:",
                options=[
                    "target_outcome (Target Hit vs. Stop Loss)",
                    "sector (GICS Sector)",
                    "ema200_dist_bucket (Extension Zone)",
                ],
                index=0,
                key="pbix_ema_scatter_color",
            )

        if "Page 2 Out-of-Sample Period 2" in ema_scope_sel:
            _dt_all = active_df["_dt"] if "_dt" in active_df.columns else pd.to_datetime(active_df["signal_date"], errors="coerce")
            _p2_tickers = set(p2_active_tickers) if p2_active_tickers else sel_set
            ema_base_df = active_df.loc[
                active_df["ticker"].isin(_p2_tickers)
                & (_dt_all >= pd.to_datetime(p2_start_str))
                & (_dt_all <= pd.to_datetime(p2_end_str))
            ].copy()
        elif "Full Universe" in ema_scope_sel:
            ema_base_df = active_df.copy()
        else:
            ema_base_df = pbix_df.copy()

        ema_base_df = attach_ema200_distance_columns(ema_base_df)
        if ema_base_df.empty or "ema200_dist_pct" not in ema_base_df.columns:
            st.info("No trades available in the selected scope to analyze Entry Price vs. EMA 200 distance.")
        else:
            ema_min_pct, ema_max_pct = float(ema_range_sel[0]), float(ema_range_sel[1])
            ema_filt_df = ema_base_df[
                (ema_base_df["ema200_dist_pct"] >= ema_min_pct)
                & (ema_base_df["ema200_dist_pct"] <= ema_max_pct)
            ].copy()

            base_m = calculate_group_metrics(ema_base_df, return_col=ret_col)
            filt_m = calculate_group_metrics(ema_filt_df, return_col=ret_col)
            filt_rets = pd.to_numeric(ema_filt_df[ret_col], errors="coerce").dropna().to_numpy(dtype=float)
            filt_sum = float(np.sum(filt_rets)) if len(filt_rets) > 0 else 0.0

            ek1, ek2, ek3, ek4, ek5 = st.columns(5)
            with ek1:
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Trades in EMA200 Range ({ema_min_pct:+.0f}% to {ema_max_pct:+.0f}%)</div>
                        <div class="metric-value blue-color">{filt_m['count']:,} / {base_m['count']:,}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with ek2:
                wr_delta = filt_m["win_rate"] - base_m["win_rate"]
                e_wr_cls = "win-color" if filt_m["win_rate"] >= 52 else ("gold-color" if filt_m["win_rate"] >= 45 else "loss-color")
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Win Rate_S% (vs. Unfiltered {base_m['win_rate']:.1f}%)</div>
                        <div class="metric-value {e_wr_cls}">{filt_m['win_rate']:.1f}% ({wr_delta:+.1f}%)</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with ek3:
                pf_delta = filt_m["profit_factor"] - base_m["profit_factor"]
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Profit Factor_S (vs. {base_m['profit_factor']:.2f})</div>
                        <div class="metric-value gold-color">{filt_m['profit_factor']:.2f} ({pf_delta:+.2f})</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with ek4:
                e_m_cls = "win-color" if filt_m["mean_return"] >= 0 else "loss-color"
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Avg Target Return %</div>
                        <div class="metric-value {e_m_cls}">{filt_m['mean_return']:+.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with ek5:
                e_s_cls = "win-color" if filt_sum >= 0 else "loss-color"
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Sum of target_return</div>
                        <div class="metric-value {e_s_cls}">{filt_sum:+.1f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)

            ema_res = analyze_ema200_distance(ema_filt_df, return_col=ret_col)
            b_sum_df = ema_res["bucket_summary"]
            sec_b_df = ema_res["sector_bucket_df"]
            tr_lvl_df = ema_res["trade_level_df"]

            # Visual 1 & 2 side by side: Combo Bar+Line Chart & Trade-Level Scatter Chart (1 dot = 1 trade id)
            v_col1, v_col2 = st.columns([1.05, 1.15])
            with v_col1:
                st.markdown("###### 📊 1. Bucket Analysis: `EMA200_Dist_Bucket` vs. Return, `Win Rate_S%` & `Profit Factor_S`")
                if not b_sum_df.empty:
                    fig_combo = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_combo.add_trace(
                        go.Bar(
                            x=b_sum_df["ema200_dist_bucket"],
                            y=b_sum_df["mean_return"],
                            name="Avg Target Return (%)",
                            marker_color="#38bdf8",
                            text=[f"{v:+.2f}%<br>({n} tr)" for v, n in zip(b_sum_df["mean_return"], b_sum_df["count"])],
                            textposition="auto",
                        ),
                        secondary_y=False,
                    )
                    fig_combo.add_trace(
                        go.Scatter(
                            x=b_sum_df["ema200_dist_bucket"],
                            y=b_sum_df["win_rate"],
                            name="Win Rate_S% (Right Axis)",
                            mode="lines+markers+text",
                            text=[f"{w:.1f}% (PF {p:.2f})" for w, p in zip(b_sum_df["win_rate"], b_sum_df["profit_factor"])],
                            textposition="top center",
                            line=dict(color="#22c55e", width=3),
                            marker=dict(size=9),
                        ),
                        secondary_y=True,
                    )
                    fig_combo.update_layout(
                        template="plotly_dark",
                        height=410,
                        title="Sweet Spot vs. Overextension by EMA 200 Distance Bucket",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        margin=dict(l=20, r=20, t=55, b=30),
                    )
                    fig_combo.update_yaxes(title_text="Avg Target Return (%)", secondary_y=False)
                    fig_combo.update_yaxes(title_text="Win Rate_S% (%)", range=[0, 100], secondary_y=True)
                    st.plotly_chart(fig_combo, use_container_width=True)

            with v_col2:
                st.markdown("###### 🔍 2. Trade-Level Scatter Plot (`1 Dot = 1 Trade` via `id = ticker_signal_date`)")
                if not tr_lvl_df.empty:
                    # Clip extreme X outliers (>120%) for visual clarity while keeping all points in hover/table
                    sc_plot_df = tr_lvl_df[tr_lvl_df["ema200_dist_pct"].between(-15.0, 120.0)].copy()
                    color_col = (
                        "target_outcome"
                        if "target_outcome" in ema_color_by and "target_outcome" in sc_plot_df.columns
                        else ("sector" if "sector" in ema_color_by and "sector" in sc_plot_df.columns else "ema200_dist_bucket")
                    )
                    fig_tr_sc = px.scatter(
                        sc_plot_df,
                        x="ema200_dist_pct",
                        y=ret_col,
                        color=color_col,
                        hover_name="id",
                        hover_data=[
                            c for c in ["ticker", "sector", "signal_date", "entry_price", "ema200", "ema200_dist_pct", "ema200_to_risk_ratio", ret_col]
                            if c in sc_plot_df.columns
                        ],
                        opacity=0.72,
                        template="plotly_dark",
                        height=410,
                        title=f"Trade-Level Scatter ({len(sc_plot_df):,} Individual Trades — Values = id)",
                        labels={
                            "ema200_dist_pct": "EMA200_Dist_Pct (% Above EMA 200 at Entry)",
                            ret_col: "Realized Target Return (%)",
                        },
                    )
                    # Add OLS linear regression trendline across all visible points
                    if len(sc_plot_df) >= 3:
                        x_v = sc_plot_df["ema200_dist_pct"].to_numpy(dtype=float)
                        y_v = pd.to_numeric(sc_plot_df[ret_col], errors="coerce").to_numpy(dtype=float)
                        ok_m = np.isfinite(x_v) & np.isfinite(y_v)
                        if ok_m.sum() >= 3:
                            slope, intercept = np.polyfit(x_v[ok_m], y_v[ok_m], 1)
                            x_line = np.array([float(np.min(x_v[ok_m])), float(np.max(x_v[ok_m]))])
                            y_line = slope * x_line + intercept
                            r_corr = float(np.corrcoef(x_v[ok_m], y_v[ok_m])[0, 1])
                            fig_tr_sc.add_trace(
                                go.Scatter(
                                    x=x_line,
                                    y=y_line,
                                    mode="lines",
                                    name=f"Trendline (slope={slope:+.2f}, r={r_corr:+.2f})",
                                    line=dict(color="#f59e0b", width=2.5, dash="dash"),
                                )
                            )
                    fig_tr_sc.add_hline(y=0.0, line_dash="dot", line_color="#94a3b8")
                    st.plotly_chart(fig_tr_sc, use_container_width=True)

            # Bucket Summary Table
            if not b_sum_df.empty:
                st.markdown("###### 📋 3. `EMA200_Dist_Bucket` Summary Table (`Win Rate_S%`, `Profit Factor_S`, `Avg Target Return %`)")
                b_disp = b_sum_df.rename(
                    columns={
                        "ema200_dist_bucket": "EMA200_Dist_Bucket",
                        "count": "Closed Trades",
                        "wins": "🟢 Winning Trades",
                        "losses": "🔴 Losing Trades",
                        "win_rate": "Win Rate_S%",
                        "mean_return": "Avg Target Return %",
                        "median_return": "Median Return %",
                        "sum_return": "Sum of target_return",
                        "profit_factor": "Profit Factor_S",
                        "avg_days_to_target": "Avg Days Held",
                        "avg_ema200_dist_pct": "Avg EMA200_Dist_Pct",
                    }
                )
                st.dataframe(
                    b_disp.style.background_gradient(subset=["Win Rate_S%"], cmap="Greens")
                    .background_gradient(subset=["Profit Factor_S", "Avg Target Return %"], cmap="RdYlGn")
                    .format({
                        "Win Rate_S%": "{:.1f}%",
                        "Avg Target Return %": "{:+.2f}%",
                        "Median Return %": "{:+.2f}%",
                        "Sum of target_return": "{:+.1f}%",
                        "Profit Factor_S": "{:.2f}",
                        "Avg Days Held": "{:.1f}d",
                        "Avg EMA200_Dist_Pct": "{:+.2f}%",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

            # Visual 3: Sector x EMA200_Dist_Bucket Heatmap Matrix
            if not sec_b_df.empty:
                st.markdown("---")
                hm_c1, hm_c2 = st.columns([1.4, 2.6])
                with hm_c1:
                    hm_metric = st.selectbox(
                        "Sector × EMA200 Distance Matrix Metric:",
                        options=[
                            "Win Rate_S% (%)",
                            "Profit Factor_S",
                            "Avg Target Return (%)",
                            "Closed Trade Count",
                        ],
                        index=0,
                        key="pbix_ema_hm_metric",
                    )
                val_col = (
                    "win_rate"
                    if "Win Rate" in hm_metric
                    else ("profit_factor" if "Profit Factor" in hm_metric else ("mean_return" if "Return" in hm_metric else "count"))
                )
                piv = sec_b_df.pivot(index="sector", columns="ema200_dist_bucket", values=val_col)
                ordered_cols = [c for c in [
                    "0. Below EMA200 (<0%)",
                    "1. Near EMA200 (0% - 5%)",
                    "2. Early Trend (5% - 10%)",
                    "3. Momentum Zone (10% - 20%)",
                    "4. Extended (20% - 35%)",
                    "5. Overextended (>35%)",
                ] if c in piv.columns]
                piv = piv[ordered_cols]
                fmt_str = "{:.1f}%" if val_col == "win_rate" else ("{:.2f}" if val_col == "profit_factor" else ("{:+.2f}%" if val_col == "mean_return" else "{:.0f}"))
                st.markdown(f"###### 🏢 4. `Sector × EMA200_Dist_Bucket` Matrix Heatmap ({hm_metric})")
                st.dataframe(
                    piv.style.background_gradient(cmap="RdYlGn", axis=None).format(fmt_str, na_rep="—"),
                    use_container_width=True,
                )

            # Visual 4: Individual Trade-Level Table (with id, EMA200_Dist_Pct, EMA200_Dist_Bucket)
            if not tr_lvl_df.empty:
                st.markdown("---")
                st.markdown(f"###### 🧾 5. Individual Trade-Level Table (`{len(tr_lvl_df):,}` Trades with `id`, `EMA200_Dist_Pct`, `EMA200_Dist_Bucket`)")
                st.dataframe(
                    tr_lvl_df.head(500),
                    use_container_width=True,
                    height=360,
                    hide_index=True,
                )
                st.download_button(
                    label="📥 Download Trade-Level EMA200 Distance Table (`id`, `EMA200_Dist_Pct`, `EMA200_Dist_Bucket`) — Power BI CSV",
                    data=tr_lvl_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"Trade_Supertrend_EMA200_Analysis_{selected_strategy_key}.csv",
                    mime="text/csv",
                    key="pbix_dl_ema200_trades_csv",
                    use_container_width=True,
                )

    # ---- SUB-TAB 4: QUADRANT VISUALIZER & BASKET EXPORT ----
    with pbix_sub3:
        if not pbix_sel_ticker_summary.empty:
            quad_fig = create_pbix_stock_quadrant_plotly(pbix_sel_ticker_summary)
            st.plotly_chart(quad_fig, use_container_width=True)

            st.markdown("##### 📋 Final Shortlisted High-Winrate & High-Return Stock Basket")
            st.code(", ".join(pbix_sel_ticker_summary["ticker"].tolist()), language="text")

            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    label="📥 Download Shortlisted Stock Summary (CSV)",
                    data=pbix_sel_ticker_summary.to_csv(index=False).encode("utf-8"),
                    file_name=f"shortlisted_stocks_{selected_strategy_key}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl_c2:
                st.download_button(
                    label="📥 Download All Trades of Shortlisted Stocks (Power BI Ready CSV)",
                    data=pbix_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"shortlisted_trades_{selected_strategy_key}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


with tab_pbix:
    _render_pbix_selector_tab()

# ----------------- TAB 2: SECTOR & SUB-INDUSTRY BREAKDOWN -----------------
with tab2:
    sec_mode_label = selected_strategy_meta["short_name"] if is_strategy_exit_mode else f"{primary_horizon}-Day Horizon"
    st.subheader(f"Supertrend Performance by Sector & Sub-Industry ({sec_mode_label})")

    sector_df = analyze_by_sector(active_df, return_col=ret_col)
    if not sector_df.empty:
        sec_col1, sec_col2 = st.columns([1, 1])
        with sec_col1:
            st.markdown("#### Broad Sector Performance")
            sec_chart = create_sector_bar_chart_plotly(sector_df, return_col=ret_col)
            st.plotly_chart(sec_chart, use_container_width=True)

        with sec_col2:
            st.markdown("#### Sub-Industry Drill-Down")
            avail_sectors = ["All Sectors"] + sorted(sector_df["sector"].unique().tolist())
            selected_sec_drill = st.selectbox(
                "Filter Sub-Industries by Sector:",
                options=avail_sectors,
                index=1 if "Technology" in avail_sectors else 0,
            )
            ind_df = analyze_by_industry(active_df, return_col=ret_col, sector_filter=selected_sec_drill)
            if not ind_df.empty:
                ind_chart = create_industry_bar_chart_plotly(ind_df, return_col=ret_col, top_n=12)
                st.plotly_chart(ind_chart, use_container_width=True)
            else:
                st.info("No sub-industry data available for the selected sector.")

        st.markdown("---")
        st.markdown("#### Sector Summary Table")
        if is_strategy_exit_mode and "target_hits" in sector_df.columns:
            display_sector = sector_df[[
                "sector", "count", "target_hits", "stop_hits", "timeouts",
                "win_rate", "stop_rate", "mean_return", "avg_days_to_target", "profit_factor"
            ]].rename(
                columns={
                    "sector": "Sector",
                    "count": "Total Signals",
                    "target_hits": "🟢 Wins",
                    "stop_hits": "🔴 Losses",
                    "timeouts": "⚪ Timeouts",
                    "win_rate": "Win Rate (%)",
                    "stop_rate": "Loss Rate (%)",
                    "mean_return": "Mean Return (%)",
                    "avg_days_to_target": "Avg Days Held",
                    "profit_factor": "Profit Factor",
                }
            )
            st.dataframe(
                display_sector.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                .format({
                    "Win Rate (%)": "{:.1f}%",
                    "Loss Rate (%)": "{:.1f}%",
                    "Mean Return (%)": "{:+.2f}%",
                    "Avg Days Held": "{:.1f}d",
                    "Profit Factor": "{:.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.dataframe(sector_df, use_container_width=True, hide_index=True)

        st.markdown("#### Detailed Sub-Industry Statistics Table")
        all_ind_df = analyze_by_industry(active_df, return_col=ret_col, sector_filter=selected_sec_drill)
        if not all_ind_df.empty:
            if is_strategy_exit_mode and "target_hits" in all_ind_df.columns:
                display_ind = all_ind_df[[
                    "industry", "sector", "count", "target_hits", "stop_hits", "timeouts",
                    "win_rate", "stop_rate", "mean_return", "profit_factor"
                ]].rename(
                    columns={
                        "industry": "Sub-Industry",
                        "sector": "Sector",
                        "count": "Total Signals",
                        "target_hits": "🟢 Wins",
                        "stop_hits": "🔴 Losses",
                        "timeouts": "⚪ Timeouts",
                        "win_rate": "Win Rate (%)",
                        "stop_rate": "Loss Rate (%)",
                        "mean_return": "Mean Return (%)",
                        "profit_factor": "Profit Factor",
                    }
                )
                st.dataframe(
                    display_ind.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                    .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                    .format({
                        "Win Rate (%)": "{:.1f}%",
                        "Loss Rate (%)": "{:.1f}%",
                        "Mean Return (%)": "{:+.2f}%",
                        "Profit Factor": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.dataframe(all_ind_df, use_container_width=True, hide_index=True)

        fig_box = px.box(
            active_df.dropna(subset=["sector", ret_col]),
            x="sector",
            y=ret_col,
            color="sector",
            title=f"Return Distribution Spread by Sector ({sec_mode_label})",
            template="plotly_dark",
        )
        fig_box.update_layout(showlegend=False, xaxis_title="Sector", yaxis_title="Return (%)")
        st.plotly_chart(fig_box, use_container_width=True)

        # TP Multiplier Sensitivity & Optimal Sector TP Section
        st.markdown("---")
        st.subheader("🎯 TP Multiplier Sensitivity & Optimal Value by Sector (1.0R – 5.0R)")
        st.markdown(
            "Analyze how varying the **Take-Profit Multiplier (`TP = Entry + TP_Multiplier × Risk`)** "
            "impacts **Win Rate**, **Mean Return**, and **Profit Factor**, and discover the most suitable "
            "TP Multiplier for each GICS Sector:"
        )
        if price_dict:
            sec_lookup_df = (
                fund_df
                if not fund_df.empty
                else (
                    active_df[["ticker", "sector"]].drop_duplicates()
                    if "sector" in active_df.columns
                    else pd.DataFrame()
                )
            )
            with st.spinner("Evaluating TP Multiplier sensitivity (1.0R to 5.0R) across all sectors..."):
                overall_tp_df, sector_tp_grid_df, best_sector_tp_df = analyze_tp_multiplier_sensitivity(
                    price_dict=price_dict,
                    fundamentals_df=sec_lookup_df,
                    strategy_mode=selected_strategy_key,
                    atr_length=atr_length_choice,
                    factor=factor_choice,
                    ema_length=ema_length_choice,
                    swing_lookback=swing_lookback_choice,
                    max_trades=max_trades_choice,
                    adx_threshold=adx_threshold_choice,
                    adx_trend_lookback=adx_lookback_choice,
                    long_only=long_only_choice,
                    trade_count_logic=trade_count_logic_choice,
                    start_date=start_date_str,
                    end_date=end_date_str,
                    short_tp_multiplier=short_tp_multiplier_choice if not long_only_choice else None,
                    short_max_trades=short_max_trades_choice if not long_only_choice else None,
                )

            if not overall_tp_df.empty:
                tp_fig = create_tp_sensitivity_plotly(overall_tp_df)
                st.plotly_chart(tp_fig, use_container_width=True)

                tp_c1, tp_c2 = st.columns([1.15, 1])
                with tp_c1:
                    st.markdown("##### 🏆 Recommended TP Multiplier per Sector")
                    if not best_sector_tp_df.empty:
                        disp_best_sec = best_sector_tp_df.rename(
                            columns={
                                "sector": "Sector",
                                "best_tp_multiplier": "Best Balanced TP (R)",
                                "trades_at_best": "Trades",
                                "win_rate_at_best": "Win Rate (%)",
                                "mean_return_at_best": "Mean Return (%)",
                                "profit_factor_at_best": "Profit Factor",
                                "avg_days_at_best": "Avg Days",
                                "score_at_best": "Score",
                                "max_return_tp": "Max Return TP (R)",
                                "max_mean_return": "Max Mean Ret (%)",
                                "max_winrate_tp": "Max WR TP (R)",
                                "max_win_rate": "Max WR (%)",
                            }
                        )
                        st.dataframe(
                            disp_best_sec.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                            .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                            .format({
                                "Best Balanced TP (R)": "{:.2g}R",
                                "Win Rate (%)": "{:.1f}%",
                                "Mean Return (%)": "{:+.2f}%",
                                "Profit Factor": "{:.2f}",
                                "Avg Days": "{:.1f}d",
                                "Score": "{:.2f}",
                                "Max Return TP (R)": "{:.2g}R",
                                "Max Mean Ret (%)": "{:+.2f}%",
                                "Max WR TP (R)": "{:.2g}R",
                                "Max WR (%)": "{:.1f}%",
                            }),
                            use_container_width=True,
                            hide_index=True,
                        )
                with tp_c2:
                    st.markdown("##### 📈 Overall Portfolio Sensitivity Table (1.0R – 5.0R)")
                    disp_ov_tp = overall_tp_df[[
                        "tp_multiplier", "count", "tp_hits", "sl_hits", "win_rate",
                        "mean_return", "median_return", "profit_factor", "avg_days_held", "supertrend_score"
                    ]].rename(
                        columns={
                            "tp_multiplier": "TP Multiplier",
                            "count": "Trades",
                            "tp_hits": "🟢 TP Hits",
                            "sl_hits": "🔴 SL Hits",
                            "win_rate": "Win Rate (%)",
                            "mean_return": "Mean Return (%)",
                            "median_return": "Median Ret (%)",
                            "profit_factor": "Profit Factor",
                            "avg_days_held": "Avg Days",
                            "supertrend_score": "Score",
                        }
                    )
                    st.dataframe(
                        disp_ov_tp.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                        .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                        .format({
                            "TP Multiplier": "{:.2g}R",
                            "Win Rate (%)": "{:.1f}%",
                            "Mean Return (%)": "{:+.2f}%",
                            "Median Ret (%)": "{:+.2f}%",
                            "Profit Factor": "{:.2f}",
                            "Avg Days": "{:.1f}d",
                            "Score": "{:.2f}",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )

# ----------------- TAB 3: TIME & SEASONALITY ANALYSIS -----------------
with tab3:
    time_mode_label = selected_strategy_meta["short_name"] if is_strategy_exit_mode else f"{primary_horizon}-Day Horizon"
    st.subheader(f"Supertrend Performance Across Time ({time_mode_label})")

    t_col1, t_col2 = st.columns(2)
    year_df = analyze_by_year(active_df, return_col=ret_col)
    with t_col1:
        st.markdown("#### Year-by-Year Performance")
        if not year_df.empty:
            yr_chart = create_yearly_bar_chart_plotly(year_df, return_col=ret_col)
            st.plotly_chart(yr_chart, use_container_width=True)
            if is_strategy_exit_mode and "target_hits" in year_df.columns:
                display_yr = year_df[[
                    "year", "count", "target_hits", "stop_hits", "timeouts",
                    "win_rate", "stop_rate", "mean_return", "profit_factor"
                ]].rename(
                    columns={
                        "year": "Year",
                        "count": "Total Signals",
                        "target_hits": "🟢 Wins",
                        "stop_hits": "🔴 Losses",
                        "timeouts": "⚪ Timeouts",
                        "win_rate": "Win Rate (%)",
                        "stop_rate": "Loss Rate (%)",
                        "mean_return": "Mean Return (%)",
                        "profit_factor": "Profit Factor",
                    }
                )
                st.dataframe(
                    display_yr.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                    .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                    .format({
                        "Win Rate (%)": "{:.1f}%",
                        "Loss Rate (%)": "{:.1f}%",
                        "Mean Return (%)": "{:+.2f}%",
                        "Profit Factor": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.dataframe(year_df, use_container_width=True, hide_index=True)

    month_df = analyze_by_month(active_df, return_col=ret_col)
    with t_col2:
        st.markdown("#### Monthly Seasonality (Jan - Dec)")
        if not month_df.empty:
            mo_chart = create_monthly_seasonality_plotly(month_df, return_col=ret_col)
            st.plotly_chart(mo_chart, use_container_width=True)
            if is_strategy_exit_mode and "target_hits" in month_df.columns:
                display_mo = month_df[[
                    "month", "count", "target_hits", "stop_hits", "timeouts",
                    "win_rate", "stop_rate", "mean_return", "profit_factor"
                ]].rename(
                    columns={
                        "month": "Month",
                        "count": "Total Signals",
                        "target_hits": "🟢 Wins",
                        "stop_hits": "🔴 Losses",
                        "timeouts": "⚪ Timeouts",
                        "win_rate": "Win Rate (%)",
                        "stop_rate": "Loss Rate (%)",
                        "mean_return": "Mean Return (%)",
                        "profit_factor": "Profit Factor",
                    }
                )
                st.dataframe(
                    display_mo.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                    .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                    .format({
                        "Win Rate (%)": "{:.1f}%",
                        "Loss Rate (%)": "{:.1f}%",
                        "Mean Return (%)": "{:+.2f}%",
                        "Profit Factor": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.dataframe(month_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Historical Signal Timeline")
    timeline_fig = create_timeline_scatter_plotly(active_df, return_col=ret_col)
    st.plotly_chart(timeline_fig, use_container_width=True)

# ----------------- TAB 4: MARKET CAP & P/E ANALYSIS -----------------
with tab4:
    fund_mode_label = selected_strategy_meta["short_name"] if is_strategy_exit_mode else f"{primary_horizon}-Day Horizon"
    st.subheader(f"Fundamental Relationships: Market Cap & P/E Valuation ({fund_mode_label})")

    col_cap, col_pe = st.columns(2)
    with col_cap:
        st.markdown("#### Market Cap Category Performance")
        cap_df = analyze_by_market_cap(active_df, return_col=ret_col)
        if not cap_df.empty:
            cap_chart = create_cap_bar_chart_plotly(cap_df, return_col=ret_col)
            st.plotly_chart(cap_chart, use_container_width=True)
            if is_strategy_exit_mode and "target_hits" in cap_df.columns:
                display_cap = cap_df[[
                    "cap_category", "count", "target_hits", "stop_hits", "timeouts",
                    "win_rate", "stop_rate", "mean_return", "profit_factor"
                ]].rename(
                    columns={
                        "cap_category": "Market Cap Tier",
                        "count": "Total Signals",
                        "target_hits": "🟢 Wins",
                        "stop_hits": "🔴 Losses",
                        "timeouts": "⚪ Timeouts",
                        "win_rate": "Win Rate (%)",
                        "stop_rate": "Loss Rate (%)",
                        "mean_return": "Mean Return (%)",
                        "profit_factor": "Profit Factor",
                    }
                )
                st.dataframe(
                    display_cap.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                    .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                    .format({
                        "Win Rate (%)": "{:.1f}%",
                        "Loss Rate (%)": "{:.1f}%",
                        "Mean Return (%)": "{:+.2f}%",
                        "Profit Factor": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.dataframe(cap_df, use_container_width=True, hide_index=True)

    with col_pe:
        st.markdown("#### P/E Valuation Category Performance")
        pe_df = analyze_by_pe(active_df, return_col=ret_col)
        if not pe_df.empty:
            pe_chart = create_pe_bar_chart_plotly(pe_df, return_col=ret_col)
            st.plotly_chart(pe_chart, use_container_width=True)
            if is_strategy_exit_mode and "target_hits" in pe_df.columns:
                display_pe = pe_df[[
                    "pe_category", "count", "target_hits", "stop_hits", "timeouts",
                    "win_rate", "stop_rate", "mean_return", "profit_factor"
                ]].rename(
                    columns={
                        "pe_category": "P/E Valuation Tier",
                        "count": "Total Signals",
                        "target_hits": "🟢 Wins",
                        "stop_hits": "🔴 Losses",
                        "timeouts": "⚪ Timeouts",
                        "win_rate": "Win Rate (%)",
                        "stop_rate": "Loss Rate (%)",
                        "mean_return": "Mean Return (%)",
                        "profit_factor": "Profit Factor",
                    }
                )
                st.dataframe(
                    display_pe.style.background_gradient(subset=["Win Rate (%)"], cmap="Greens")
                    .background_gradient(subset=["Profit Factor"], cmap="YlOrRd")
                    .format({
                        "Win Rate (%)": "{:.1f}%",
                        "Loss Rate (%)": "{:.1f}%",
                        "Mean Return (%)": "{:+.2f}%",
                        "Profit Factor": "{:.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.dataframe(pe_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Scatter Plots & Linear Regression")
    s_col1, s_col2 = st.columns(2)
    ret_title_label = "Realized Strategy Return" if is_strategy_exit_mode else f"{primary_horizon}d Return"

    with s_col1:
        if "log_market_cap" in active_df.columns:
            scatter_cap = create_scatter_regression_plotly(
                active_df,
                x_col="log_market_cap",
                y_col=ret_col,
                title=f"Log Market Cap vs {ret_title_label}",
                x_label="Log10 Market Cap ($)",
                y_label="Realized Return (%)",
            )
            st.plotly_chart(scatter_cap, use_container_width=True)

    with s_col2:
        if "trailing_pe" in active_df.columns:
            pe_valid = active_df[active_df["trailing_pe"].between(0, 150)]
            scatter_pe = create_scatter_regression_plotly(
                pe_valid,
                x_col="trailing_pe",
                y_col=ret_col,
                title=f"Trailing P/E Ratio vs {ret_title_label}",
                x_label="Trailing P/E Ratio",
                y_label="Realized Return (%)",
            )
            st.plotly_chart(scatter_pe, use_container_width=True)

# ----------------- TAB 5: FACTOR CORRELATIONS -----------------
with tab5:
    st.subheader("Correlation Between Fundamental / Technical Factors and Returns")
    st.markdown(
        """
        This table displays the **Pearson (linear)** and **Spearman (rank)** correlation coefficients
        between fundamental/technical variables (including entry **ADX**) and Supertrend returns.
        """
    )
    corr_df = analyze_correlations(active_df)
    if not corr_df.empty:
        st.dataframe(corr_df, use_container_width=True, hide_index=True)

        p_col = f"{ret_col}_pearson"
        s_col = f"{ret_col}_spearman"
        if p_col in corr_df.columns:
            heat_data = corr_df[["factor", p_col, s_col]].set_index("factor")
            fig_heat = px.imshow(
                heat_data.T,
                labels=dict(x="Factor", y="Correlation Type", color="Correlation"),
                x=heat_data.index,
                y=["Pearson", "Spearman"],
                color_continuous_scale="RdBu_r",
                zmin=-0.5,
                zmax=0.5,
                title=f"Correlation Heatmap for {selected_strategy_meta['short_name']}",
                template="plotly_dark",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("---")
    st.subheader("📏 Entry Price vs. EMA 200 Distance (`EMA200_Dist_Pct`) Breakdown")
    tab5_ema_res = analyze_ema200_distance(active_df, return_col=ret_col)
    if not tab5_ema_res["bucket_summary"].empty:
        t5_b = tab5_ema_res["bucket_summary"].rename(
            columns={
                "ema200_dist_bucket": "EMA200_Dist_Bucket",
                "count": "Closed Trades",
                "wins": "🟢 Wins",
                "losses": "🔴 Losses",
                "win_rate": "Win Rate_S%",
                "mean_return": "Avg Target Return %",
                "median_return": "Median Return %",
                "sum_return": "Sum of target_return",
                "profit_factor": "Profit Factor_S",
                "avg_days_to_target": "Avg Days Held",
                "avg_ema200_dist_pct": "Avg EMA200_Dist_Pct",
            }
        )
        st.dataframe(
            t5_b.style.background_gradient(subset=["Win Rate_S%"], cmap="Greens")
            .background_gradient(subset=["Profit Factor_S", "Avg Target Return %"], cmap="RdYlGn")
            .format({
                "Win Rate_S%": "{:.1f}%",
                "Avg Target Return %": "{:+.2f}%",
                "Median Return %": "{:+.2f}%",
                "Sum of target_return": "{:+.1f}%",
                "Profit Factor_S": "{:.2f}",
                "Avg Days Held": "{:.1f}d",
                "Avg EMA200_Dist_Pct": "{:+.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("💡 For interactive range filtering, trade-level scatter (`id = ticker_signal_date`), and Sector × EMA200 Distance heatmaps, open **🏆 Stock Selector & PBIX Validator → 📏 PBIX Page 3**.")

# ----------------- TAB 6: SIGNAL EXPLORER & SUPERTREND CHARTS -----------------
@_st_fragment
def _render_signal_explorer_tab() -> None:
    st.subheader("Interactive Signal Explorer & Supertrend Candlestick Viewer")

    _dt_all = active_df["_dt"] if "_dt" in active_df.columns else pd.to_datetime(active_df["signal_date"], errors="coerce")
    _valid_dts = _dt_all.dropna()
    _min_yr = int(_valid_dts.dt.year.min()) if not _valid_dts.empty else 2010
    _max_yr = int(_valid_dts.dt.year.max()) if not _valid_dts.empty else 2026

    # Retrieve active test window & stocks from PBIX selector (or sidebar custom dates)
    _test_tickers = st.session_state.get("_pbix_active_test_tickers", [])
    _p2_tickers = st.session_state.get("_pbix_active_p2_tickers", _test_tickers)
    _yr_s = st.session_state.get("_pbix_active_yr_start", start_date_str or f"{_min_yr}-01-01")
    _yr_e = st.session_state.get("_pbix_active_yr_end", end_date_str or f"{_max_yr}-12-31")
    _p1_s = st.session_state.get("_pbix_active_p1_start", _yr_s)
    _p1_e = st.session_state.get("_pbix_active_p1_end", _yr_e)
    _p2_s = st.session_state.get("_pbix_active_p2_start", _yr_s)
    _p2_e = st.session_state.get("_pbix_active_p2_end", _yr_e)
    _win_mode = st.session_state.get("_pbix_active_window_mode", "")

    if "Page 2 Period 1 Window Only" in _win_mode:
        _default_start_str, _default_end_str = _p1_s, _p2_e
        _default_tickers = _p2_tickers if _p2_tickers else _test_tickers
    else:
        _default_start_str, _default_end_str = _yr_s, _yr_e
        _default_tickers = _test_tickers

    sc_col1, sc_col2 = st.columns([1.8, 1.4])
    with sc_col1:
        explorer_scope = st.selectbox(
            "📅 Signal Explorer Stock & Date Window Scope:",
            options=[
                f"🎯 Active Test Stocks & Test Years ({len(_default_tickers) or 'All'} Stocks | {_default_start_str} → {_default_end_str})",
                f"⚖️ PBIX Page 2 Period 2 Out-of-Sample Only ({len(_p2_tickers) or 'All'} Stocks | {_p2_s} → {_p2_e})",
                f"⚖️ PBIX Page 2 Period 1 + Period 2 ({len(_p2_tickers) or 'All'} Stocks | {_p1_s} → {_p2_e})",
                f"📊 PBIX Page 1 Window ({len(_test_tickers) or 'All'} Stocks | {_yr_s} → {_yr_e})",
                "🌐 All Universe Stocks (Filtered by Year Slider →)",
            ],
            index=0,
            key="tab6_explorer_scope_sel",
            help="Restricts the table and chart dropdown to only the stocks and years in your active test so it loads instantaneously.",
        )

    filtered_df = active_df.copy()
    filtered_df["_dt_tmp"] = _dt_all

    if explorer_scope.startswith("🎯"):
        if _default_tickers:
            filtered_df = filtered_df[filtered_df["ticker"].isin(set(_default_tickers))]
        filtered_df = filtered_df[
            (filtered_df["_dt_tmp"] >= pd.to_datetime(_default_start_str))
            & (filtered_df["_dt_tmp"] <= pd.to_datetime(_default_end_str))
        ]
        _active_y1 = pd.to_datetime(_default_start_str).year
        _active_y2 = pd.to_datetime(_default_end_str).year
    elif "Period 2 Out-of-Sample Only" in explorer_scope:
        if _p2_tickers:
            filtered_df = filtered_df[filtered_df["ticker"].isin(set(_p2_tickers))]
        filtered_df = filtered_df[
            (filtered_df["_dt_tmp"] >= pd.to_datetime(_p2_s))
            & (filtered_df["_dt_tmp"] <= pd.to_datetime(_p2_e))
        ]
        _active_y1 = pd.to_datetime(_p2_s).year
        _active_y2 = pd.to_datetime(_p2_e).year
    elif "Period 1 + Period 2" in explorer_scope:
        if _p2_tickers:
            filtered_df = filtered_df[filtered_df["ticker"].isin(set(_p2_tickers))]
        filtered_df = filtered_df[
            (filtered_df["_dt_tmp"] >= pd.to_datetime(_p1_s))
            & (filtered_df["_dt_tmp"] <= pd.to_datetime(_p2_e))
        ]
        _active_y1 = pd.to_datetime(_p1_s).year
        _active_y2 = pd.to_datetime(_p2_e).year
    elif "PBIX Page 1 Window" in explorer_scope:
        if _test_tickers:
            filtered_df = filtered_df[filtered_df["ticker"].isin(set(_test_tickers))]
        filtered_df = filtered_df[
            (filtered_df["_dt_tmp"] >= pd.to_datetime(_yr_s))
            & (filtered_df["_dt_tmp"] <= pd.to_datetime(_yr_e))
        ]
        _active_y1 = pd.to_datetime(_yr_s).year
        _active_y2 = pd.to_datetime(_yr_e).year
    else:
        _active_y1, _active_y2 = _min_yr, _max_yr

    with sc_col2:
        _y_lo = max(_min_yr, min(_max_yr, int(_active_y1)))
        _y_hi = max(_y_lo, min(_max_yr, int(_active_y2)))
        if _min_yr < _max_yr:
            yr_range = st.slider(
                "Refine Test Year Range:",
                min_value=_min_yr,
                max_value=_max_yr,
                value=(_y_lo, _y_hi),
                step=1,
                key=f"tab6_yr_slider_{explorer_scope[:10]}_{_y_lo}_{_y_hi}",
            )
            filtered_df = filtered_df[
                (filtered_df["_dt_tmp"].dt.year >= yr_range[0])
                & (filtered_df["_dt_tmp"].dt.year <= yr_range[1])
            ]

    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        avail_secs = sorted(filtered_df["sector"].dropna().unique().tolist()) if "sector" in filtered_df.columns else []
        sec_filter = st.multiselect("Filter by Sector", options=avail_secs, key="tab6_sec_filter")
    with f_col2:
        avail_caps = sorted(filtered_df["cap_category"].dropna().unique().tolist()) if "cap_category" in filtered_df.columns else []
        cap_filter = st.multiselect("Filter by Market Cap Tier", options=avail_caps, key="tab6_cap_filter")
    with f_col3:
        if "target_outcome" in filtered_df.columns:
            outcome_options = sorted(filtered_df["target_outcome"].dropna().unique().tolist())
            outcome_filter = st.multiselect("Filter by Outcome", options=outcome_options, default=[], key="tab6_out_filter")
        else:
            outcome_filter = []
    with f_col4:
        ticker_filter = st.text_input("Search Ticker", "", key="tab6_ticker_search")

    if sec_filter:
        filtered_df = filtered_df[filtered_df["sector"].isin(sec_filter)]
    if cap_filter:
        filtered_df = filtered_df[filtered_df["cap_category"].isin(cap_filter)]
    if outcome_filter:
        filtered_df = filtered_df[filtered_df["target_outcome"].isin(outcome_filter)]
    if ticker_filter.strip():
        filtered_df = filtered_df[filtered_df["ticker"].str.contains(ticker_filter.strip().upper(), na=False)]

    active_stocks_in_view = sorted(filtered_df["ticker"].dropna().unique().tolist())
    st.caption(
        f"Showing **{len(filtered_df):,}** trades across **{len(active_stocks_in_view)}** stocks in the selected test window "
        f"(out of {len(active_df):,} total universe trades)."
    )

    display_cols = [
        "ticker", "name", "signal_date", "side", "trade_count_in_wave", "days_below_ema200_before_cross",
        "entry_reason", "entry_price", "ema200", "ema200_dist_pct", "target_outcome", "target_return",
        "target_days", "target_exit_date", "target_exit_price", "tp_price", "sl_price", "adx",
        "sector", "industry", "market_cap_b", "cap_category", "trailing_pe"
    ]
    avail_display_cols = [c for c in display_cols if c in filtered_df.columns]

    st.dataframe(
        filtered_df[avail_display_cols].sort_values(by="signal_date", ascending=False),
        use_container_width=True,
        height=360,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("🔍 Candlestick Visualizer with Supertrend Bands, EMA200, ADX & Exit Points")

    if active_stocks_in_view:
        ch_c1, ch_c2, ch_c3 = st.columns([1.0, 2.0, 1.0])
        with ch_c1:
            selected_ticker = st.selectbox(
                f"1️⃣ Choose Stock ({len(active_stocks_in_view)} in Test Window):",
                options=active_stocks_in_view,
                key="tab6_stock_picker",
            )
        stock_trades_df = filtered_df[filtered_df["ticker"] == selected_ticker].sort_values(by="signal_date", ascending=False)
        signal_choices = [
            f"{r_dt} | {str(r_side).upper()} @ ${float(r_px):.2f} | {r_out} ({float(r_ret):+.2f}% in {r_days}d)"
            for r_dt, r_side, r_px, r_out, r_ret, r_days in zip(
                stock_trades_df["signal_date"],
                stock_trades_df.get("side", pd.Series("long", index=stock_trades_df.index)),
                stock_trades_df["entry_price"],
                stock_trades_df.get("target_outcome", pd.Series("", index=stock_trades_df.index)),
                stock_trades_df.get("target_return", pd.Series(0.0, index=stock_trades_df.index)).fillna(0.0),
                stock_trades_df.get("target_days", pd.Series(0, index=stock_trades_df.index)).fillna(0),
            )
        ]
        with ch_c2:
            selected_choice = st.selectbox(
                f"2️⃣ Choose Signal for {selected_ticker} ({len(signal_choices)} Trades in Window):",
                options=signal_choices,
                key="tab6_signal_picker",
            )
        with ch_c3:
            st.markdown("<br>", unsafe_allow_html=True)
            render_chart_now = st.checkbox(
                "📈 Render Candlestick Chart",
                value=True,
                key="tab6_render_chart_cb",
                help="Uncheck to browse the table without rendering the chart, or keep checked to plot only the selected stock & signal.",
            )

        if render_chart_now and selected_choice:
            selected_date = selected_choice.split(" | ")[0]
            sel_row = stock_trades_df[stock_trades_df["signal_date"] == selected_date].iloc[0]

            t_price_df = price_dict.get(selected_ticker)
            if t_price_df is None or t_price_df.empty:
                t_price_df = fetch_stock_prices(
                    selected_ticker,
                    period=period_choice,
                    start=start_date_str,
                    end=end_date_str,
                )

            if t_price_df is not None and not t_price_df.empty:
                # Slice price history around the selected signal date (+450d warmup for EMA200) so chart renders 10x faster
                _sig_ts = pd.to_datetime(selected_date)
                _held_d = int(sel_row.get("target_days", primary_horizon) or primary_horizon)
                _slice_start = _sig_ts - pd.Timedelta(days=max(500, ema_length_choice * 2 + 120))
                _slice_end = _sig_ts + pd.Timedelta(days=max(180, _held_d * 2 + 90))
                _p_dts = pd.to_datetime(t_price_df["date"], errors="coerce")
                _sliced_pdf = t_price_df.loc[(_p_dts >= _slice_start) & (_p_dts <= _slice_end)].reset_index(drop=True)
                if len(_sliced_pdf) < ema_length_choice + 20:
                    _sliced_pdf = t_price_df

                chart_fig = generate_signal_candlestick_chart(
                    df=_sliced_pdf,
                    signal_date=selected_date,
                    ticker=selected_ticker,
                    forward_days=primary_horizon,
                    atr_length=atr_length_choice,
                    factor=factor_choice,
                    ema_length=ema_length_choice,
                    swing_lookback=swing_lookback_choice,
                    adx_threshold=adx_threshold_choice,
                    trade_record=sel_row,
                    evaluation_mode="strategy" if is_strategy_exit_mode else "horizon",
                )
                st.pyplot(chart_fig)
            else:
                st.warning(f"Could not load historical price data for {selected_ticker}.")
    else:
        st.info("No signals match the current test window and filter settings.")


with tab6:
    _render_signal_explorer_tab()

# ----------------- TAB 7: DATA & EXPORT -----------------
with tab7:
    st.subheader("Data Export & Cache Status")
    st.markdown("Download full backtested Supertrend signal results, strategy comparisons, and fundamental data:")

    csv_data = active_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Full Supertrend Signals Dataset (CSV)",
        data=csv_data,
        file_name=f"supertrend_{selected_strategy_key}_signals_and_fundamentals.csv",
        mime="text/csv",
    )

    if not sector_df.empty:
        sector_csv = sector_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Sector Analysis Report (CSV)",
            data=sector_csv,
            file_name=f"supertrend_{selected_strategy_key}_sector_analysis.csv",
            mime="text/csv",
        )

    comp_cached = st.session_state.get("strategy_comp_df", pd.DataFrame())
    if not comp_cached.empty:
        comp_csv = comp_cached.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download All 10 Supertrend Strategies Comparison (CSV)",
            data=comp_csv,
            file_name="supertrend_10_strategies_comparison.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.markdown("#### Database Cache Info")
    st.write(f"SQLite Cache Database: `{REPORTS_DIR.parent / 'data' / 'supertrend_cache.db'}`")
    st.write(f"Active Supertrend Strategy: **`{selected_strategy_meta['name']}`**")
    st.write(f"Total trades in active dataset: **{len(active_df)}**")

