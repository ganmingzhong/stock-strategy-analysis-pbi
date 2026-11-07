"""Supertrend Stock Return & Fundamental Quantitative Analysis Dashboard.

Interactive Streamlit Application to analyze historical Supertrend strategy returns
(implementing the 10 Supertrend strategies from Stock Market Analysis, excluding Weekly EMA filter)
and their relationships with fundamental metrics (Sector, Market Cap, P/E, Beta, etc.).
Page design and settings modeled after Vegas Chart Analysis.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analysis import (
    analyze_by_industry,
    analyze_by_market_cap,
    analyze_by_month,
    analyze_by_pe,
    analyze_by_sector,
    analyze_by_year,
    analyze_correlations,
    calculate_group_metrics,
    calculate_target_strategy_metrics,
    filter_signals_by_criteria,
    find_best_factor_combinations,
    find_best_factor_combinations_target,
    generate_executive_summary,
    merge_signals_with_fundamentals,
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
    create_industry_bar_chart_plotly,
    create_monthly_seasonality_plotly,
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
    "TP Multiplier (Risk-Reward Ratio)",
    min_value=0.5,
    max_value=5.0,
    value=float(DEFAULT_TP_MULTIPLIER),
    step=0.1,
    help="Used by Swing TP/SL exit strategies: TP = Entry + TP_Multiplier * (Entry - Swing_Low).",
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

max_trades_choice = st.sidebar.slider("Max Trades per EMA Trend Wave", min_value=1, max_value=10, value=DEFAULT_MAX_TRADES, step=1)
trade_count_logic_label = st.sidebar.selectbox(
    "Trade Count Reset Logic",
    options=[
        "legacy (Reset when Flat on EMA Cross)",
        "reset_on_ema_cross (Always Reset on EMA200 Cross)",
    ],
    index=0,
)
trade_count_logic_choice = "reset_on_ema_cross" if "reset_on_ema_cross" in trade_count_logic_label else "legacy"
long_only_choice = st.sidebar.checkbox("Long Only Mode (Equities Default)", value=True)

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
            )
            all_events.extend(evs)

        if progress_bar:
            progress_bar.progress(90)

        if all_events:
            sig_df = signals_to_dataframe(all_events, forward_days=forward_days_selected)
            merged_df = merge_signals_with_fundamentals(sig_df, fund_df)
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
    adx_threshold_choice,
    adx_lookback_choice,
    long_only_choice,
    trade_count_logic_choice,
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
elif st.session_state["merged_df"].empty or not st.session_state["price_dict"]:
    # Auto-load from local SQLite cache on first launch if available
    with st.spinner("Loading cached stock data and running initial Supertrend strategy scan..."):
        execute_supertrend_scan(show_progress=False)
        st.session_state["last_run_signature"] = current_signature

df = st.session_state.get("merged_df", pd.DataFrame())
price_dict = st.session_state.get("price_dict", {})
fund_df = st.session_state.get("fund_df", pd.DataFrame())

if is_strategy_exit_mode:
    active_df = df
    ret_col = "target_return"
    t_summary = calculate_target_strategy_metrics(active_df)
    exit_desc = (
        f"Swing TP (`{tp_multiplier_choice:.1f}R`) / Swing SL (`{swing_lookback_choice}d`)"
        if is_tp_strategy
        else "Supertrend Trend-Flip Exit"
    )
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

# ----------------- DASHBOARD TABS (MATCHING VEGAS CHART ANALYSIS) -----------------
tab1, tab_opt, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Executive Overview",
    "🎯 Strategy Optimizer & Best Combos",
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

# ----------------- TAB 6: SIGNAL EXPLORER & SUPERTREND CHARTS -----------------
with tab6:
    st.subheader("Interactive Signal Explorer & Supertrend Candlestick Viewer")

    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        sec_filter = st.multiselect("Filter by Sector", options=sorted(active_df["sector"].dropna().unique().tolist()))
    with f_col2:
        cap_filter = st.multiselect("Filter by Market Cap Tier", options=sorted(active_df["cap_category"].dropna().unique().tolist()))
    with f_col3:
        if "target_outcome" in active_df.columns:
            outcome_options = sorted(active_df["target_outcome"].dropna().unique().tolist())
            outcome_filter = st.multiselect("Filter by Outcome", options=outcome_options, default=[])
        else:
            outcome_filter = []
    with f_col4:
        ticker_filter = st.text_input("Search Ticker", "")

    filtered_df = active_df.copy()
    if sec_filter:
        filtered_df = filtered_df[filtered_df["sector"].isin(sec_filter)]
    if cap_filter:
        filtered_df = filtered_df[filtered_df["cap_category"].isin(cap_filter)]
    if outcome_filter:
        filtered_df = filtered_df[filtered_df["target_outcome"].isin(outcome_filter)]
    if ticker_filter.strip():
        filtered_df = filtered_df[filtered_df["ticker"].str.contains(ticker_filter.strip().upper())]

    st.write(f"Showing **{len(filtered_df)}** of {len(active_df)} trades:")

    display_cols = [
        "ticker", "name", "signal_date", "side", "entry_reason", "entry_price",
        "target_outcome", "target_return", "target_days", "target_exit_date", "target_exit_price",
        "tp_price", "sl_price", "adx", "sector", "industry", "cap_category", "trailing_pe"
    ]
    avail_display_cols = [c for c in display_cols if c in filtered_df.columns]

    st.dataframe(
        filtered_df[avail_display_cols].sort_values(by="signal_date", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("🔍 Candlestick Visualizer with Supertrend Bands, EMA200, ADX & Exit Points")
    st.markdown("Select a signal below to view its candlestick chart, Supertrend Bullish/Bearish bands, EMA200 baseline, ADX panel, and realized exit trajectory:")

    signal_choices = [
        f"{row['ticker']} | {row['signal_date']} | {str(row.get('side', 'long')).upper()} @ ${row['entry_price']:.2f} | {row.get('target_outcome', '')} ({row.get('target_return', 0):+.2f}% Day {row.get('target_days', '')})"
        for _, row in filtered_df.iterrows()
    ]

    if signal_choices:
        selected_choice = st.selectbox("Choose Signal to Plot", signal_choices)
        selected_ticker = selected_choice.split(" | ")[0]
        selected_date = selected_choice.split(" | ")[1]
        sel_row = filtered_df[(filtered_df["ticker"] == selected_ticker) & (filtered_df["signal_date"] == selected_date)].iloc[0]

        t_price_df = price_dict.get(selected_ticker)
        if t_price_df is None or t_price_df.empty:
            t_price_df = fetch_stock_prices(
                selected_ticker,
                period=period_choice,
                start=start_date_str,
                end=end_date_str,
            )

        if not t_price_df.empty:
            chart_fig = generate_signal_candlestick_chart(
                df=t_price_df,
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
        st.info("No signals match the current filters.")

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

