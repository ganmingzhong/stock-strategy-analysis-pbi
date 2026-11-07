"""CLI Runner for Supertrend Strategy and Fundamental Stock Analysis.

Usage examples:
  python run_analysis.py
  python run_analysis.py --strategy trend --universe default --period 5y --days 5 10 20 60
  python run_analysis.py --tickers NVDA AAPL MSFT AMZN GOOGL --strategy tp
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Ensure safe stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd

from src.analysis import (
    analyze_by_industry,
    analyze_by_market_cap,
    analyze_by_month,
    analyze_by_pe,
    analyze_by_sector,
    analyze_by_year,
    analyze_correlations,
    calculate_group_metrics,
    find_best_factor_combinations,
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


def run_pipeline(
    tickers: List[str],
    strategy_mode: str = "trend",
    period: str = "5y",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    forward_days: List[int] = DEFAULT_FORWARD_DAYS,
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
    ema_length: int = DEFAULT_EMA_LENGTH,
    swing_lookback: int = DEFAULT_SWING_LOOKBACK,
    tp_multiplier: float = DEFAULT_TP_MULTIPLIER,
    max_trades: int = DEFAULT_MAX_TRADES,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    adx_trend_lookback: int = DEFAULT_ADX_TREND_LOOKBACK,
    long_only: bool = True,
    force_refresh: bool = False,
    save_charts: bool = True,
    primary_horizon: int = 20,
) -> pd.DataFrame:
    """Run full collection, Supertrend signal detection, fundamental merging, and analysis."""
    strat_meta = SUPERTREND_STRATEGIES.get(strategy_mode, SUPERTREND_STRATEGIES["trend"])
    window_desc = f"{start_date} -> {end_date}" if (start_date or end_date) else period
    print("=" * 80)
    print(f"[*] Starting Supertrend Quantitative Strategy Analysis")
    print(f"    Strategy Mode: {strat_meta['name']} [{strategy_mode}]")
    print(f"    Tickers count: {len(tickers)} | Historical Window: {window_desc}")
    print(f"    Forward holding days: {forward_days}")
    print(
        f"    Params: ATR({atr_length}, x{factor}) | EMA({ema_length}) | "
        f"Swing({swing_lookback}, TP={tp_multiplier}R) | ADX>={adx_threshold}"
    )
    print("=" * 80)

    # 1. Fetch benchmark SPY for Alpha calculation
    print(f"\n[1/5] Fetching benchmark ({BENCHMARK_TICKER}) data...")
    try:
        spy_df = fetch_stock_prices(
            BENCHMARK_TICKER,
            period=period,
            start=start_date,
            end=end_date,
            force_refresh=force_refresh,
        )
        print(f"      Benchmark {BENCHMARK_TICKER} loaded ({len(spy_df)} bars)")
    except Exception as exc:
        print(f"      [Warning] Could not load benchmark: {exc}")
        spy_df = pd.DataFrame()

    # 2. Fetch prices
    print(f"\n[2/5] Collecting historical prices for {len(tickers)} stocks...")
    def price_cb(curr: int, total: int, ticker: str):
        if curr % 10 == 0 or curr == total:
            print(f"      [{curr}/{total}] Fetching prices: {ticker}...")

    price_dict = fetch_batch_stock_prices(
        tickers,
        period=period,
        start=start_date,
        end=end_date,
        force_refresh=force_refresh,
        progress_callback=price_cb,
    )
    print(f"      Successfully collected prices for {len(price_dict)}/{len(tickers)} tickers.")

    # 3. Fetch fundamentals
    print(f"\n[3/5] Collecting fundamental data (Sector, Market Cap, P/E, Beta)...")
    def fund_cb(curr: int, total: int, ticker: str):
        if curr % 10 == 0 or curr == total:
            print(f"      [{curr}/{total}] Fetching fundamentals: {ticker}...")

    fundamentals_df = fetch_batch_fundamentals(
        tickers, force_refresh=force_refresh, progress_callback=fund_cb
    )
    print(f"      Successfully collected fundamentals for {len(fundamentals_df)} tickers.")

    # 4. Detect Supertrend signals & calculate strategy + forward returns
    print(f"\n[4/5] Detecting Supertrend signals ({strategy_mode}) and calculating returns...")
    all_events = []
    for ticker, df in price_dict.items():
        events = detect_supertrend_signals(
            df=df,
            ticker=ticker,
            strategy_mode=strategy_mode,
            atr_length=atr_length,
            factor=factor,
            ema_length=ema_length,
            swing_lookback=swing_lookback,
            tp_multiplier=tp_multiplier,
            max_trades=max_trades,
            adx_threshold=adx_threshold,
            adx_trend_lookback=adx_trend_lookback,
            long_only=long_only,
            benchmark_df=spy_df,
            forward_days=forward_days,
            start_date=start_date,
            end_date=end_date,
        )
        all_events.extend(events)

    print(f"      Total Supertrend signals detected: {len(all_events)}")
    if not all_events:
        print("[Notice] No Supertrend signals were triggered for the selected parameters.")
        return pd.DataFrame()

    signals_df = signals_to_dataframe(all_events, forward_days=forward_days)
    merged_df = merge_signals_with_fundamentals(signals_df, fundamentals_df)

    # Save detailed signals dataset
    signals_csv_path = REPORTS_DIR / "supertrend_signals_detailed.csv"
    merged_df.to_csv(signals_csv_path, index=False)
    print(f"      Detailed signals saved to: {signals_csv_path}")

    # Display Strategy Exit Performance
    strat_metrics = calculate_group_metrics(merged_df, return_col="target_return")
    print("\n" + "=" * 80)
    print(f"[*] STRATEGY EXIT PERFORMANCE ({strat_meta['short_name']})")
    print("=" * 80)
    print(f"  - Total Trades:      {strat_metrics['count']}")
    print(f"  - Strategy Win Rate: {strat_metrics['win_rate']:.1f}%")
    print(f"  - Mean Trade Return: {strat_metrics['mean_return']:+.2f}%")
    print(f"  - Median Return:     {strat_metrics['median_return']:+.2f}%")
    print(f"  - Profit Factor:     {strat_metrics['profit_factor']:.2f}")
    print(f"  - Avg Days Held:     {strat_metrics['avg_days_to_target']:.1f}d")

    # Display Fixed Forward Horizon Performance
    ret_col = f"return_{primary_horizon}d"
    if ret_col not in merged_df.columns:
        ret_col = f"return_{forward_days[0]}d"

    print("\n" + "=" * 80)
    print(f"[*] FIXED FORWARD HORIZON PERFORMANCE ({ret_col.upper()})")
    print("=" * 80)
    summary = generate_executive_summary(merged_df, return_col=ret_col)
    overall = summary["overall"]
    print(f"  - Total Signals:    {overall['count']}")
    print(f"  - Win Rate:         {overall['win_rate']:.1f}%")
    print(f"  - Mean Return:      {overall['mean_return']:+.2f}%")
    print(f"  - Median Return:    {overall['median_return']:+.2f}%")
    print(f"  - Profit Factor:    {overall['profit_factor']:.2f}")
    print(f"  - Avg Peak Gain:    {overall['avg_mfe']:+.2f}%")
    print(f"  - Avg Max Drawdown: {overall['avg_mae']:+.2f}%")
    if summary["avg_alpha"] is not None:
        print(f"  - Average Alpha:    {summary['avg_alpha']:+.2f}% (vs {BENCHMARK_TICKER})")

    # Sector Breakdown
    sector_df = analyze_by_sector(merged_df, return_col="target_return")
    if not sector_df.empty:
        print("\n" + "-" * 80)
        print(f"[*] PERFORMANCE BY SECTOR (STRATEGY EXIT)")
        print("-" * 80)
        display_cols = ["sector", "count", "win_rate", "mean_return", "median_return", "profit_factor"]
        print(sector_df[display_cols].to_string(index=False))
        sector_csv = REPORTS_DIR / f"sector_performance_{strategy_mode}.csv"
        sector_df.to_csv(sector_csv, index=False)

    # Sub-Industry Breakdown (Top 12)
    industry_df = analyze_by_industry(merged_df, return_col="target_return")
    if not industry_df.empty:
        print("\n" + "-" * 80)
        print(f"[*] PERFORMANCE BY SUB-INDUSTRY (TOP 12)")
        print("-" * 80)
        disp_ind_cols = ["industry", "sector", "count", "win_rate", "mean_return", "median_return", "profit_factor"]
        print(industry_df.head(12)[disp_ind_cols].to_string(index=False))
        ind_csv = REPORTS_DIR / f"industry_performance_{strategy_mode}.csv"
        industry_df.to_csv(ind_csv, index=False)

    # Year-by-Year Breakdown
    year_df = analyze_by_year(merged_df, return_col="target_return")
    if not year_df.empty:
        print("\n" + "-" * 80)
        print(f"[*] YEAR-BY-YEAR PERFORMANCE")
        print("-" * 80)
        disp_yr_cols = ["year", "count", "win_rate", "mean_return", "median_return", "profit_factor"]
        avail_yr_cols = [c for c in disp_yr_cols if c in year_df.columns]
        print(year_df[avail_yr_cols].to_string(index=False))
        yr_csv = REPORTS_DIR / f"yearly_performance_{strategy_mode}.csv"
        year_df.to_csv(yr_csv, index=False)

    # Monthly Seasonality Breakdown
    month_df = analyze_by_month(merged_df, return_col="target_return")
    if not month_df.empty:
        print("\n" + "-" * 80)
        print(f"[*] MONTHLY SEASONALITY PATTERN")
        print("-" * 80)
        disp_mo_cols = ["month", "count", "win_rate", "mean_return", "median_return", "profit_factor"]
        print(month_df[disp_mo_cols].to_string(index=False))
        mo_csv = REPORTS_DIR / f"monthly_seasonality_{strategy_mode}.csv"
        month_df.to_csv(mo_csv, index=False)

    # Market Cap Breakdown
    cap_df = analyze_by_market_cap(merged_df, return_col="target_return")
    if not cap_df.empty:
        print("\n" + "-" * 80)
        print(f"[*] PERFORMANCE BY MARKET CAPITALIZATION")
        print("-" * 80)
        display_cols = ["cap_category", "count", "win_rate", "mean_return", "median_return", "profit_factor"]
        print(cap_df[display_cols].to_string(index=False))
        cap_csv = REPORTS_DIR / f"market_cap_performance_{strategy_mode}.csv"
        cap_df.to_csv(cap_csv, index=False)

    # P/E Ratio Breakdown
    pe_df = analyze_by_pe(merged_df, return_col="target_return")
    if not pe_df.empty:
        print("\n" + "-" * 80)
        print(f"[*] PERFORMANCE BY P/E VALUATION TIER")
        print("-" * 80)
        display_cols = ["pe_category", "count", "win_rate", "mean_return", "median_return", "profit_factor"]
        print(pe_df[display_cols].to_string(index=False))
        pe_csv = REPORTS_DIR / f"pe_valuation_performance_{strategy_mode}.csv"
        pe_df.to_csv(pe_csv, index=False)

    # Correlation Analysis
    corr_df = analyze_correlations(merged_df)
    if not corr_df.empty:
        print("\n" + "-" * 80)
        print("[*] FACTOR CORRELATIONS WITH RETURNS")
        print("-" * 80)
        print(corr_df.to_string(index=False))
        corr_csv = REPORTS_DIR / "factor_correlations.csv"
        corr_df.to_csv(corr_csv, index=False)

    # Multi-Factor Combination Optimizer
    best_combos = find_best_factor_combinations(
        merged_df,
        return_col="target_return",
        factor_cols=["sector", "cap_category", "pe_category"],
        min_signals=5,
        top_n=10,
    )
    if not best_combos.empty:
        print("\n" + "-" * 80)
        print(f"[*] TOP MULTI-FACTOR COMBINATIONS")
        print("-" * 80)
        score_col = "supertrend_score" if "supertrend_score" in best_combos.columns else best_combos.columns[-1]
        disp_cols = ["combination", "count", "win_rate", "mean_return", "profit_factor", score_col]
        print(best_combos[disp_cols].to_string(index=False))
        combo_csv = REPORTS_DIR / "best_combinations_summary.csv"
        best_combos.to_csv(combo_csv, index=False)

    # 5. Compare All 10 Supertrend Strategies (excluding weekly EMA filter)
    print(f"\n[5/5] Comparing All 10 Supertrend Strategies across {len(price_dict)} tickers...")
    comp_df = compare_all_supertrend_strategies(
        price_dict=price_dict,
        atr_length=atr_length,
        factor=factor,
        ema_length=ema_length,
        swing_lookback=swing_lookback,
        tp_multiplier=tp_multiplier,
        max_trades=max_trades,
        adx_threshold=adx_threshold,
        adx_trend_lookback=adx_trend_lookback,
        long_only=long_only,
        start_date=start_date,
        end_date=end_date,
    )
    if not comp_df.empty:
        print("\n" + "=" * 80)
        print("[*] 10-STRATEGY SUPERTREND BENCHMARK (EXCLUDING WEEKLY EMA FILTER)")
        print("=" * 80)
        comp_cols = [
            "strategy_key",
            "short_name",
            "exit_mode",
            "count",
            "win_rate",
            "mean_return",
            "median_return",
            "profit_factor",
            "avg_days_held",
            "supertrend_score",
        ]
        print(comp_df[comp_cols].to_string(index=False))
        comp_csv = REPORTS_DIR / "supertrend_10_strategies_comparison.csv"
        comp_df.to_csv(comp_csv, index=False)
        print(f"      Saved 10-strategy benchmark to: {comp_csv}")

    # 6. TP Multiplier Sensitivity & Optimal Sector TP Analysis
    print(f"\n[6/6] Evaluating TP Multiplier Sensitivity (1.0R to 5.0R) & Optimal Sector TP...")
    overall_tp_df, sector_tp_grid_df, best_sector_tp_df = analyze_tp_multiplier_sensitivity(
        price_dict=price_dict,
        fundamentals_df=fundamentals_df,
        strategy_mode=strategy_mode,
        atr_length=atr_length,
        factor=factor,
        ema_length=ema_length,
        swing_lookback=swing_lookback,
        max_trades=max_trades,
        adx_threshold=adx_threshold,
        adx_trend_lookback=adx_trend_lookback,
        long_only=long_only,
        start_date=start_date,
        end_date=end_date,
    )
    if not overall_tp_df.empty:
        print("\n" + "=" * 80)
        print(f"[*] TP MULTIPLIER IMPACT ON WIN RATE & RETURN ({overall_tp_df['strategy_mode'].iloc[0]})")
        print("=" * 80)
        tp_cols = [
            "tp_multiplier", "count", "tp_hits", "sl_hits", "win_rate",
            "mean_return", "median_return", "profit_factor", "avg_days_held", "supertrend_score"
        ]
        print(overall_tp_df[tp_cols].to_string(index=False))
        overall_tp_df.to_csv(REPORTS_DIR / "tp_multiplier_overall_sensitivity.csv", index=False)

    if not best_sector_tp_df.empty:
        print("\n" + "=" * 80)
        print("[*] OPTIMAL TP MULTIPLIER BY SECTOR")
        print("=" * 80)
        print(best_sector_tp_df.to_string(index=False))
        best_sector_tp_df.to_csv(REPORTS_DIR / "tp_multiplier_optimal_by_sector.csv", index=False)
        sector_tp_grid_df.to_csv(REPORTS_DIR / "tp_multiplier_sector_grid.csv", index=False)

    # Save sample charts
    if save_charts and not merged_df.empty:
        from src.visualizer import generate_signal_candlestick_chart
        charts_dir = REPORTS_DIR / "charts"
        charts_dir.mkdir(parents=True, exist_ok=True)
        valid_trades = merged_df.dropna(subset=["target_return"]).sort_values(by="target_return", ascending=False)
        top_trades = valid_trades.head(3)
        print(f"\n[Charts] Generating sample Supertrend charts in {charts_dir}...")
        for _, trade in top_trades.iterrows():
            t_sym = trade["ticker"]
            t_date = trade["signal_date"]
            if t_sym in price_dict:
                out_path = charts_dir / f"{t_sym}_{strategy_mode}_{t_date}_chart.png"
                try:
                    generate_signal_candlestick_chart(
                        price_dict[t_sym],
                        signal_date=t_date,
                        ticker=t_sym,
                        output_path=out_path,
                        forward_days=primary_horizon,
                        atr_length=atr_length,
                        factor=factor,
                        ema_length=ema_length,
                        swing_lookback=swing_lookback,
                        adx_threshold=adx_threshold,
                        trade_record=trade,
                        evaluation_mode="strategy",
                    )
                    print(f"         Chart saved: {out_path.name}")
                except Exception as c_err:
                    print(f"         Failed to generate chart for {t_sym}: {c_err}")

    print("\n" + "=" * 80)
    print("[OK] Supertrend Analysis Pipeline Complete! Reports written to 'reports/' directory.")
    print("=" * 80)
    return merged_df


def main():
    parser = argparse.ArgumentParser(description="Supertrend Strategy Stock Return & Fundamental Analysis")
    parser.add_argument(
        "--strategy",
        type=str,
        default="trend",
        choices=list(SUPERTREND_STRATEGIES.keys()),
        help="Supertrend strategy mode (10 modes available, excluding weekly EMA filter)",
    )
    parser.add_argument(
        "--universe",
        type=str,
        default="default",
        choices=["default", "prime_2000_2016", "hk", "hsi", "hsi_mainland", "sp100", "sp500", "tech", "cross_cap"],
        help=(
            "Predefined ticker universe: 'default' (49 tickers), 'prime_2000_2016' (36 Classic 2000-2016 Prime Stocks), "
            "'hsi'/'hk' (56 HSI Mainland China + HK stocks), 'hsi_mainland' (50 HSI Mainland China stocks), "
            "'sp100', 'sp500', 'tech', or 'cross_cap'"
        ),
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Custom list of stock ticker symbols (e.g. --tickers AAPL MSFT NVDA)",
    )
    parser.add_argument("--period", type=str, default="5y", help="Historical price period (e.g. 3y, 5y, 10y, max)")
    parser.add_argument("--start-date", type=str, default=None, help="Custom start date YYYY-MM-DD (e.g. 2000-01-01)")
    parser.add_argument("--end-date", type=str, default=None, help="Custom end date YYYY-MM-DD (e.g. 2016-12-31)")
    parser.add_argument(
        "--days",
        nargs="+",
        type=int,
        default=DEFAULT_FORWARD_DAYS,
        help="Forward return holding periods in days (e.g. --days 5 10 20 60)",
    )
    parser.add_argument("--atr-length", type=int, default=DEFAULT_ATR_LENGTH, help="Supertrend ATR length (default 14)")
    parser.add_argument("--factor", type=float, default=DEFAULT_FACTOR, help="Supertrend ATR factor (default 3.0)")
    parser.add_argument("--ema-length", type=int, default=DEFAULT_EMA_LENGTH, help="EMA filter length (default 200)")
    parser.add_argument("--swing-lookback", type=int, default=DEFAULT_SWING_LOOKBACK, help="Swing High/Low lookback")
    parser.add_argument("--tp-multiplier", type=float, default=DEFAULT_TP_MULTIPLIER, help="Take-Profit RR multiplier")
    parser.add_argument("--max-trades", type=int, default=DEFAULT_MAX_TRADES, help="Max trades per trend cycle")
    parser.add_argument("--adx-threshold", type=float, default=DEFAULT_ADX_THRESHOLD, help="ADX threshold")
    parser.add_argument("--allow-short", action="store_true", help="Include Short trades in addition to Long trades")
    parser.add_argument("--force-refresh", action="store_true", help="Force re-download data from Yahoo Finance")
    parser.add_argument("--no-charts", action="store_true", help="Disable generating sample chart PNGs")
    parser.add_argument("--horizon", type=int, default=20, help="Primary forward return horizon for summary displays")

    args = parser.parse_args()

    start_date_val = args.start_date
    end_date_val = args.end_date
    period_val = args.period

    if args.tickers:
        ticker_list = [t.upper() for t in args.tickers]
    elif args.universe == "prime_2000_2016":
        ticker_list = CLASSIC_PRIME_2000_2016_TICKERS
        if start_date_val is None:
            start_date_val = "2000-01-01"
        if end_date_val is None:
            end_date_val = "2016-12-31"
        period_val = "max"
    elif args.universe in ("hk", "hsi"):
        ticker_list = HK_TOP_TICKERS
    elif args.universe == "hsi_mainland":
        ticker_list = HSI_MAINLAND_TICKERS
    elif args.universe == "sp100":
        ticker_list = SP100_TICKERS
    elif args.universe == "sp500":
        ticker_list = SP500_TICKERS
    elif args.universe == "tech":
        ticker_list = TECH_EXPANDED_TICKERS
    elif args.universe == "cross_cap":
        ticker_list = CROSS_CAP_UNIVERSE
    else:
        ticker_list = REFERENCE_49_TICKERS

    if start_date_val or end_date_val:
        period_val = "max"

    run_pipeline(
        tickers=ticker_list,
        strategy_mode=args.strategy,
        period=period_val,
        start_date=start_date_val,
        end_date=end_date_val,
        forward_days=args.days,
        atr_length=args.atr_length,
        factor=args.factor,
        ema_length=args.ema_length,
        swing_lookback=args.swing_lookback,
        tp_multiplier=args.tp_multiplier,
        max_trades=args.max_trades,
        adx_threshold=args.adx_threshold,
        long_only=not args.allow_short,
        force_refresh=args.force_refresh,
        save_charts=not args.no_charts,
        primary_horizon=args.horizon,
    )


if __name__ == "__main__":
    main()

