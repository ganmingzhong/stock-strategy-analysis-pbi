"""Fundamental and statistical analysis engine for Supertrend signals."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


EMA200_BUCKET_ORDER = [
    "0. Below EMA200 (<0%)",
    "1. Near EMA200 (0% - 5%)",
    "2. Early Trend (5% - 10%)",
    "3. Momentum Zone (10% - 20%)",
    "4. Extended (20% - 35%)",
    "5. Overextended (>35%)",
]


def attach_ema200_distance_columns(signals_df: pd.DataFrame) -> pd.DataFrame:
    """Attach Power BI trade-level ID and Entry Price vs. EMA200 distance columns (`id`, `ema200_dist_pct`, `ema200_dist_bucket`, `ema200_to_risk_ratio`)."""
    if signals_df.empty:
        return signals_df

    out = signals_df.copy()
    if "ticker" in out.columns and "signal_date" in out.columns:
        dt_fmt = pd.to_datetime(out["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna(out["signal_date"].astype(str))
        out["id"] = out["ticker"].astype(str) + "_" + dt_fmt

    if "entry_price" in out.columns and "ema200" in out.columns:
        entry_px = pd.to_numeric(out["entry_price"], errors="coerce").to_numpy(dtype=float)
        ema_val = pd.to_numeric(out["ema200"], errors="coerce").to_numpy(dtype=float)
        valid_ema = np.isfinite(entry_px) & np.isfinite(ema_val) & (ema_val > 0)
        dist_pct = np.where(valid_ema, ((entry_px - ema_val) / ema_val) * 100.0, np.nan)
        out["ema200_dist_pct"] = np.round(dist_pct, 2)

        buckets = np.select(
            [
                ~valid_ema,
                dist_pct < 0.0,
                dist_pct <= 5.0,
                dist_pct <= 10.0,
                dist_pct <= 20.0,
                dist_pct <= 35.0,
            ],
            [
                "Unknown",
                "0. Below EMA200 (<0%)",
                "1. Near EMA200 (0% - 5%)",
                "2. Early Trend (5% - 10%)",
                "3. Momentum Zone (10% - 20%)",
                "4. Extended (20% - 35%)",
            ],
            default="5. Overextended (>35%)",
        )
        out["ema200_dist_bucket"] = buckets

        if "swing_low" in out.columns:
            sw_low = pd.to_numeric(out["swing_low"], errors="coerce").to_numpy(dtype=float)
            risk = entry_px - sw_low
            valid_risk = valid_ema & np.isfinite(risk) & (risk > 1e-9)
            out["ema200_to_risk_ratio"] = np.round(
                np.where(valid_risk, (entry_px - ema_val) / np.where(valid_risk, risk, 1.0), np.nan),
                2,
            )
    return out


def analyze_ema200_distance(
    df: pd.DataFrame,
    return_col: str = "target_return",
) -> Dict[str, pd.DataFrame]:
    """Analyze trade-level and bucket-level relationship between (Entry Price - EMA200) / EMA200 % and target_return."""
    empty_res = {
        "bucket_summary": pd.DataFrame(),
        "sector_bucket_df": pd.DataFrame(),
        "trade_level_df": pd.DataFrame(),
    }
    if df.empty or return_col not in df.columns:
        return empty_res

    work = attach_ema200_distance_columns(df)
    if "ema200_dist_pct" not in work.columns:
        return empty_res

    work = work[work["ema200_dist_pct"].notna() & pd.to_numeric(work[return_col], errors="coerce").notna()].copy()
    if "target_outcome" in work.columns:
        work = work[work["target_outcome"] != "Open / In Progress"].copy()
    if work.empty:
        return empty_res

    # 1. Bucket Summary matching Power BI Win Rate_S% and Profit Factor_S
    bucket_rows = []
    for b_label in EMA200_BUCKET_ORDER:
        grp = work[work["ema200_dist_bucket"] == b_label]
        if grp.empty:
            continue
        m = calculate_group_metrics(grp, return_col=return_col)
        if m["count"] == 0:
            continue
        rets = pd.to_numeric(grp[return_col], errors="coerce").dropna().to_numpy(dtype=float)
        bucket_rows.append({
            "ema200_dist_bucket": b_label,
            "count": m["count"],
            "wins": int((rets > 0).sum()),
            "losses": int((rets < 0).sum()),
            "win_rate": m["win_rate"],
            "mean_return": m["mean_return"],
            "median_return": m["median_return"],
            "sum_return": round(float(np.sum(rets)), 2),
            "profit_factor": m["profit_factor"],
            "avg_days_to_target": m["avg_days_to_target"],
            "avg_ema200_dist_pct": round(float(grp["ema200_dist_pct"].mean()), 2),
        })
    bucket_summary = pd.DataFrame(bucket_rows)

    # 2. Sector x EMA200_Dist_Bucket Matrix
    sector_rows = []
    if "sector" in work.columns:
        for (sec, b_label), grp in work.groupby(["sector", "ema200_dist_bucket"], sort=False):
            if pd.isna(sec) or str(sec).strip() in ("", "Unknown") or b_label not in EMA200_BUCKET_ORDER:
                continue
            m = calculate_group_metrics(grp, return_col=return_col)
            if m["count"] == 0:
                continue
            sector_rows.append({
                "sector": str(sec),
                "ema200_dist_bucket": b_label,
                "count": m["count"],
                "win_rate": m["win_rate"],
                "mean_return": m["mean_return"],
                "profit_factor": m["profit_factor"],
            })
    sector_bucket_df = pd.DataFrame(sector_rows)

    # 3. Trade-Level DataFrame with id = ticker_signal_date
    keep_cols = [
        c for c in [
            "id", "ticker", "name", "sector", "industry", "signal_date",
            "trade_count_in_wave", "days_below_ema200_before_cross",
            "entry_price", "ema200", "ema200_dist_pct", "ema200_dist_bucket", "ema200_to_risk_ratio",
            "supertrend", "adx", "swing_low", "tp_price", "sl_price",
            "target_outcome", return_col, "target_days", "exit_date", "exit_price", "market_cap_b"
        ]
        if c in work.columns
    ]
    trade_level_df = work[keep_cols].sort_values(by=["signal_date", "ticker"], ascending=[False, True]).reset_index(drop=True)

    return {
        "bucket_summary": bucket_summary,
        "sector_bucket_df": sector_bucket_df,
        "trade_level_df": trade_level_df,
    }


def attach_historical_market_cap(
    signals_df: pd.DataFrame,
    price_dict: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Compute point-in-time historical market cap = historical_share_price * split_adjusted_shares_outstanding.

    Because historical prices in price_cache and signals_df ('entry_price', 'exit_price') are split-adjusted,
    split_adjusted_shares_outstanding = current_market_cap / latest_split_adjusted_close_price.
    Multiplying historical split-adjusted share price(t) by split_adjusted_shares_outstanding yields the
    exact point-in-time market capitalization at date t without split distortion or lookahead bias.
    """
    if signals_df.empty or "market_cap" not in signals_df.columns or "ticker" not in signals_df.columns:
        return signals_df

    out = signals_df.copy()
    mcap_num = pd.to_numeric(out["market_cap"], errors="coerce")
    entry_px = pd.to_numeric(out.get("entry_price"), errors="coerce")
    exit_px = pd.to_numeric(out.get("exit_price"), errors="coerce")

    # Determine latest split-adjusted reference price per ticker
    latest_px_map: Dict[str, float] = {}
    if price_dict:
        for sym, pdf in price_dict.items():
            if pdf is not None and not pdf.empty and "close" in pdf.columns:
                c_last = pd.to_numeric(pdf["close"].iloc[-1], errors="coerce")
                if pd.notna(c_last) and float(c_last) > 0:
                    latest_px_map[str(sym)] = float(c_last)

    # Fallback for any ticker not in price_dict: use chronologically last exit_price (or entry_price) in signals_df
    missing_syms = set(out["ticker"].dropna().astype(str).unique()) - set(latest_px_map.keys())
    if missing_syms:
        sub = out[out["ticker"].astype(str).isin(missing_syms)].copy()
        if "signal_date" in sub.columns:
            sub["_tmp_dt"] = pd.to_datetime(sub["signal_date"], errors="coerce")
            sub.sort_values("_tmp_dt", inplace=True)
        for sym, grp in sub.groupby("ticker", sort=False):
            px_val = pd.to_numeric(grp["exit_price"].iloc[-1], errors="coerce") if "exit_price" in grp.columns else np.nan
            if pd.isna(px_val) or float(px_val) <= 0:
                px_val = pd.to_numeric(grp["entry_price"].iloc[-1], errors="coerce") if "entry_price" in grp.columns else np.nan
            if pd.notna(px_val) and float(px_val) > 0:
                latest_px_map[str(sym)] = float(px_val)

    latest_px_ser = out["ticker"].astype(str).map(latest_px_map)
    valid_ref = latest_px_ser.notna() & (latest_px_ser > 0) & mcap_num.notna() & (mcap_num > 0)

    # Split-adjusted shares outstanding = Latest Market Cap / Latest Split-Adjusted Share Price
    shares_out = np.where(valid_ref, mcap_num / latest_px_ser, np.nan)
    out["shares_outstanding"] = shares_out

    # Point-in-time historical market cap = Historical Share Price(t) * Shares Outstanding
    ref_hist_px = np.where(entry_px.notna() & (entry_px > 0), entry_px, exit_px)
    hist_mcap = np.where(
        pd.notna(shares_out) & pd.notna(ref_hist_px) & (ref_hist_px > 0),
        ref_hist_px * shares_out,
        mcap_num,
    )
    out["current_market_cap"] = mcap_num
    out["historical_market_cap"] = hist_mcap
    out = attach_ema200_distance_columns(out)
    return out


def merge_signals_with_fundamentals(
    signals_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    price_dict: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Merge signal events with stock fundamentals on ticker and attach point-in-time historical market cap."""
    if signals_df.empty:
        return pd.DataFrame()
    if fundamentals_df.empty:
        return signals_df.copy()

    merged = pd.merge(signals_df, fundamentals_df, on="ticker", how="left")
    merged = attach_historical_market_cap(merged, price_dict=price_dict)
    if "market_cap" in merged.columns:
        merged["log_market_cap"] = merged["market_cap"].apply(
            lambda x: np.log10(x) if pd.notna(x) and x > 0 else np.nan
        )
    return merged


def calculate_group_metrics(df: pd.DataFrame, return_col: str = "target_return") -> Dict[str, Any]:
    """Calculate summary metrics for a given subset of return data."""
    valid = df.dropna(subset=[return_col])
    if valid.empty:
        return {
            "count": 0,
            "win_rate": 0.0,
            "mean_return": 0.0,
            "median_return": 0.0,
            "std_return": 0.0,
            "profit_factor": 0.0,
            "avg_mfe": 0.0,
            "avg_mae": 0.0,
            "max_return": 0.0,
            "min_return": 0.0,
            "target_hits": 0,
            "stop_hits": 0,
            "timeouts": 0,
            "target_hit_rate": 0.0,
            "stop_rate": 0.0,
            "timeout_rate": 0.0,
            "avg_days_to_target": 0.0,
        }

    returns = valid[return_col].values
    wins = returns[returns > 0]
    losses = returns[returns < 0]

    win_rate = (len(wins) / len(returns)) * 100.0 if len(returns) > 0 else 0.0
    mean_ret = float(np.mean(returns))
    median_ret = float(np.median(returns))
    std_ret = float(np.std(returns)) if len(returns) > 1 else 0.0

    sum_gain = float(np.sum(wins)) if len(wins) > 0 else 0.0
    sum_loss = abs(float(np.sum(losses))) if len(losses) > 0 else 0.0
    profit_factor = round(sum_gain / sum_loss, 2) if sum_loss > 0 else (99.0 if sum_gain > 0 else 0.0)

    mfe_col = return_col.replace("return_", "mfe_") if return_col.startswith("return_") else "mfe_20d"
    mae_col = return_col.replace("return_", "mae_") if return_col.startswith("return_") else "mae_20d"
    avg_mfe = float(valid[mfe_col].mean()) if mfe_col in valid.columns and not valid[mfe_col].dropna().empty else 0.0
    avg_mae = float(valid[mae_col].mean()) if mae_col in valid.columns and not valid[mae_col].dropna().empty else 0.0

    has_target = "target_outcome" in valid.columns
    if return_col == "target_return" and has_target:
        target_hits = int(
            valid["target_outcome"].isin(
                ["Target Hit", "Supertrend Win", "Supertrend Exit (Gain)", "Supertrend Exit"]
            ).sum()
        )
        stop_hits = int(
            valid["target_outcome"].isin(
                ["Stop Loss", "Supertrend Loss", "Supertrend Exit (Loss)"]
            ).sum()
        )
        timeouts = int((valid["target_outcome"] == "Timeout").sum())
    else:
        target_hits = len(wins)
        stop_hits = len(losses)
        timeouts = int((returns == 0).sum())

    total_n = len(returns)
    target_hit_rate = round((target_hits / total_n) * 100.0, 1) if total_n > 0 else 0.0
    stop_rate = round((stop_hits / total_n) * 100.0, 1) if total_n > 0 else 0.0
    timeout_rate = round((timeouts / total_n) * 100.0, 1) if total_n > 0 else 0.0

    if return_col == "target_return" and has_target:
        win_rate = round((len(wins) / total_n) * 100.0, 1) if total_n > 0 else 0.0

    avg_days_to_target = 0.0
    if has_target and "target_days" in valid.columns:
        hit_subset = valid[
            valid["target_outcome"].isin(
                ["Target Hit", "Supertrend Win", "Supertrend Exit (Gain)", "Supertrend Exit"]
            )
        ]
        if not hit_subset.empty:
            avg_days_to_target = round(float(hit_subset["target_days"].mean()), 1)
        elif not valid["target_days"].dropna().empty:
            avg_days_to_target = round(float(valid["target_days"].mean()), 1)

    return {
        "count": total_n,
        "win_rate": round(win_rate, 2),
        "mean_return": round(mean_ret, 2),
        "median_return": round(median_ret, 2),
        "std_return": round(std_ret, 2),
        "profit_factor": profit_factor,
        "avg_mfe": round(avg_mfe, 2),
        "avg_mae": round(avg_mae, 2),
        "max_return": round(float(np.max(returns)), 2),
        "min_return": round(float(np.min(returns)), 2),
        "target_hits": target_hits,
        "stop_hits": stop_hits,
        "timeouts": timeouts,
        "target_hit_rate": target_hit_rate,
        "stop_rate": stop_rate,
        "timeout_rate": timeout_rate,
        "avg_days_to_target": avg_days_to_target,
    }


def analyze_by_sector(df: pd.DataFrame, return_col: str = "target_return") -> pd.DataFrame:
    """Group analysis by stock Sector."""
    if df.empty or return_col not in df.columns or "sector" not in df.columns:
        return pd.DataFrame()

    records = []
    for sector, group in df.groupby("sector"):
        if pd.isna(sector) or str(sector).strip() == "" or sector == "Unknown":
            continue
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["sector"] = sector
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        res.sort_values(by="mean_return", ascending=False, inplace=True)
        cols = ["sector"] + [c for c in res.columns if c != "sector"]
        res = res[cols]
    return res


def analyze_by_industry(
    df: pd.DataFrame,
    return_col: str = "target_return",
    sector_filter: Optional[str] = None,
    min_signals: int = 1,
) -> pd.DataFrame:
    """Group analysis by stock Sub-Industry, optionally filtered by Sector."""
    if df.empty or return_col not in df.columns or "industry" not in df.columns:
        return pd.DataFrame()

    data = df.copy()
    if sector_filter and sector_filter != "All Sectors":
        data = data[data["sector"] == sector_filter]

    records = []
    for industry, group in data.groupby("industry"):
        if pd.isna(industry) or str(industry).strip() in {"", "Unknown"}:
            continue
        if len(group) < min_signals:
            continue
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["industry"] = industry
        sec_mode = group["sector"].mode()
        metrics["sector"] = sec_mode.iloc[0] if not sec_mode.empty else "Unknown"
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        res.sort_values(by="mean_return", ascending=False, inplace=True)
        cols = ["industry", "sector"] + [c for c in res.columns if c not in {"industry", "sector"}]
        res = res[cols]
    return res


def analyze_by_year(df: pd.DataFrame, return_col: str = "target_return") -> pd.DataFrame:
    """Group analysis by Year of signal trigger date."""
    if df.empty or return_col not in df.columns or "signal_date" not in df.columns:
        return pd.DataFrame()

    data = df.copy()
    data["year"] = pd.to_datetime(data["signal_date"]).dt.year.astype(str)

    records = []
    for year, group in data.groupby("year"):
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["year"] = year
        alpha_col = return_col.replace("return_", "alpha_") if return_col.startswith("return_") else "alpha_20d"
        if alpha_col in group.columns and not group[alpha_col].dropna().empty:
            metrics["avg_alpha"] = round(float(group[alpha_col].dropna().mean()), 2)
        else:
            metrics["avg_alpha"] = None
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        res.sort_values(by="year", ascending=True, inplace=True)
        cols = ["year"] + [c for c in res.columns if c != "year"]
        res = res[cols]
    return res


def analyze_by_month(df: pd.DataFrame, return_col: str = "target_return") -> pd.DataFrame:
    """Group analysis by Calendar Month (Seasonality: Jan - Dec)."""
    if df.empty or return_col not in df.columns or "signal_date" not in df.columns:
        return pd.DataFrame()

    data = df.copy()
    dt_series = pd.to_datetime(data["signal_date"])
    data["month_name"] = dt_series.dt.strftime("%B")

    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]

    records = []
    for m_name in month_order:
        group = data[data["month_name"] == m_name]
        if group.empty:
            continue
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["month"] = m_name
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        cols = ["month"] + [c for c in res.columns if c != "month"]
        res = res[cols]
    return res


def analyze_time_trend(df: pd.DataFrame, return_col: str = "target_return") -> pd.DataFrame:
    """Timeline trend of signals grouped by Year-Month (YYYY-MM)."""
    if df.empty or return_col not in df.columns or "signal_date" not in df.columns:
        return pd.DataFrame()

    data = df.copy()
    data["year_month"] = pd.to_datetime(data["signal_date"]).dt.strftime("%Y-%m")

    records = []
    for ym, group in data.groupby("year_month"):
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["year_month"] = ym
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        res.sort_values(by="year_month", ascending=True, inplace=True)
        cols = ["year_month"] + [c for c in res.columns if c != "year_month"]
        res = res[cols]
    return res


def analyze_by_market_cap(df: pd.DataFrame, return_col: str = "target_return") -> pd.DataFrame:
    """Group analysis by Market Cap category."""
    if df.empty or return_col not in df.columns or "cap_category" not in df.columns:
        return pd.DataFrame()

    tier_order = [
        "Mega Cap (>$200B)",
        "Large Cap ($10B-$200B)",
        "Mid Cap ($2B-$10B)",
        "Small Cap (<$2B)",
    ]

    records = []
    for tier in tier_order:
        group = df[df["cap_category"] == tier]
        if group.empty:
            continue
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["cap_category"] = tier
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        cols = ["cap_category"] + [c for c in res.columns if c != "cap_category"]
        res = res[cols]
    return res


def analyze_by_pe(df: pd.DataFrame, return_col: str = "target_return") -> pd.DataFrame:
    """Group analysis by P/E ratio valuation category."""
    if df.empty or return_col not in df.columns or "pe_category" not in df.columns:
        return pd.DataFrame()

    pe_order = [
        "Deep Value (<15)",
        "Fair Value (15-25)",
        "Growth (25-50)",
        "High Growth (>50)",
        "Unprofitable / N/A",
    ]

    records = []
    for pe_tier in pe_order:
        group = df[df["pe_category"] == pe_tier]
        if group.empty:
            continue
        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] == 0:
            continue
        metrics["pe_category"] = pe_tier
        records.append(metrics)

    res = pd.DataFrame(records)
    if not res.empty:
        cols = ["pe_category"] + [c for c in res.columns if c != "pe_category"]
        res = res[cols]
    return res


def analyze_correlations(
    df: pd.DataFrame,
    return_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute Pearson and Spearman rank correlation between fundamentals/technical indicators and returns."""
    if df.empty:
        return pd.DataFrame()

    df = attach_ema200_distance_columns(df)
    fundamental_vars = [
        "trade_count_in_wave",
        "days_below_ema200_before_cross",
        "ema200_dist_pct",
        "ema200_to_risk_ratio",
        "adx",
        "historical_market_cap",
        "log_market_cap",
        "market_cap",
        "trailing_pe",
        "forward_pe",
        "price_to_book",
        "peg_ratio",
        "beta",
        "profit_margins",
        "return_on_equity",
        "dividend_yield",
    ]
    avail_fund = [col for col in fundamental_vars if col in df.columns]

    if return_cols is None:
        return_cols = []
        if "target_return" in df.columns:
            return_cols.append("target_return")
        return_cols.extend([c for c in df.columns if c.startswith("return_") and c.endswith("d")])

    corrs = []
    for f_var in avail_fund:
        row: Dict[str, Any] = {"factor": f_var}
        for r_col in return_cols:
            if f_var == r_col:
                continue
            s_fund = pd.to_numeric(df[f_var], errors="coerce")
            s_ret = pd.to_numeric(df[r_col], errors="coerce")
            valid = pd.DataFrame({"fund": s_fund, "ret": s_ret}).dropna()
            if len(valid) >= 5:
                p_corr = valid["fund"].corr(valid["ret"])
                s_corr = valid["fund"].rank().corr(valid["ret"].rank())
                row[f"{r_col}_pearson"] = round(p_corr, 3) if pd.notna(p_corr) else 0.0
                row[f"{r_col}_spearman"] = round(s_corr, 3) if pd.notna(s_corr) else 0.0
            else:
                row[f"{r_col}_pearson"] = None
                row[f"{r_col}_spearman"] = None
        corrs.append(row)

    return pd.DataFrame(corrs)


def generate_executive_summary(
    df: pd.DataFrame,
    return_col: str = "target_return",
) -> Dict[str, Any]:
    """Generate executive summary insights based on the analysis."""
    overall = calculate_group_metrics(df, return_col)
    sector_df = analyze_by_sector(df, return_col)
    cap_df = analyze_by_market_cap(df, return_col)
    pe_df = analyze_by_pe(df, return_col)

    best_sector = sector_df.iloc[0]["sector"] if not sector_df.empty else "N/A"
    best_sector_ret = sector_df.iloc[0]["mean_return"] if not sector_df.empty else 0.0
    worst_sector = sector_df.iloc[-1]["sector"] if not sector_df.empty else "N/A"
    worst_sector_ret = sector_df.iloc[-1]["mean_return"] if not sector_df.empty else 0.0

    best_cap = cap_df.sort_values(by="mean_return", ascending=False).iloc[0]["cap_category"] if not cap_df.empty else "N/A"
    best_pe = pe_df.sort_values(by="mean_return", ascending=False).iloc[0]["pe_category"] if not pe_df.empty else "N/A"

    alpha_col = return_col.replace("return_", "alpha_") if return_col.startswith("return_") else "alpha_20d"
    avg_alpha = float(df[alpha_col].dropna().mean()) if alpha_col in df.columns and not df[alpha_col].dropna().empty else None

    return {
        "overall": overall,
        "best_sector": best_sector,
        "best_sector_mean_return": best_sector_ret,
        "worst_sector": worst_sector,
        "worst_sector_mean_return": worst_sector_ret,
        "best_cap_tier": best_cap,
        "best_pe_tier": best_pe,
        "avg_alpha": round(avg_alpha, 2) if avg_alpha is not None else None,
    }


def find_best_factor_combinations(
    df: pd.DataFrame,
    return_col: str = "return_20d",
    factor_cols: Optional[List[str]] = None,
    min_signals: int = 6,
    top_n: int = 15,
) -> pd.DataFrame:
    """Find and rank multi-factor combinations that produce the highest Supertrend returns.

    Computes composite Supertrend Score = (Win Rate / 100) * min(Profit Factor, 10) * log10(N + 1).
    """
    if df.empty or return_col not in df.columns:
        return pd.DataFrame()

    work_df = df.copy()
    if "signal_date" in work_df.columns and "month" not in work_df.columns:
        work_df["month"] = pd.to_datetime(work_df["signal_date"]).dt.month_name()

    if factor_cols is None:
        factor_cols = ["sector", "cap_category", "pe_category"]

    valid_factors = [f for f in factor_cols if f in work_df.columns]
    if not valid_factors:
        return pd.DataFrame()

    records = []
    clean_df = work_df.dropna(subset=valid_factors + [return_col])

    for keys, group in clean_df.groupby(valid_factors):
        if not isinstance(keys, tuple):
            keys = (keys,)

        if any(pd.isna(k) or str(k).strip() in ("", "Unknown", "None") for k in keys):
            continue

        if len(group) < min_signals:
            continue

        metrics = calculate_group_metrics(group, return_col)
        if metrics["count"] < min_signals:
            continue

        combo_label = " + ".join([str(k) for k in keys])
        pf = min(metrics["profit_factor"], 10.0)
        st_score = round((metrics["win_rate"] / 100.0) * pf * np.log10(metrics["count"] + 1), 2)

        row_data = {
            "combination": combo_label,
            "count": metrics["count"],
            "win_rate": metrics["win_rate"],
            "mean_return": metrics["mean_return"],
            "median_return": metrics["median_return"],
            "profit_factor": metrics["profit_factor"],
            "avg_mfe": metrics["avg_mfe"],
            "avg_mae": metrics["avg_mae"],
            "supertrend_score": st_score,
            "vegas_score": st_score,
        }
        for f_name, f_val in zip(valid_factors, keys):
            row_data[f_name] = f_val

        records.append(row_data)

    res = pd.DataFrame(records)
    if not res.empty:
        res.sort_values(by="supertrend_score", ascending=False, inplace=True)
        if top_n > 0:
            res = res.head(top_n)
    return res


def filter_signals_by_criteria(
    df: pd.DataFrame,
    sectors: Optional[List[str]] = None,
    cap_categories: Optional[List[str]] = None,
    pe_categories: Optional[List[str]] = None,
    beta_categories: Optional[List[str]] = None,
    months: Optional[List[str]] = None,
    industries: Optional[List[str]] = None,
    years: Optional[List[int]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Filter signal dataset based on user-selected multi-factor criteria and time range."""
    if df.empty:
        return pd.DataFrame()

    filtered = df.copy()
    if "signal_date" in filtered.columns:
        dt_series = pd.to_datetime(filtered["signal_date"])
        if "month" not in filtered.columns:
            filtered["month"] = dt_series.dt.month_name()
        if "year" not in filtered.columns:
            filtered["year"] = dt_series.dt.year

    if sectors:
        filtered = filtered[filtered["sector"].isin(sectors)]
    if cap_categories:
        filtered = filtered[filtered["cap_category"].isin(cap_categories)]
    if pe_categories:
        filtered = filtered[filtered["pe_category"].isin(pe_categories)]
    if beta_categories:
        filtered = filtered[filtered["beta_category"].isin(beta_categories)]
    if months:
        filtered = filtered[filtered["month"].isin(months)]
    if industries:
        filtered = filtered[filtered["industry"].isin(industries)]
    if years:
        filtered = filtered[filtered["year"].isin(years)]
    return filtered


def calculate_target_strategy_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate summary metrics for Supertrend Strategy Exit or Fixed Target Exit."""
    empty_res = {
        "count": 0,
        "target_hits": 0,
        "target_hit_rate": 0.0,
        "stop_hits": 0,
        "stop_rate": 0.0,
        "timeouts": 0,
        "timeout_rate": 0.0,
        "avg_days_to_target": 0.0,
        "median_days_to_target": 0.0,
        "profit_factor": 0.0,
        "mean_return": 0.0,
        "median_return": 0.0,
        "win_rate": 0.0,
    }
    if df.empty or "target_outcome" not in df.columns:
        return empty_res

    valid = df.dropna(subset=["target_return"]).copy()
    total = len(valid)
    if total == 0:
        return empty_res

    target_hits = valid[
        valid["target_outcome"].isin(
            ["Target Hit", "Supertrend Win", "Supertrend Exit (Gain)", "Supertrend Exit"]
        )
    ]
    stop_hits = valid[
        valid["target_outcome"].isin(
            ["Stop Loss", "Supertrend Loss", "Supertrend Exit (Loss)"]
        )
    ]
    timeouts = valid[valid["target_outcome"] == "Timeout"]

    hit_rate = (len(target_hits) / total) * 100.0
    stop_rate = (len(stop_hits) / total) * 100.0
    timeout_rate = (len(timeouts) / total) * 100.0

    avg_days = float(target_hits["target_days"].mean()) if not target_hits.empty else (
        float(valid["target_days"].mean()) if "target_days" in valid.columns else 0.0
    )
    med_days = float(target_hits["target_days"].median()) if not target_hits.empty else (
        float(valid["target_days"].median()) if "target_days" in valid.columns else 0.0
    )

    returns = valid["target_return"].dropna().values
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    win_rate = (len(wins) / len(returns)) * 100.0 if len(returns) > 0 else 0.0
    sum_gain = float(np.sum(wins)) if len(wins) > 0 else 0.0
    sum_loss = abs(float(np.sum(losses))) if len(losses) > 0 else 0.0
    profit_factor = round(sum_gain / sum_loss, 2) if sum_loss > 0 else (99.0 if sum_gain > 0 else 0.0)
    mean_ret = float(np.mean(returns)) if len(returns) > 0 else 0.0
    median_ret = float(np.median(returns)) if len(returns) > 0 else 0.0

    return {
        "count": total,
        "target_hits": len(target_hits),
        "target_hit_rate": round(hit_rate, 1),
        "stop_hits": len(stop_hits),
        "stop_rate": round(stop_rate, 1),
        "timeouts": len(timeouts),
        "timeout_rate": round(timeout_rate, 1),
        "avg_days_to_target": round(avg_days, 1),
        "median_days_to_target": round(med_days, 1),
        "profit_factor": profit_factor,
        "mean_return": round(mean_ret, 2),
        "median_return": round(median_ret, 2),
        "win_rate": round(win_rate, 1),
    }


def find_best_factor_combinations_target(
    df: pd.DataFrame,
    factor_cols: Optional[List[str]] = None,
    min_signals: int = 6,
    top_n: int = 15,
) -> pd.DataFrame:
    """Rank multi-factor combinations by Supertrend Win / Target Hit Rate and Profit Factor."""
    if df.empty or "target_outcome" not in df.columns:
        return pd.DataFrame()

    work_df = df.copy()
    if "signal_date" in work_df.columns and "month" not in work_df.columns:
        work_df["month"] = pd.to_datetime(work_df["signal_date"]).dt.month_name()

    if factor_cols is None:
        factor_cols = ["sector", "cap_category", "pe_category"]

    valid_factors = [f for f in factor_cols if f in work_df.columns]
    if not valid_factors:
        return pd.DataFrame()

    records = []
    clean_df = work_df.dropna(subset=valid_factors + ["target_return"])

    for keys, group in clean_df.groupby(valid_factors):
        if not isinstance(keys, tuple):
            keys = (keys,)

        if any(pd.isna(k) or str(k).strip() in ("", "Unknown", "None") for k in keys):
            continue

        if len(group) < min_signals:
            continue

        metrics = calculate_target_strategy_metrics(group)
        if metrics["count"] < min_signals:
            continue

        combo_label = " + ".join([str(k) for k in keys])
        pf = min(metrics["profit_factor"], 10.0)
        score = round((metrics["target_hit_rate"] / 100.0) * pf * np.log10(metrics["count"] + 1), 2)

        row_data = {
            "combination": combo_label,
            "count": metrics["count"],
            "target_hit_rate": metrics["target_hit_rate"],
            "avg_days_to_target": metrics["avg_days_to_target"],
            "stop_rate": metrics["stop_rate"],
            "timeout_rate": metrics["timeout_rate"],
            "profit_factor": metrics["profit_factor"],
            "mean_return": metrics["mean_return"],
            "target_score": score,
        }
        for f_name, f_val in zip(valid_factors, keys):
            row_data[f_name] = f_val

        records.append(row_data)

    res = pd.DataFrame(records)
    if not res.empty:
        res.sort_values(by=["target_score", "target_hit_rate"], ascending=[False, False], inplace=True)
        if top_n > 0:
            res = res.head(top_n)
    return res


def _normalize_market_cap_usd_b(row_or_df: pd.DataFrame, col: str = "market_cap") -> pd.Series:
    """Convert raw market_cap column to USD-equivalent Billions (handling HKD and CNY/RMB)."""
    if col not in row_or_df.columns:
        return pd.Series(np.nan, index=row_or_df.index)
    mcap = pd.to_numeric(row_or_df[col], errors="coerce")
    if "currency" in row_or_df.columns:
        curr = row_or_df["currency"].fillna("USD").astype(str).str.upper()
        fx = np.where(curr == "HKD", 7.8, np.where(curr.isin(["CNY", "RMB"]), 7.2, 1.0))
        mcap = mcap / fx
    return mcap / 1_000_000_000.0


def compute_pbix_group_summary(
    df: pd.DataFrame,
    group_cols: List[str],
    return_col: str = "target_return",
    use_historical_mcap: bool = True,
) -> pd.DataFrame:
    """Vectorized Power BI summary matrix (Cumulative Return, Signals, Win Rate %, Top Win Contribution %)."""
    if df.empty or return_col not in df.columns:
        return pd.DataFrame()

    valid_cols = [c for c in group_cols if c in df.columns]
    if not valid_cols:
        return pd.DataFrame()

    rets_raw = pd.to_numeric(df[return_col], errors="coerce")
    valid_mask = rets_raw.notna()
    if not valid_mask.any():
        return pd.DataFrame()

    needed = list(dict.fromkeys(valid_cols + [
        c for c in ("name", "sector", "industry", "market_cap", "historical_market_cap", "currency", "_dt", "signal_date")
        if c in df.columns
    ]))
    work = df.loc[valid_mask, needed].copy()
    r_vals = rets_raw.loc[valid_mask].to_numpy(dtype=float)

    for col in valid_cols:
        work[col] = work[col].fillna("Unknown").astype(str)

    work["_ret"] = r_vals
    work["_is_win"] = (r_vals > 0.0).astype(np.int32)
    work["_pos_ret"] = np.where(r_vals > 0.0, r_vals, 0.0)
    work["_neg_ret"] = np.where(r_vals < 0.0, -r_vals, 0.0)

    has_ticker = "ticker" in valid_cols
    if has_ticker:
        if "_dt" in work.columns:
            work.sort_values("_dt", inplace=True)
        elif "signal_date" in work.columns:
            work["_sort_dt"] = pd.to_datetime(work["signal_date"], errors="coerce")
            work.sort_values("_sort_dt", inplace=True)

    agg_spec: Dict[str, Tuple[str, str]] = {
        "target_return": ("_ret", "sum"),
        "mean_return": ("_ret", "mean"),
        "total_signal": ("_ret", "count"),
        "_wins": ("_is_win", "sum"),
        "_gross_win": ("_pos_ret", "sum"),
        "_gross_loss": ("_neg_ret", "sum"),
        "_max_pos": ("_pos_ret", "max"),
    }

    if has_ticker:
        work["_curr_mcap_usd_b"] = _normalize_market_cap_usd_b(work, col="market_cap")
        if use_historical_mcap and "historical_market_cap" in work.columns:
            work["_mcap_usd_b"] = _normalize_market_cap_usd_b(work, col="historical_market_cap")
            agg_spec["market_cap_b"] = ("_mcap_usd_b", "last")
            agg_spec["current_market_cap_b"] = ("_curr_mcap_usd_b", "first")
        else:
            work["_mcap_usd_b"] = work["_curr_mcap_usd_b"]
            agg_spec["market_cap_b"] = ("_mcap_usd_b", "first")
            agg_spec["current_market_cap_b"] = ("_curr_mcap_usd_b", "first")
        if "name" in work.columns:
            agg_spec["name"] = ("name", "first")
        if "sector" in work.columns and "sector" not in valid_cols:
            agg_spec["sector"] = ("sector", "first")
        if "industry" in work.columns and "industry" not in valid_cols:
            agg_spec["industry"] = ("industry", "first")

    grouped = work.groupby(valid_cols, sort=False, dropna=False, as_index=False).agg(**agg_spec)
    if grouped.empty:
        return pd.DataFrame()

    n_arr = grouped["total_signal"].to_numpy(dtype=float)
    wins_arr = grouped["_wins"].to_numpy(dtype=float)
    gw_arr = grouped["_gross_win"].to_numpy(dtype=float)
    gl_arr = grouped["_gross_loss"].to_numpy(dtype=float)
    max_w_arr = grouped["_max_pos"].to_numpy(dtype=float)
    cum_arr = grouped["target_return"].to_numpy(dtype=float)

    win_rate_arr = np.where(n_arr > 0, (wins_arr / n_arr) * 100.0, 0.0)
    pf_arr = np.where(
        gl_arr > 0,
        np.round(gw_arr / np.maximum(gl_arr, 1e-12), 2),
        np.where(gw_arr > 0, 99.0, 0.0),
    )
    twc_arr = np.where(gw_arr > 0, (max_w_arr / np.maximum(gw_arr, 1e-12)) * 100.0, 0.0)

    grouped["target_return"] = np.round(cum_arr, 2)
    grouped["mean_return"] = np.round(grouped["mean_return"].to_numpy(dtype=float), 2)
    grouped["total_signal"] = grouped["total_signal"].astype(int)
    grouped["win_rate"] = np.round(win_rate_arr, 1)
    grouped["profit_factor"] = pf_arr
    grouped["max_win"] = np.round(max_w_arr, 2)
    grouped["top_win_contribution"] = np.round(twc_arr, 1)
    score_arr = np.where(cum_arr > 0.0, cum_arr * np.power(np.maximum(win_rate_arr, 0.0) / 100.0, 1.5), cum_arr)
    grouped["composite_score"] = np.round(score_arr, 2)

    if has_ticker:
        if "market_cap_b" in grouped.columns:
            grouped["market_cap_b"] = grouped["market_cap_b"].round(2)
        if "current_market_cap_b" in grouped.columns:
            grouped["current_market_cap_b"] = grouped["current_market_cap_b"].round(2)
        if "sector" in grouped.columns:
            grouped["sector"] = grouped["sector"].fillna("Unknown").astype(str)
        if "industry" in grouped.columns:
            grouped["industry"] = grouped["industry"].fillna("Unknown").astype(str)
        if "name" in grouped.columns:
            grouped["name"] = grouped["name"].fillna("").astype(str)

    is_consistent = (cum_arr > 0.0) & (win_rate_arr >= 60.0) & (n_arr >= 2) & (twc_arr <= 75.0)
    is_profitable = cum_arr > 0.0
    grouped["quality_tier"] = np.where(
        is_consistent,
        "Consistent Winner",
        np.where(is_profitable, "Profitable / Concentrated", "Weak / Unprofitable"),
    )

    grouped.drop(columns=["_wins", "_gross_win", "_gross_loss", "_max_pos"], inplace=True, errors="ignore")
    grouped.sort_values(by=["target_return", "win_rate"], ascending=[False, False], inplace=True)
    grouped.reset_index(drop=True, inplace=True)
    return grouped


def screen_pbix_stocks(
    df: pd.DataFrame,
    return_col: str = "target_return",
    min_cum_return: float = 80.0,
    min_win_rate: float = 0.0,
    min_profit_factor: float = 0.0,
    min_market_cap_b: float = 50.0,
    min_signals: int = 1,
    max_top_win_contrib: float = 100.0,
    sectors: Optional[List[str]] = None,
    precomputed_all_tickers_df: Optional[pd.DataFrame] = None,
    top_n: Optional[int] = None,
    rank_by: str = "composite_score",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Screen tickers from a large Supertrend run using Power BI stock-selection criteria.

    Returns (screened_ticker_df, all_ticker_df).
    """
    all_tickers_df = (
        precomputed_all_tickers_df
        if precomputed_all_tickers_df is not None
        else compute_pbix_group_summary(df, group_cols=["ticker"], return_col=return_col)
    )
    if all_tickers_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    if "composite_score" not in all_tickers_df.columns:
        c_arr = all_tickers_df["target_return"].to_numpy(dtype=float)
        w_arr = all_tickers_df["win_rate"].to_numpy(dtype=float)
        all_tickers_df = all_tickers_df.copy()
        all_tickers_df["composite_score"] = np.round(
            np.where(c_arr > 0.0, c_arr * np.power(np.maximum(w_arr, 0.0) / 100.0, 1.5), c_arr), 2
        )

    mask = (
        (all_tickers_df["target_return"] >= min_cum_return)
        & (all_tickers_df["win_rate"] >= min_win_rate)
        & (all_tickers_df["profit_factor"] >= min_profit_factor)
        & (all_tickers_df["total_signal"] >= min_signals)
        & (all_tickers_df["top_win_contribution"] <= max_top_win_contrib)
    )
    if min_market_cap_b > 0 and "market_cap_b" in all_tickers_df.columns:
        mask &= all_tickers_df["market_cap_b"].fillna(0.0) >= min_market_cap_b

    if sectors and "sector" in all_tickers_df.columns:
        mask &= all_tickers_df["sector"].isin(sectors)

    filt = all_tickers_df.loc[mask].copy()
    if not filt.empty:
        if rank_by == "composite_score":
            filt.sort_values(by=["composite_score", "win_rate", "target_return"], ascending=[False, False, False], inplace=True)
        elif rank_by == "win_rate":
            filt.sort_values(by=["win_rate", "target_return", "composite_score"], ascending=[False, False, False], inplace=True)
        elif rank_by == "profit_factor":
            filt.sort_values(by=["profit_factor", "target_return", "win_rate"], ascending=[False, False, False], inplace=True)
        else:
            filt.sort_values(by=["target_return", "win_rate", "composite_score"], ascending=[False, False, False], inplace=True)

        if top_n is not None and int(top_n) > 0:
            filt = filt.head(int(top_n))
        filt.reset_index(drop=True, inplace=True)
    return filt, all_tickers_df


def compute_wave_aware_candidates(
    price_dict: Dict[str, pd.DataFrame],
    signals_df: pd.DataFrame,
    cutoff_date: str,
    sectors: Optional[List[str]] = None,
    min_market_cap_b: float = 0.0,
    min_last_6m_ret: float = 15.0,
    min_pct_above_ema200_6m: float = 70.0,
    max_prior_12m_above_ema200: float = 55.0,
    max_wave_trades_used: int = 1,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Select stocks using pure Price & EMA200 Wave-Aware structure at cutoff_date (no P1 Supertrend win-rate reliance).

    Rules evaluated strictly up to cutoff_date:
      1. Prior 12M Base / Reset (t-378 to t-126 trading days): % days with Close > EMA200 <= max_prior_12m_above_ema200 (default 55%)
      2. Fresh 6M Trend Ignition (t-126 to t):
         - Close > EMA200 and EMA50 > EMA200 at cutoff_date
         - 6M Price Return >= min_last_6m_ret (default +15%)
         - % days with Close > EMA200 in last 6M >= min_pct_above_ema200_6m (default 70%)
      3. Wave Capacity Check: Trades taken since the most recent EMA200 cross <= max_wave_trades_used (default <= 1)
      4. Ranked by Wave Trend Score = 6M Return * Kaufman Efficiency Ratio (126d).
    """
    if not price_dict:
        return pd.DataFrame()

    cutoff_ts = pd.to_datetime(cutoff_date)

    # Build metadata lookup per ticker from signals_df
    meta_map: Dict[str, Dict[str, Any]] = {}
    sig_dates_by_ticker: Dict[str, np.ndarray] = {}
    if signals_df is not None and not signals_df.empty and "ticker" in signals_df.columns:
        dt_col = signals_df["_dt"] if "_dt" in signals_df.columns else pd.to_datetime(signals_df["signal_date"], errors="coerce")
        sub_sig = signals_df.copy()
        sub_sig["_tmp_dt"] = dt_col
        for sym, grp in sub_sig.groupby("ticker", sort=False):
            s_str = str(sym)
            first_row = grp.iloc[0]
            sh_out = pd.to_numeric(first_row.get("shares_outstanding"), errors="coerce")
            mcap_raw = pd.to_numeric(first_row.get("market_cap"), errors="coerce")
            curr_str = str(first_row.get("currency", "USD") or "USD").upper()
            fx = 7.8 if curr_str == "HKD" else (7.2 if curr_str in ("CNY", "RMB") else 1.0)
            meta_map[s_str] = {
                "name": str(first_row.get("name", s_str) or s_str),
                "sector": str(first_row.get("sector", "Unknown") or "Unknown"),
                "industry": str(first_row.get("industry", "Unknown") or "Unknown"),
                "shares_outstanding": float(sh_out) if pd.notna(sh_out) and sh_out > 0 else np.nan,
                "raw_market_cap": float(mcap_raw) if pd.notna(mcap_raw) and mcap_raw > 0 else np.nan,
                "fx": fx,
            }
            valid_dts = grp.loc[grp["_tmp_dt"].notna() & (grp["_tmp_dt"] <= cutoff_ts), "_tmp_dt"].sort_values().to_numpy()
            sig_dates_by_ticker[s_str] = valid_dts

    rows = []
    for sym, pdf in price_dict.items():
        if pdf is None or pdf.empty or "close" not in pdf.columns or "date" not in pdf.columns:
            continue
        s_str = str(sym)
        meta = meta_map.get(s_str, {
            "name": s_str,
            "sector": "Unknown",
            "industry": "Unknown",
            "shares_outstanding": np.nan,
            "raw_market_cap": np.nan,
            "fx": 1.0,
        })
        if sectors and meta["sector"] not in sectors:
            continue

        d_ser = pd.to_datetime(pdf["date"], errors="coerce")
        c_full = pd.to_numeric(pdf["close"], errors="coerce").to_numpy(dtype=float)
        latest_full_close = float(c_full[-1]) if len(c_full) > 0 and pd.notna(c_full[-1]) and c_full[-1] > 0 else np.nan

        mask = d_ser.notna() & (d_ser <= cutoff_ts)
        if mask.sum() < 380:
            continue

        sub_p = pdf.loc[mask]
        c = pd.to_numeric(sub_p["close"], errors="coerce").to_numpy(dtype=float)
        dts = pd.to_datetime(sub_p["date"]).to_numpy()
        n = len(c)
        if n < 380:
            continue

        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
        ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().to_numpy()
        above_200 = (c > ema200).astype(float)

        i_now = n - 1
        i_6m = n - 1 - 126
        i_18m = n - 1 - 378

        if not (c[i_now] > ema200[i_now] and ema50[i_now] > ema200[i_now]):
            continue

        ret_last_6m = (c[i_now] / c[i_6m] - 1.0) * 100.0 if c[i_6m] > 0 else 0.0
        pct_above_6m = float(np.mean(above_200[i_6m + 1 : i_now + 1]) * 100.0)
        pct_above_prior_12m = float(np.mean(above_200[i_18m + 1 : i_6m + 1]) * 100.0)

        abs_diff = np.abs(np.diff(c[i_6m : i_now + 1]))
        path_6m = float(np.sum(abs_diff))
        er_6m = abs(c[i_now] - c[i_6m]) / path_6m if path_6m > 0 else 0.0
        trend_score = ret_last_6m * er_6m

        # Find most recent EMA200 cross bar on or before cutoff_date
        prev_c = np.roll(c, 1)
        prev_c[0] = c[0]
        prev_e = np.roll(ema200, 1)
        prev_e[0] = ema200[0]
        ema_cross = ((c > ema200) & (prev_c <= prev_e)) | ((c < ema200) & (prev_c >= prev_e))
        ema_cross[0] = False
        cross_indices = np.where(ema_cross)[0]
        last_cross_dt = dts[cross_indices[-1]] if len(cross_indices) > 0 else dts[0]

        t_sigs = sig_dates_by_ticker.get(s_str, np.array([]))
        wave_trades_used = int(np.sum(t_sigs >= last_cross_dt)) if len(t_sigs) > 0 else 0

        # Point-in-time historical market cap ($B USD) at cutoff_date
        sh_out = meta["shares_outstanding"]
        if (pd.isna(sh_out) or sh_out <= 0) and pd.notna(meta["raw_market_cap"]) and pd.notna(latest_full_close) and latest_full_close > 0:
            sh_out = meta["raw_market_cap"] / latest_full_close
        hist_mcap_b = (c[i_now] * sh_out / meta["fx"]) / 1e9 if pd.notna(sh_out) and sh_out > 0 else np.nan

        if min_market_cap_b > 0 and (pd.isna(hist_mcap_b) or hist_mcap_b < min_market_cap_b):
            continue
        if ret_last_6m < min_last_6m_ret:
            continue
        if pct_above_6m < min_pct_above_ema200_6m:
            continue
        if pct_above_prior_12m > max_prior_12m_above_ema200:
            continue
        if wave_trades_used > max_wave_trades_used:
            continue

        rows.append({
            "ticker": s_str,
            "name": meta["name"],
            "sector": meta["sector"],
            "industry": meta["industry"],
            "market_cap_b": round(float(hist_mcap_b), 2) if pd.notna(hist_mcap_b) else np.nan,
            "ret_last_6m": round(float(ret_last_6m), 2),
            "pct_above_200_last_6m": round(float(pct_above_6m), 1),
            "pct_above_200_prior_12m": round(float(pct_above_prior_12m), 1),
            "er_last_6m": round(float(er_6m), 3),
            "wave_trades_used": int(wave_trades_used),
            "last_ema200_reset_date": pd.Timestamp(last_cross_dt).strftime("%Y-%m-%d"),
            "wave_trend_score": round(float(trend_score), 2),
        })

    if not rows:
        return pd.DataFrame()

    res_df = pd.DataFrame(rows)
    res_df.sort_values(by=["wave_trend_score", "ret_last_6m"], ascending=[False, False], inplace=True)
    if top_n is not None and int(top_n) > 0:
        res_df = res_df.head(int(top_n))
    res_df.reset_index(drop=True, inplace=True)
    return res_df


def compute_pbix_yearly_compounded(
    df: pd.DataFrame,
    return_col: str = "target_return",
    initial_capital: float = 10000.0,
    alloc_pct: float = 100.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    portfolio_tickers: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Power BI Yearly Return Table and Compounded Line ($) curve using O(N) equal-weight sleeves."""
    if df.empty or return_col not in df.columns or "signal_date" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()

    dt_ser = df["_dt"] if "_dt" in df.columns else pd.to_datetime(df["signal_date"], errors="coerce")
    ret_ser = pd.to_numeric(df[return_col], errors="coerce")
    mask = dt_ser.notna() & ret_ser.notna()
    if start_date:
        mask &= dt_ser >= pd.to_datetime(start_date)
    if end_date:
        mask &= dt_ser <= pd.to_datetime(end_date)
    if not mask.any():
        return pd.DataFrame(), pd.DataFrame()

    work = pd.DataFrame(
        {
            "signal_date": df.loc[mask, "signal_date"].values,
            "_dt": dt_ser.loc[mask].values,
            "ticker": df.loc[mask, "ticker"].astype(str).values,
            return_col: ret_ser.loc[mask].to_numpy(dtype=float),
        }
    )
    work.sort_values(by=["_dt", "ticker"], inplace=True)
    work.reset_index(drop=True, inplace=True)
    work["year"] = work["_dt"].dt.year.astype(int)

    exposure = max(0.05, min(1.0, float(alloc_pct) / 100.0))

    unique_tickers = (
        sorted(set(portfolio_tickers) | set(work["ticker"].unique()))
        if portfolio_tickers
        else sorted(work["ticker"].unique())
    )
    n_stocks = max(1, len(unique_tickers))
    sleeve_cap = float(initial_capital) / n_stocks
    sleeves: Dict[str, float] = {t: sleeve_cap for t in unique_tickers}

    # O(N) incremental total_equity tracking instead of O(N * K) sum(sleeves.values())
    total_equity = float(initial_capital)
    t_arr = work["ticker"].to_numpy()
    r_arr = work[return_col].to_numpy(dtype=float)
    equities = np.empty(len(work), dtype=float)
    for i in range(len(work)):
        t_sym = t_arr[i]
        old_val = sleeves.get(t_sym, sleeve_cap)
        mult = 1.0 + exposure * (r_arr[i] / 100.0)
        if mult < 0.01:
            mult = 0.01
        new_val = old_val * mult
        sleeves[t_sym] = new_val
        total_equity += new_val - old_val
        equities[i] = round(total_equity, 2)

    work["compounded_equity"] = equities

    work["_is_win"] = (r_arr > 0.0).astype(np.int32)
    yr_agg = (
        work.groupby("year", sort=True, as_index=False)
        .agg(
            total_signal=(return_col, "count"),
            _wins=("_is_win", "sum"),
            sum_return=(return_col, "sum"),
            mean_return=(return_col, "mean"),
            compounded_equity=("compounded_equity", "last"),
        )
    )
    yr_agg["year_label"] = yr_agg["year"].astype(str)
    yr_agg["win_rate"] = np.round((yr_agg["_wins"] / np.maximum(yr_agg["total_signal"], 1)) * 100.0, 1)
    yr_agg["sum_return"] = yr_agg["sum_return"].round(2)
    yr_agg["mean_return"] = yr_agg["mean_return"].round(2)
    yr_agg["compounded_equity"] = yr_agg["compounded_equity"].round(2)

    min_year = int(yr_agg["year"].iloc[0])
    start_row = pd.DataFrame(
        [
            {
                "year": min_year - 1,
                "year_label": f"{min_year - 1} (Start)",
                "total_signal": 0,
                "win_rate": 0.0,
                "sum_return": 0.0,
                "mean_return": 0.0,
                "compounded_equity": round(float(initial_capital), 2),
            }
        ]
    )
    yearly_df = pd.concat(
        [start_row, yr_agg[["year", "year_label", "total_signal", "win_rate", "sum_return", "mean_return", "compounded_equity"]]],
        ignore_index=True,
    )
    trade_curve_df = work[["signal_date", "_dt", "year", "ticker", return_col, "compounded_equity"]]
    return yearly_df, trade_curve_df


def compute_pbix_split_period_comparison(
    df: pd.DataFrame,
    split_date: str = "2021-01-01",
    return_col: str = "target_return",
    initial_capital: float = 10000.0,
    alloc_pct: float = 20.0,
    p1_start: Optional[str] = None,
    p1_end: Optional[str] = None,
    p2_start: Optional[str] = None,
    p2_end: Optional[str] = None,
    anchor_tickers_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Replicate Power BI Page 2: Bounded Period 1 (p1_start..p1_end) vs Period 2 (p2_start..p2_end) validation."""
    empty_res: Dict[str, Any] = {
        "p1_kpis": {"total_signal": 0, "win_rate": 0.0, "sum_return": 0.0, "profit_factor": 0.0, "final_equity": initial_capital},
        "p2_kpis": {"total_signal": 0, "win_rate": 0.0, "sum_return": 0.0, "profit_factor": 0.0, "final_equity": initial_capital},
        "p1_matrix": pd.DataFrame(),
        "p2_matrix": pd.DataFrame(),
        "p1_yearly": pd.DataFrame(),
        "p2_yearly": pd.DataFrame(),
        "p1_trades": pd.DataFrame(),
        "p2_trades": pd.DataFrame(),
        "combined_tickers": pd.DataFrame(),
        "p1_left_join_p2": pd.DataFrame(),
    }
    if df.empty or return_col not in df.columns or "signal_date" not in df.columns:
        return empty_res

    dt_ser = df["_dt"] if "_dt" in df.columns else pd.to_datetime(df["signal_date"], errors="coerce")
    valid_mask = dt_ser.notna() & df[return_col].notna()
    if not valid_mask.any():
        return empty_res

    work = df.loc[valid_mask].copy()
    work["_dt"] = dt_ser.loc[valid_mask].values

    eff_p1_end = pd.to_datetime(p1_end) if p1_end else pd.to_datetime(split_date)
    eff_p1_start = pd.to_datetime(p1_start) if p1_start else work["_dt"].min()
    eff_p2_start = pd.to_datetime(p2_start) if p2_start else (eff_p1_end + pd.Timedelta(days=1))
    eff_p2_end = pd.to_datetime(p2_end) if p2_end else work["_dt"].max()

    p1_mask = (work["_dt"] >= eff_p1_start) & (work["_dt"] <= eff_p1_end)
    p2_mask = (work["_dt"] >= eff_p2_start) & (work["_dt"] <= eff_p2_end)
    p1_df = work.loc[p1_mask]
    p2_df = work.loc[p2_mask]
    scoped_work = work.loc[p1_mask | p2_mask]

    def _period_kpis(sub: pd.DataFrame, yr_df: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {
                "total_signal": 0,
                "win_rate": 0.0,
                "sum_return": 0.0,
                "mean_return": 0.0,
                "profit_factor": 0.0,
                "final_equity": round(float(initial_capital), 2),
            }
        rets = pd.to_numeric(sub[return_col], errors="coerce").dropna().values
        wins = rets[rets > 0]
        losses = rets[rets < 0]
        gw = float(np.sum(wins)) if len(wins) > 0 else 0.0
        gl = abs(float(np.sum(losses))) if len(losses) > 0 else 0.0
        pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
        final_eq = float(yr_df["compounded_equity"].iloc[-1]) if not yr_df.empty else float(initial_capital)
        return {
            "total_signal": int(len(rets)),
            "win_rate": round((len(wins) / len(rets)) * 100.0, 1) if len(rets) > 0 else 0.0,
            "sum_return": round(float(np.sum(rets)), 2),
            "mean_return": round(float(np.mean(rets)), 2) if len(rets) > 0 else 0.0,
            "profit_factor": pf,
            "final_equity": round(final_eq, 2),
        }

    p1_matrix = compute_pbix_group_summary(p1_df, group_cols=["ticker"], return_col=return_col)
    p2_matrix = compute_pbix_group_summary(p2_df, group_cols=["ticker"], return_col=return_col)
    if not p1_matrix.empty:
        p1_matrix = p1_matrix.sort_values(by="ticker", ascending=True).reset_index(drop=True)
    if not p2_matrix.empty:
        p2_matrix = p2_matrix.sort_values(by="ticker", ascending=True).reset_index(drop=True)

    if anchor_tickers_df is not None and not anchor_tickers_df.empty and "ticker" in anchor_tickers_df.columns:
        base_tickers = sorted(set(anchor_tickers_df["ticker"].astype(str).unique()) | set(scoped_work["ticker"].astype(str).unique()))
    else:
        base_tickers = sorted(scoped_work["ticker"].astype(str).unique()) if not scoped_work.empty else None
    p1_yearly, p1_trades = compute_pbix_yearly_compounded(
        p1_df, return_col=return_col, initial_capital=initial_capital, alloc_pct=alloc_pct, portfolio_tickers=base_tickers
    )
    p2_yearly, p2_trades = compute_pbix_yearly_compounded(
        p2_df, return_col=return_col, initial_capital=initial_capital, alloc_pct=alloc_pct, portfolio_tickers=base_tickers
    )

    # Combined side-by-side consistency table across tickers present in Period 1 + Period 2
    if scoped_work.empty:
        return empty_res
    all_t = compute_pbix_group_summary(scoped_work, group_cols=["ticker"], return_col=return_col)
    p1_sub = (
        p1_matrix[["ticker", "total_signal", "win_rate", "target_return", "top_win_contribution", "profit_factor", "quality_tier"]].rename(
            columns={
                "total_signal": "p1_signals",
                "win_rate": "p1_win_rate",
                "target_return": "p1_return",
                "top_win_contribution": "p1_top_win_contrib",
                "profit_factor": "p1_profit_factor",
                "quality_tier": "p1_quality_tier",
            }
        )
        if not p1_matrix.empty
        else pd.DataFrame(columns=["ticker", "p1_signals", "p1_win_rate", "p1_return", "p1_top_win_contrib", "p1_profit_factor", "p1_quality_tier"])
    )
    p2_sub = (
        p2_matrix[["ticker", "total_signal", "win_rate", "target_return", "top_win_contribution", "profit_factor", "quality_tier"]].rename(
            columns={
                "total_signal": "p2_signals",
                "win_rate": "p2_win_rate",
                "target_return": "p2_return",
                "top_win_contribution": "p2_top_win_contrib",
                "profit_factor": "p2_profit_factor",
                "quality_tier": "p2_quality_tier",
            }
        )
        if not p2_matrix.empty
        else pd.DataFrame(columns=["ticker", "p2_signals", "p2_win_rate", "p2_return", "p2_top_win_contrib", "p2_profit_factor", "p2_quality_tier"])
    )

    # True Period 1 LEFT JOIN Period 2 table (anchored on anchor_tickers_df if provided, else p1_matrix)
    anchor_base = None
    if anchor_tickers_df is not None and not anchor_tickers_df.empty and "ticker" in anchor_tickers_df.columns:
        p1_base_cols = [c for c in ["ticker", "name", "sector", "industry", "market_cap_b"] if c in anchor_tickers_df.columns]
        anchor_base = anchor_tickers_df[p1_base_cols].drop_duplicates(subset=["ticker"]).copy()
    elif not p1_matrix.empty:
        p1_base_cols = [c for c in ["ticker", "name", "sector", "industry", "market_cap_b"] if c in p1_matrix.columns]
        anchor_base = p1_matrix[p1_base_cols].copy()

    if anchor_base is not None and not anchor_base.empty:
        p1_left = anchor_base.merge(p1_sub, on="ticker", how="left").merge(p2_sub, on="ticker", how="left")
        p1_left["p1_signals"] = p1_left["p1_signals"].fillna(0).astype(int)
        p1_left["p2_signals"] = p1_left["p2_signals"].fillna(0).astype(int)
        for c in ["p1_win_rate", "p1_return", "p1_top_win_contrib", "p1_profit_factor", "p2_win_rate", "p2_return", "p2_top_win_contrib", "p2_profit_factor"]:
            p1_left[c] = p1_left[c].fillna(0.0).round(2)
        p1_left["p1_quality_tier"] = np.where(
            p1_left["p1_signals"] == 0,
            "Fresh Wave (0 P1 Signals)",
            p1_left["p1_quality_tier"].fillna("Weak / Unprofitable"),
        )
        p1_left["p2_quality_tier"] = np.where(
            p1_left["p2_signals"] == 0,
            "No P2 Signals",
            p1_left["p2_quality_tier"].fillna("Weak / Unprofitable"),
        )
        p1_left["return_delta"] = (p1_left["p2_return"] - p1_left["p1_return"]).round(2)
        p1_left["win_rate_delta"] = (p1_left["p2_win_rate"] - p1_left["p1_win_rate"]).round(1)
        p1_r_arr = p1_left["p1_return"].to_numpy(dtype=float)
        p1_w_arr = p1_left["p1_win_rate"].to_numpy(dtype=float)
        p1_left["p1_composite_score"] = np.round(
            np.where(p1_r_arr > 0.0, p1_r_arr * np.power(np.maximum(p1_w_arr, 0.0) / 100.0, 1.5), p1_r_arr), 2
        )

        p1_zero = p1_left["p1_signals"] == 0
        p1_good = (p1_left["p1_return"] > 0.0) & (p1_left["p1_win_rate"] >= 50.0)
        p2_has_sig = p1_left["p2_signals"] > 0
        p2_good = p2_has_sig & (p1_left["p2_return"] > 0.0) & (p1_left["p2_win_rate"] >= 50.0)
        p2_pos = p2_has_sig & (p1_left["p2_return"] > 0.0)

        p1_left["follow_through_status"] = np.select(
            [
                p1_good & p2_good,
                p1_good & p2_pos & (~p2_good),
                p1_good & p2_has_sig & (~p2_pos),
                p1_good & (~p2_has_sig),
                p1_zero & p2_good,
                p1_zero & p2_pos & (~p2_good),
                p1_zero & p2_has_sig & (~p2_pos),
                p1_zero & (~p2_has_sig),
                (~p1_good) & p2_good,
            ],
            [
                "🟢 Consistent Winner (Good in P1 & P2)",
                "🔵 Still Profitable in P2 (WR < 50%)",
                "🔴 Reversed to Loss in P2",
                "⚪ No Signals in P2",
                "🌊 Fresh Wave Winner in P2 (0 P1 Signals)",
                "🌊 Fresh Wave Profitable in P2 (WR < 50%)",
                "🔴 Fresh Wave Loss in P2",
                "⚪ Fresh Wave — No Signals in P2",
                "🟡 Weak in P1 → Improved in P2",
            ],
            default="⚫ Weak in Both P1 & P2",
        )
        p1_left = p1_left.sort_values(by=["p1_return", "p1_win_rate"], ascending=[False, False]).reset_index(drop=True)
    else:
        p1_left = pd.DataFrame()

    comb = all_t[["ticker", "name", "sector", "total_signal", "win_rate", "target_return", "profit_factor"]].merge(
        p1_sub, on="ticker", how="left"
    ).merge(p2_sub, on="ticker", how="left")

    for c in ["p1_signals", "p2_signals"]:
        comb[c] = comb[c].fillna(0).astype(int)
    for c in ["p1_win_rate", "p1_return", "p1_top_win_contrib", "p1_profit_factor", "p2_win_rate", "p2_return", "p2_top_win_contrib", "p2_profit_factor"]:
        comb[c] = comb[c].fillna(0.0).round(2)

    comb["both_profitable"] = (
        (comb["p1_signals"] > 0)
        & (comb["p2_signals"] > 0)
        & (comb["p1_return"] > 0)
        & (comb["p2_return"] > 0)
    )
    comb["both_high_winrate"] = (
        comb["both_profitable"]
        & (comb["p1_win_rate"] >= 50.0)
        & (comb["p2_win_rate"] >= 50.0)
    )
    comb = comb.sort_values(by=["both_high_winrate", "target_return"], ascending=[False, False]).reset_index(drop=True)

    return {
        "p1_kpis": _period_kpis(p1_df, p1_yearly),
        "p2_kpis": _period_kpis(p2_df, p2_yearly),
        "p1_matrix": p1_matrix,
        "p2_matrix": p2_matrix,
        "p1_yearly": p1_yearly,
        "p2_yearly": p2_yearly,
        "p1_trades": p1_trades,
        "p2_trades": p2_trades,
        "combined_tickers": comb,
        "p1_left_join_p2": p1_left,
    }

