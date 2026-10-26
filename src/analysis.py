"""Fundamental and statistical analysis engine for Supertrend signals."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def merge_signals_with_fundamentals(
    signals_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge signal events with stock fundamentals on ticker."""
    if signals_df.empty:
        return pd.DataFrame()
    if fundamentals_df.empty:
        return signals_df.copy()

    merged = pd.merge(signals_df, fundamentals_df, on="ticker", how="left")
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

    fundamental_vars = [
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
        "adx",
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

