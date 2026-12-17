"""Visualizations for Supertrend analysis, performance charts, and candlestick overlays."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    DEFAULT_ADX_THRESHOLD,
    DEFAULT_ATR_LENGTH,
    DEFAULT_EMA_LENGTH,
    DEFAULT_FACTOR,
    DEFAULT_SWING_LOOKBACK,
)
from src.supertrend_engine import calculate_supertrend_indicators


def generate_signal_candlestick_chart(
    df: pd.DataFrame,
    signal_date: str,
    ticker: str,
    output_path: Optional[Path | str] = None,
    forward_days: int = 20,
    window_before: int = 80,
    window_after: int = 60,
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
    ema_length: int = DEFAULT_EMA_LENGTH,
    swing_lookback: int = DEFAULT_SWING_LOOKBACK,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    trade_record: Optional[pd.Series | dict] = None,
    evaluation_mode: str = "strategy",
) -> plt.Figure:
    """Generate a high-quality matplotlib candlestick + ADX chart with Supertrend bands, EMA200, and trade markers."""
    data = calculate_supertrend_indicators(
        df,
        atr_length=atr_length,
        factor=factor,
        ema_length=ema_length,
        swing_lookback=swing_lookback,
    )
    data["date_str"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")

    match_indices = data.index[data["date_str"] == signal_date].tolist()
    if not match_indices:
        sig_dt = pd.to_datetime(signal_date)
        match_indices = [(data["date"] - sig_dt).abs().argmin()]

    sig_idx = match_indices[0]

    # Determine exit index to ensure chart window covers the trade exit
    held_days = forward_days
    if trade_record is not None and evaluation_mode == "strategy":
        td = trade_record.get("target_days")
        if td is not None and pd.notna(td):
            held_days = max(int(td), forward_days)

    effective_after = max(window_after, held_days + 15)
    start_idx = max(0, sig_idx - window_before)
    end_idx = min(len(data), sig_idx + effective_after)
    subset = data.iloc[start_idx:end_idx].copy().reset_index(drop=True)
    subset_sig_idx = sig_idx - start_idx

    fig, (ax, ax_adx) = plt.subplots(
        2, 1, figsize=(13.5, 7.5), dpi=150, gridspec_kw={"height_ratios": [3.4, 1.0]}, sharex=True
    )
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax_adx.set_facecolor("#1e293b")

    opens = subset["open"].values.astype(float)
    highs = subset["high"].values.astype(float)
    lows = subset["low"].values.astype(float)
    closes = subset["close"].values.astype(float)
    x = np.arange(len(subset))

    colors = ["#22c55e" if c >= o else "#ef4444" for o, c in zip(opens, closes)]
    width = 0.65

    for i in range(len(subset)):
        ax.vlines(x[i], lows[i], highs[i], color=colors[i], linewidth=1.2, alpha=0.9)
        ax.add_patch(
            plt.Rectangle(
                (x[i] - width / 2, min(opens[i], closes[i])),
                width,
                abs(closes[i] - opens[i]) or 0.01,
                facecolor=colors[i],
                edgecolor=colors[i],
                alpha=0.85,
            )
        )

    # Plot EMA(200)
    ax.plot(x, subset["ema200"], color="#38bdf8", linewidth=2.0, label=f"EMA({ema_length}) Baseline")

    # Plot Supertrend Bullish (Green) and Bearish (Red) bands
    st_vals = subset["supertrend"].to_numpy(dtype=float)
    st_dirs = subset["direction"].to_numpy(dtype=int)
    bull_line = np.where(st_dirs == 1, st_vals, np.nan)
    bear_line = np.where(st_dirs == -1, st_vals, np.nan)

    ax.plot(
        x,
        bull_line,
        color="#22c55e",
        linewidth=2.0,
        linestyle="-",
        label=f"Supertrend Bullish (ATR {atr_length}, {factor:.1f}x)",
    )
    ax.plot(
        x,
        bear_line,
        color="#ef4444",
        linewidth=2.0,
        linestyle="-",
        label=f"Supertrend Bearish (ATR {atr_length}, {factor:.1f}x)",
    )

    # Entry marker
    side = str(trade_record.get("side", "long")) if trade_record is not None else "long"
    entry_price = (
        float(trade_record["entry_price"])
        if (trade_record is not None and pd.notna(trade_record.get("entry_price")))
        else float(closes[subset_sig_idx])
    )
    is_short = (side.lower() == "short")

    if is_short:
        ax.scatter(
            [subset_sig_idx],
            [highs[subset_sig_idx] * 1.015],
            marker="v",
            s=170,
            color="#f43f5e",
            edgecolors="#ffffff",
            linewidths=1.5,
            zorder=10,
            label="Supertrend Short Entry",
        )
        ax.annotate(
            f"SHORT @ ${entry_price:.2f}\n{signal_date}",
            (subset_sig_idx, highs[subset_sig_idx] * 1.018),
            xytext=(0, 22),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#fda4af",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#4c0519", edgecolor="#f43f5e", alpha=0.92),
        )
    else:
        ax.scatter(
            [subset_sig_idx],
            [lows[subset_sig_idx] * 0.985],
            marker="^",
            s=170,
            color="#4ade80",
            edgecolors="#ffffff",
            linewidths=1.5,
            zorder=10,
            label="Supertrend Long Entry",
        )
        ax.annotate(
            f"BUY @ ${entry_price:.2f}\n{signal_date}",
            (subset_sig_idx, lows[subset_sig_idx] * 0.98),
            xytext=(0, -28),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#4ade80",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#022c22", edgecolor="#4ade80", alpha=0.92),
        )

    # Plot Exit Marker & TP/SL lines
    if evaluation_mode == "strategy" and trade_record is not None:
        tp_val = trade_record.get("tp_price")
        sl_val = trade_record.get("sl_price")
        if tp_val is not None and pd.notna(tp_val) and float(tp_val) > 0:
            ax.axhline(
                float(tp_val),
                color="#22c55e",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                label=f"Swing TP (${float(tp_val):.2f})",
            )
        if sl_val is not None and pd.notna(sl_val) and float(sl_val) > 0:
            ax.axhline(
                float(sl_val),
                color="#ef4444",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                label=f"Swing SL (${float(sl_val):.2f})",
            )

        exit_date_str = str(trade_record.get("target_exit_date", ""))[:10]
        exit_matches = subset.index[subset["date_str"] == exit_date_str].tolist()
        if exit_matches:
            exit_idx = exit_matches[0]
        else:
            t_days = int(trade_record.get("target_days") or forward_days)
            exit_idx = min(len(subset) - 1, subset_sig_idx + t_days)

        exit_price = (
            float(trade_record["target_exit_price"])
            if pd.notna(trade_record.get("target_exit_price"))
            else float(closes[exit_idx])
        )
        ret = (
            float(trade_record["target_return"])
            if pd.notna(trade_record.get("target_return"))
            else (((exit_price - entry_price) / entry_price) * 100.0)
        )
        outcome = str(trade_record.get("target_outcome", "Supertrend Exit"))
        exit_reason = str(trade_record.get("exit_reason", outcome))
        hit_day = max(1, exit_idx - subset_sig_idx)

        if outcome in ("Target Hit", "Supertrend Win"):
            ax.scatter([exit_idx], [exit_price], marker="*", s=240, color="#fbbf24", edgecolors="#ffffff", zorder=12)
            ax.annotate(
                f"🎯 {outcome.upper()} ({ret:+.2f}%)\nDay {hit_day} @ ${exit_price:.2f} [{exit_reason}]\n{subset['date_str'].iloc[exit_idx]}",
                (exit_idx, exit_price),
                xytext=(0, 24),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color="#fbbf24",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#1e1b4b", edgecolor="#fbbf24", alpha=0.95),
            )
            ax.plot([subset_sig_idx, exit_idx], [entry_price, exit_price], color="#22c55e", linestyle=":", linewidth=1.8, alpha=0.9)
        elif outcome == "Stop Loss":
            ax.scatter([exit_idx], [exit_price], marker="X", s=190, color="#ef4444", edgecolors="#ffffff", zorder=12)
            ax.annotate(
                f"🛑 STOP LOSS ({ret:+.2f}%)\nDay {hit_day} @ ${exit_price:.2f}\n{subset['date_str'].iloc[exit_idx]}",
                (exit_idx, exit_price),
                xytext=(0, -28),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color="#ef4444",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#450a0a", edgecolor="#ef4444", alpha=0.95),
            )
            ax.plot([subset_sig_idx, exit_idx], [entry_price, exit_price], color="#ef4444", linestyle=":", linewidth=1.8, alpha=0.9)
        elif outcome == "Supertrend Loss":
            ax.scatter([exit_idx], [exit_price], marker="D", s=145, color="#f97316", edgecolors="#ffffff", zorder=12)
            ax.annotate(
                f"🔴 TREND EXIT ({ret:+.2f}%)\nDay {hit_day} @ ${exit_price:.2f}\n{subset['date_str'].iloc[exit_idx]}",
                (exit_idx, exit_price),
                xytext=(0, 22),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color="#f97316",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#2a1205", edgecolor="#f97316", alpha=0.95),
            )
            ax.plot([subset_sig_idx, exit_idx], [entry_price, exit_price], color="#f97316", linestyle=":", linewidth=1.8, alpha=0.9)
        else:
            ax.scatter([exit_idx], [exit_price], marker="o", s=95, color="#94a3b8", edgecolors="#ffffff", zorder=10)
            ax.annotate(
                f"Exit Day {hit_day}: ${exit_price:.2f}\n({ret:+.2f}%)",
                (exit_idx, exit_price),
                xytext=(0, 18),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#cbd5e1",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#64748b", alpha=0.9),
            )
            ax.plot([subset_sig_idx, exit_idx], [entry_price, exit_price], color="#94a3b8", linestyle=":", linewidth=1.5, alpha=0.8)
    else:
        exit_idx = subset_sig_idx + forward_days
        if exit_idx < len(subset):
            exit_price = float(closes[exit_idx])
            ret = ((exit_price - entry_price) / entry_price) * 100.0
            if is_short:
                ret = -ret
            exit_color = "#22c55e" if ret >= 0 else "#ef4444"
            ax.scatter([exit_idx], [exit_price], marker="o", s=90, color=exit_color, edgecolors="#ffffff", zorder=10)
            ax.annotate(
                f"Exit {forward_days}d: ${exit_price:.2f}\n({ret:+.2f}%)",
                (exit_idx, exit_price),
                xytext=(0, 18),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=exit_color,
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1e1b4b", edgecolor=exit_color, alpha=0.9),
            )
            ax.plot([subset_sig_idx, exit_idx], [entry_price, exit_price], color=exit_color, linestyle="--", alpha=0.75)

    # Plot ADX panel
    adx_series = subset["adx"].to_numpy(dtype=float)
    ax_adx.plot(x, adx_series, color="#a855f7", linewidth=1.8, label=f"ADX({atr_length})")
    ax_adx.axhline(adx_threshold, color="#f59e0b", linestyle="--", linewidth=1.2, alpha=0.85, label=f"ADX Threshold ({adx_threshold:.0f})")
    ax_adx.axvline(subset_sig_idx, color="#4ade80", linestyle=":", linewidth=1.2, alpha=0.7)
    ax_adx.set_ylabel("ADX", color="#cbd5e1", fontsize=9)
    ax_adx.tick_params(colors="#cbd5e1", labelsize=8)
    ax_adx.grid(True, color="#334155", linestyle=":", alpha=0.6)
    ax_adx.legend(loc="upper left", facecolor="#1e293b", edgecolor="#475569", labelcolor="#cbd5e1", fontsize=7.5, ncol=2)
    for spine in ax_adx.spines.values():
        spine.set_color("#475569")

    # Date axis formatting
    step = max(1, len(subset) // 10)
    tick_pos = list(range(0, len(subset), step))
    ax_adx.set_xticks(tick_pos)
    ax_adx.set_xticklabels([subset["date_str"].iloc[pos] for pos in tick_pos], rotation=35, ha="right", color="#cbd5e1", fontsize=8)

    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#475569")

    strat_lbl = trade_record.get("strategy_mode", "supertrend") if trade_record is not None else "supertrend"
    ax.set_title(
        f"{ticker} — Supertrend + EMA({ema_length}) Strategy Signal ({signal_date}) [{strat_lbl.upper()}]",
        color="#f8fafc",
        fontsize=13,
        weight="bold",
        pad=12,
    )
    ax.set_ylabel("Price ($)", color="#cbd5e1", fontsize=10)
    ax.grid(True, color="#334155", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", facecolor="#1e293b", edgecolor="#475569", labelcolor="#cbd5e1", fontsize=8, ncol=3)

    fig.tight_layout()

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, facecolor=fig.get_facecolor(), edgecolor="none")

    return fig


def create_strategy_comparison_plotly(comp_df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly bar chart comparing the 10 Supertrend strategies."""
    if comp_df.empty:
        return go.Figure()

    df_sorted = comp_df.sort_values(by="supertrend_score", ascending=True)
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in df_sorted["mean_return"]]
    fig.add_trace(
        go.Bar(
            y=df_sorted["short_name"],
            x=df_sorted["mean_return"],
            orientation="h",
            name="Mean Return (%)",
            marker=dict(color=colors),
            text=[f"{r:+.2f}% ({w:.1f}% Win | PF {pf:.2f})" for r, w, pf in zip(df_sorted["mean_return"], df_sorted["win_rate"], df_sorted["profit_factor"])],
            textposition="auto",
        ),
        secondary_y=False,
    )

    fig.update_layout(
        title="Comparison of All 10 Supertrend Strategies (Ranked by Composite Score)",
        xaxis_title="Mean Trade Return (%)",
        yaxis_title="Supertrend Strategy",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=440,
    )
    return fig


def create_sector_bar_chart_plotly(sector_df: pd.DataFrame, return_col: str = "target_return") -> go.Figure:
    """Create interactive Plotly bar chart comparing mean return and win rate by sector."""
    if sector_df.empty:
        return go.Figure()

    df_sorted = sector_df.sort_values(by="mean_return", ascending=True)
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in df_sorted["mean_return"]]
    fig.add_trace(
        go.Bar(
            y=df_sorted["sector"],
            x=df_sorted["mean_return"],
            orientation="h",
            name="Mean Return (%)",
            marker=dict(color=colors),
            text=[f"{r:+.1f}%" for r in df_sorted["mean_return"]],
            textposition="auto",
        ),
        secondary_y=False,
    )

    lbl = "Strategy Exit" if return_col == "target_return" else return_col.replace("return_", "")
    fig.update_layout(
        title=f"Supertrend Performance by Sector ({lbl})",
        xaxis_title="Average Return (%)",
        yaxis_title="Sector",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=450,
    )
    return fig


def create_cap_bar_chart_plotly(cap_df: pd.DataFrame, return_col: str = "target_return") -> go.Figure:
    """Create interactive Plotly chart comparing Market Cap tiers."""
    if cap_df.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cap_df["cap_category"],
            y=cap_df["mean_return"],
            name="Mean Return (%)",
            marker_color="#38bdf8",
            text=[f"{r:+.1f}%" for r in cap_df["mean_return"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cap_df["cap_category"],
            y=cap_df["win_rate"],
            name="Win Rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#f59e0b", width=3),
            marker=dict(size=9),
        )
    )

    fig.update_layout(
        title="Supertrend Performance by Market Capitalization Tier",
        yaxis=dict(title="Mean Return (%)"),
        yaxis2=dict(title="Win Rate (%)", overlaying="y", side="right", range=[0, 100]),
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=380,
    )
    return fig


def create_pe_bar_chart_plotly(pe_df: pd.DataFrame, return_col: str = "target_return") -> go.Figure:
    """Create interactive Plotly chart comparing P/E valuation tiers."""
    if pe_df.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pe_df["pe_category"],
            y=pe_df["mean_return"],
            name="Mean Return (%)",
            marker_color="#a855f7",
            text=[f"{r:+.1f}%" for r in pe_df["mean_return"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pe_df["pe_category"],
            y=pe_df["win_rate"],
            name="Win Rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#10b981", width=3),
            marker=dict(size=9),
        )
    )

    fig.update_layout(
        title="Supertrend Performance by P/E Valuation Tier",
        yaxis=dict(title="Mean Return (%)"),
        yaxis2=dict(title="Win Rate (%)", overlaying="y", side="right", range=[0, 100]),
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=380,
    )
    return fig


def create_scatter_regression_plotly(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
) -> go.Figure:
    """Create interactive scatter plot with trendline relating a fundamental factor to return."""
    valid = df.dropna(subset=[x_col, y_col])
    if valid.empty:
        return go.Figure()

    fig = go.Figure()
    hover_texts = [
        f"<b>{row.get('ticker')}</b> ({row.get('name', '')})<br>"
        f"Date: {row.get('signal_date')}<br>"
        f"Sector: {row.get('sector', '')}<br>"
        f"{x_label}: {row[x_col]:.2f}<br>"
        f"{y_label}: {row[y_col]:.2f}%"
        for _, row in valid.iterrows()
    ]

    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in valid[y_col]]
    fig.add_trace(
        go.Scatter(
            x=valid[x_col],
            y=valid[y_col],
            mode="markers",
            marker=dict(size=8, color=colors, opacity=0.75, line=dict(color="#334155", width=1)),
            text=hover_texts,
            hoverinfo="text",
            name="Signals",
        )
    )

    if len(valid) > 2:
        m, b = np.polyfit(valid[x_col], valid[y_col], 1)
        x_trend = np.linspace(valid[x_col].min(), valid[x_col].max(), 100)
        y_trend = m * x_trend + b
        corr = valid[x_col].corr(valid[y_col])
        fig.add_trace(
            go.Scatter(
                x=x_trend,
                y=y_trend,
                mode="lines",
                name=f"Trendline (r = {corr:.2f})",
                line=dict(color="#f59e0b", width=2.5, dash="dash"),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=400,
    )
    return fig


def create_return_distribution_plotly(df: pd.DataFrame, return_col: str) -> go.Figure:
    """Plot return distribution histogram with mean and median markers."""
    valid = df[return_col].dropna()
    if valid.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=valid,
            nbinsx=35,
            marker_color="#6366f1",
            opacity=0.8,
            name="Return Dist",
        )
    )

    mean_val = float(valid.mean())
    median_val = float(valid.median())

    fig.add_vline(x=mean_val, line_width=2, line_dash="dash", line_color="#22c55e", annotation_text=f"Mean: {mean_val:+.1f}%")
    fig.add_vline(x=median_val, line_width=2, line_dash="dot", line_color="#38bdf8", annotation_text=f"Median: {median_val:+.1f}%")
    fig.add_vline(x=0, line_width=1.5, line_color="#ffffff", annotation_text="0% Breakeven")

    lbl = "Strategy Realized Return" if return_col == "target_return" else return_col.replace("return_", "")
    fig.update_layout(
        title=f"Return Distribution ({lbl})",
        xaxis_title="Return (%)",
        yaxis_title="Signal Count",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=380,
    )
    return fig


def create_industry_bar_chart_plotly(industry_df: pd.DataFrame, return_col: str = "target_return", top_n: int = 15) -> go.Figure:
    """Create interactive Plotly bar chart comparing Sub-Industry performance."""
    if industry_df.empty:
        return go.Figure()

    df_subset = industry_df.head(top_n).sort_values(by="mean_return", ascending=True)

    fig = go.Figure()
    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in df_subset["mean_return"]]
    fig.add_trace(
        go.Bar(
            y=df_subset["industry"],
            x=df_subset["mean_return"],
            orientation="h",
            name="Mean Return (%)",
            marker=dict(color=colors),
            text=[f"{r:+.1f}% ({w:.0f}% win)" for r, w in zip(df_subset["mean_return"], df_subset["win_rate"])],
            textposition="auto",
        )
    )

    lbl = "Strategy Exit" if return_col == "target_return" else return_col.replace("return_", "")
    fig.update_layout(
        title=f"Top Sub-Industries Performance ({lbl})",
        xaxis_title="Average Return (%)",
        yaxis_title="Sub-Industry",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=max(400, len(df_subset) * 28),
    )
    return fig


def create_yearly_bar_chart_plotly(year_df: pd.DataFrame, return_col: str = "target_return") -> go.Figure:
    """Create interactive Plotly chart comparing Supertrend returns and win rates by Year."""
    if year_df.empty:
        return go.Figure()

    fig = go.Figure()
    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in year_df["mean_return"]]
    fig.add_trace(
        go.Bar(
            x=year_df["year"],
            y=year_df["mean_return"],
            name="Mean Return (%)",
            marker_color=colors,
            text=[f"{r:+.1f}%" for r in year_df["mean_return"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=year_df["year"],
            y=year_df["win_rate"],
            name="Win Rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#f59e0b", width=3),
            marker=dict(size=9),
        )
    )

    lbl = "Strategy Exit" if return_col == "target_return" else return_col.replace("return_", "")
    fig.update_layout(
        title=f"Year-by-Year Supertrend Performance ({lbl})",
        xaxis_title="Year",
        yaxis=dict(title="Mean Return (%)"),
        yaxis2=dict(title="Win Rate (%)", overlaying="y", side="right", range=[0, 100]),
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=380,
    )
    return fig


def create_monthly_seasonality_plotly(month_df: pd.DataFrame, return_col: str = "target_return") -> go.Figure:
    """Create interactive seasonality chart comparing performance by Calendar Month."""
    if month_df.empty:
        return go.Figure()

    fig = go.Figure()
    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in month_df["mean_return"]]
    fig.add_trace(
        go.Bar(
            x=month_df["month"],
            y=month_df["mean_return"],
            name="Mean Return (%)",
            marker_color=colors,
            text=[f"{r:+.1f}%" for r in month_df["mean_return"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=month_df["month"],
            y=month_df["win_rate"],
            name="Win Rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=8),
        )
    )

    lbl = "Strategy Exit" if return_col == "target_return" else return_col.replace("return_", "")
    fig.update_layout(
        title=f"Monthly Seasonality Pattern ({lbl})",
        xaxis_title="Calendar Month",
        yaxis=dict(title="Mean Return (%)"),
        yaxis2=dict(title="Win Rate (%)", overlaying="y", side="right", range=[0, 100]),
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=380,
    )
    return fig


def create_timeline_scatter_plotly(df: pd.DataFrame, return_col: str = "target_return") -> go.Figure:
    """Create interactive timeline scatter plot of all historical signals."""
    valid = df.dropna(subset=["signal_date", return_col]).copy()
    if valid.empty:
        return go.Figure()

    valid["date_dt"] = pd.to_datetime(valid["signal_date"])
    valid.sort_values(by="date_dt", inplace=True)

    has_target = ("target_outcome" in valid.columns) and (return_col == "target_return")

    if has_target:
        outcome_color_map = {
            "Target Hit": "#22c55e",
            "Supertrend Win": "#22c55e",
            "Supertrend Exit (Gain)": "#22c55e",
            "Supertrend Exit": "#22c55e",
            "Stop Loss": "#ef4444",
            "Supertrend Loss": "#f97316",
            "Supertrend Exit (Loss)": "#f97316",
            "Timeout": "#94a3b8",
        }
        colors = [outcome_color_map.get(str(o), "#38bdf8") for o in valid["target_outcome"]]
        hover_texts = [
            f"<b>{row.get('ticker')}</b> ({row.get('sector', '')})<br>"
            f"Signal Date: {row.get('signal_date')}<br>"
            f"Outcome: <b>{row.get('target_outcome', 'N/A')}</b> (Day {row.get('target_days', 'N/A')})<br>"
            f"Exit Date: {row.get('target_exit_date', 'N/A')}<br>"
            f"Realized Return: {row[return_col]:+.2f}%"
            for _, row in valid.iterrows()
        ]
        lbl = "Realized Strategy Return"
    else:
        colors = ["#22c55e" if r >= 0 else "#ef4444" for r in valid[return_col]]
        hover_texts = [
            f"<b>{row.get('ticker')}</b> ({row.get('sector', '')})<br>"
            f"Date: {row.get('signal_date')}<br>"
            f"Return: {row[return_col]:+.2f}%<br>"
            f"MFE (Peak): {row.get('mfe_20d', 0):+.2f}%<br>"
            f"MAE (Drawdown): {row.get('mae_20d', 0):+.2f}%"
            for _, row in valid.iterrows()
        ]
        lbl = return_col.replace("return_", "")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid["date_dt"],
            y=valid[return_col],
            mode="markers",
            marker=dict(
                size=8,
                color=colors,
                opacity=0.8,
                line=dict(width=1, color="#334155"),
            ),
            text=hover_texts,
            hoverinfo="text",
            name="Signals",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")

    fig.update_layout(
        title=f"Historical Signal Timeline ({lbl})",
        xaxis_title="Signal Trigger Date",
        yaxis_title="Return (%)",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=30),
        height=380,
    )
    return fig


def create_tp_sensitivity_plotly(tp_df: pd.DataFrame) -> go.Figure:
    """Create dual-axis Plotly chart showing Win Rate (%), Mean Return (%), and Profit Factor vs TP Multiplier."""
    if tp_df.empty:
        return go.Figure()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Win Rate (%) vs Mean Return (%) by TP Multiplier",
            "Profit Factor & Composite Score by TP Multiplier",
        ),
        specs=[[{"secondary_y": True}, {"secondary_y": True}]],
    )

    x_labels = [f"{v:.2g}R" for v in tp_df["tp_multiplier"]]

    # Left subplot: Win Rate (bars) + Mean Return (line)
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=tp_df["win_rate"],
            name="Win Rate (%)",
            marker_color="#38bdf8",
            opacity=0.75,
            text=[f"{v:.1f}%" for v in tp_df["win_rate"]],
            textposition="auto",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=tp_df["mean_return"],
            name="Mean Return (%)",
            mode="lines+markers+text",
            line=dict(color="#22c55e", width=3),
            marker=dict(size=9, color="#22c55e"),
            text=[f"{v:+.2f}%" for v in tp_df["mean_return"]],
            textposition="top center",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    # Right subplot: Profit Factor (bars) + Composite Score (line)
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=tp_df["profit_factor"],
            name="Profit Factor",
            marker_color="#f59e0b",
            opacity=0.8,
            text=[f"{v:.2f}" for v in tp_df["profit_factor"]],
            textposition="auto",
        ),
        row=1,
        col=2,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=tp_df["supertrend_score"],
            name="Composite Score",
            mode="lines+markers",
            line=dict(color="#a855f7", width=3),
            marker=dict(size=9, color="#a855f7"),
        ),
        row=1,
        col=2,
        secondary_y=True,
    )

    fig.update_yaxes(title_text="Win Rate (%)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Mean Return (%)", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Profit Factor", row=1, col=2, secondary_y=False)
    fig.update_yaxes(title_text="Composite Score", row=1, col=2, secondary_y=True)

    fig.update_layout(
        template="plotly_dark",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    return fig


def create_compounded_equity_plotly(
    yearly_df: pd.DataFrame,
    trade_curve_df: Optional[pd.DataFrame] = None,
    title: str = "Compounded Line ($) by Year",
    initial_capital: float = 10000.0,
    granularity: str = "yearly",
    height: int = 380,
) -> go.Figure:
    """Create interactive Plotly Compounded Line ($) chart matching the Power BI lineChart visual."""
    fig = go.Figure()

    if granularity == "trade" and trade_curve_df is not None and not trade_curve_df.empty:
        x_vals = [pd.to_datetime(trade_curve_df["_dt"].iloc[0]) - pd.Timedelta(days=1)] + list(
            pd.to_datetime(trade_curve_df["_dt"])
        )
        y_vals = [float(initial_capital)] + list(trade_curve_df["compounded_equity"].astype(float))
        hover_txt = ["Initial Capital"] + [
            f"{t} ({d}) | Equity: ${eq:,.2f}"
            for t, d, eq in zip(
                trade_curve_df["ticker"],
                trade_curve_df["signal_date"],
                trade_curve_df["compounded_equity"],
            )
        ]
        line_color = "#22c55e" if y_vals[-1] >= initial_capital else "#ef4444"
        fill_color = "rgba(34, 197, 94, 0.14)" if y_vals[-1] >= initial_capital else "rgba(239, 68, 68, 0.14)"
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name="Compounded Line ($)",
                line=dict(color=line_color, width=2.8),
                marker=dict(size=5, color=line_color),
                fill="tozeroy",
                fillcolor=fill_color,
                text=hover_txt,
                hovertemplate="%{text}<extra></extra>",
            )
        )
        x_title = "Signal Date"
    elif yearly_df is not None and not yearly_df.empty:
        x_vals = [str(y) for y in yearly_df["year_label"]]
        y_vals = list(yearly_df["compounded_equity"].astype(float))
        hover_txt = [
            f"Year: {yl}<br>Compounded Equity: ${eq:,.2f}<br>Signals: {sig} | Win Rate: {wr:.1f}% | Sum Return: {sr:+.1f}%"
            for yl, eq, sig, wr, sr in zip(
                yearly_df["year_label"],
                yearly_df["compounded_equity"],
                yearly_df["total_signal"],
                yearly_df["win_rate"],
                yearly_df["sum_return"],
            )
        ]
        line_color = "#38bdf8" if y_vals[-1] >= initial_capital else "#ef4444"
        fill_color = "rgba(56, 189, 248, 0.16)" if y_vals[-1] >= initial_capital else "rgba(239, 68, 68, 0.14)"
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers+text",
                name="Compounded Line ($)",
                line=dict(color=line_color, width=3.2),
                marker=dict(size=9, color=line_color, line=dict(color="#0f172a", width=1.5)),
                fill="tozeroy",
                fillcolor=fill_color,
                text=[f"${v:,.0f}" for v in y_vals],
                textposition="top center",
                hovertext=hover_txt,
                hoverinfo="text",
            )
        )
        x_title = "signal_date Year"
    else:
        return fig

    fig.add_hline(
        y=float(initial_capital),
        line_dash="dash",
        line_color="#94a3b8",
        line_width=1.5,
        annotation_text=f"Start (${initial_capital:,.0f})",
    )

    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="Compounded Line ($)",
        template="plotly_dark",
        height=height,
        margin=dict(l=20, r=20, t=50, b=30),
        showlegend=False,
    )
    return fig


def create_pbix_stock_quadrant_plotly(ticker_df: pd.DataFrame) -> go.Figure:
    """Plot Win Rate (%) vs Cumulative Return (%) quadrant scatter to spot repeatable high-return winners."""
    if ticker_df.empty:
        return go.Figure()

    color_map = {
        "Consistent Winner": "#22c55e",
        "Profitable / Concentrated": "#38bdf8",
        "Weak / Unprofitable": "#ef4444",
    }
    fig = go.Figure()
    for tier in ["Consistent Winner", "Profitable / Concentrated", "Weak / Unprofitable"]:
        sub = ticker_df[ticker_df["quality_tier"] == tier]
        if sub.empty:
            continue
        sizes = np.clip(sub["total_signal"].astype(float) * 4.5 + 8.0, 10.0, 32.0)
        hover_texts = [
            f"<b>{r['ticker']}</b> ({r.get('name', '')})<br>"
            f"Sector: {r.get('sector', 'Unknown')}<br>"
            f"Cumulative Return: {r['target_return']:+.2f}%<br>"
            f"Win Rate: {r['win_rate']:.1f}% ({r['total_signal']} signals)<br>"
            f"Profit Factor: {r['profit_factor']:.2f}<br>"
            f"Top Win Contribution: {r['top_win_contribution']:.1f}%"
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["win_rate"],
                y=sub["target_return"],
                mode="markers+text",
                name=tier,
                text=sub["ticker"],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(
                    size=sizes,
                    color=color_map.get(tier, "#38bdf8"),
                    opacity=0.85,
                    line=dict(width=1, color="#0f172a"),
                ),
                hovertext=hover_texts,
                hoverinfo="text",
            )
        )

    fig.add_vline(x=60.0, line_dash="dash", line_color="#f59e0b", line_width=1.3, annotation_text="60% Win Rate")
    fig.add_hline(y=80.0, line_dash="dot", line_color="#94a3b8", line_width=1.3, annotation_text="+80% Cumul. Return")

    fig.update_layout(
        title="Screened Stocks Quadrant: Win Rate (%) vs. Cumulative Return (%) [Bubble Size = Signal Count]",
        xaxis_title="Win Rate_S% (%)",
        yaxis_title="Cumulative Return (%)",
        template="plotly_dark",
        height=420,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


