# 📈 Supertrend Strategy Quantitative Stock Analysis

A comprehensive quantitative research and visual analytics suite for evaluating **10 Supertrend Trading Strategies** across the S&P 100, S&P 500, and Expanded Tech stock universes.

The project's layout, interactive 8-tab Streamlit dashboard, multi-factor statistical engine, and SQLite caching architecture mirror **Vegas Chart Analysis**, while implementing the Supertrend strategies from **Stock Market Analysis** (specifically excluding Weekly EMA / Weekly Supertrend filter variants).

---

## 🎯 Included Supertrend Strategies (10 Modes)

All 10 strategies combine Wilder's RMA Supertrend (`ATR Length`, `ATR Multiplier`), `EMA 200`, `ADX`, and `Swing High/Low` structures, organized into **5 Entry Families × 2 Exit Modes**:

| # | Strategy Key | Strategy Name | Entry Condition | Exit Condition |
|---|---|---|---|---|
| 1 | `trend` | **Supertrend + EMA200 (Trend Exit)** | Supertrend flips Bearish → Bullish AND `Close > EMA200` AND `Supertrend Lower Band > EMA200` | Supertrend flips Bullish → Bearish |
| 2 | `tp` | **Supertrend + EMA200 (TP/SL Exit)** | Same as `trend` | Swing Low Stop-Loss or `RR × Risk` Take-Profit |
| 3 | `supertrend_no_ema_trend` | **Supertrend + Price > EMA200 Only (Trend Exit)** | Supertrend flips Bearish → Bullish AND `Close > EMA200` (Lower Band not required > EMA200) | Supertrend flips Bullish → Bearish |
| 4 | `supertrend_no_ema_tp` | **Supertrend + Price > EMA200 Only (TP/SL Exit)** | Same as `supertrend_no_ema_trend` | Swing Low Stop-Loss or `RR × Risk` Take-Profit |
| 5 | `adx_trend` | **Supertrend + EMA200 + ADX >= Threshold (Trend Exit)** | `trend` entry + `ADX(14) >= Threshold` (default 20) | Supertrend flips Bullish → Bearish |
| 6 | `adx_tp` | **Supertrend + EMA200 + ADX >= Threshold (TP/SL Exit)** | Same as `adx_trend` | Swing Low Stop-Loss or `RR × Risk` Take-Profit |
| 7 | `adx_uptrend` | **Supertrend + EMA200 + ADX Rising (Trend Exit)** | `trend` entry + `ADX[t] > ADX[t-1]` | Supertrend flips Bullish → Bearish |
| 8 | `adx_uptrend_tp` | **Supertrend + EMA200 + ADX Rising (TP/SL Exit)** | Same as `adx_uptrend` | Swing Low Stop-Loss or `RR × Risk` Take-Profit |
| 9 | `cross_trend` | **Supertrend / EMA200 Cross (Trend Exit)** | (`trend` flip entry) OR (Already Bullish Supertrend & Lower Band crosses above EMA200 with `Close > EMA200`) | Supertrend flips Bullish → Bearish |
| 10 | `cross_tp` | **Supertrend / EMA200 Cross (TP/SL Exit)** | Same as `cross_trend` | Swing Low Stop-Loss or `RR × Risk` Take-Profit |

> **Note:** Strategies involving Weekly EMA / Weekly Supertrend filters (`weekly_trend` / `weekly_long` and `weekly_bull_ema`) are intentionally excluded.

---

## 🖥️ Interactive Dashboard (8 Tabs)

Launch via `streamlit run app.py` or `run_dashboard.bat`:

1. **🏢 Sector & Industry**: Win rate, average return, profit factor, and alpha vs SPY across GICS sectors and sub-industries.
2. **💰 Market Cap & P/E**: Performance segmented by Market Cap tier (Mega/Large/Mid/Small) and valuation P/E tier.
3. **📅 Seasonality (Year & Month)**: Yearly macro-regime breakdowns, monthly seasonality edge (Jan–Dec), and **All 10 Supertrend Strategies Head-to-Head Comparison**.
4. **🔬 Multi-Factor Optimizer**: Ranked Sector × Market Cap, Sector × P/E, and Sector × Trend Strength combinations + feature correlations.
5. **🕯️ Chart Gallery & Backtester**: High-resolution 2-panel Matplotlib charts (Candlesticks + Supertrend Bullish/Bearish bands + EMA200 + Swing TP/SL lines + Entry/Exit markers + ADX sub-panel).
6. **📋 Signal Explorer**: Filterable, downloadable table of every historical Supertrend trade signal.
7. **🎯 Target Optimizer**: Evaluates fixed percentage targets (+5%, +10%, +15%, +20%), R-multiples (1R, 1.5R, 2R, 3R), and trailing stops across MFE/MAE distributions.
8. **📖 Strategy Guide**: Complete mathematical formulation and indicator rules.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run CLI analysis to generate CSV reports & sample charts
python run_analysis.py

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

