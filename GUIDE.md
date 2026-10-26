# 📖 Supertrend Strategy Technical & Quantitative Guide

## 1. Core Indicator Mathematics

### 1.1 Wilder's Average True Range (RMA ATR)
True Range ($TR_t$) is defined as:
$$TR_t = \max\left(High_t - Low_t, |High_t - Close_{t-1}|, |Low_t - Close_{t-1}|\right)$$

Wilder's Smoothing ($RMA$) uses $\alpha = \frac{1}{N}$ (default $N = 10$):
$$ATR_t = \alpha \cdot TR_t + (1 - \alpha) \cdot ATR_{t-1}$$

### 1.2 Supertrend Band-Locking Algorithm
With $HL2_t = \frac{High_t + Low_t}{2}$ and multiplier $M$ (default $M = 3.0$):
- **Basic Upper Band**: $HL2_t + M \cdot ATR_t$
- **Basic Lower Band**: $HL2_t - M \cdot ATR_t$

**Band Locking Rules**:
- **Final Lower Band ($FLB_t$)**: Ratchets upward during bullish trends; never decreases unless the previous close broke below $FLB_{t-1}$.
- **Final Upper Band ($FUB_t$)**: Ratchets downward during bearish trends; never increases unless the previous close broke above $FUB_{t-1}$.
- **Trend State**:
  - Bullish (`st_trend = +1`) when `Close > Final Upper Band[t-1]`, plotting the green **Final Lower Band** as trailing support.
  - Bearish (`st_trend = -1`) when `Close < Final Lower Band[t-1]`, plotting the red **Final Upper Band** as overhead resistance.

### 1.3 EMA 200 & Wilder's ADX
- **EMA 200**: 200-day Exponential Moving Average ($\alpha = \frac{2}{200 + 1}$), acting as the structural institutional bull/bear dividing line.
- **ADX (14)**: Wilder's Directional Movement Index measuring trend strength ($+DI$, $-DI$, and smoothed $DX$).
  - `adx_trend` / `adx_tp`: Requires $ADX_t \ge \text{Threshold}$ (default 20).
  - `adx_uptrend` / `adx_uptrend_tp`: Requires $ADX_t > ADX_{t-1}$ (accelerating trend momentum).

---

## 2. Entry & Exit Mechanics Across the 10 Modes

### Entry Families (5 Families)
1. **Standard Supertrend + EMA200 (`trend`, `tp`)**:
   - Supertrend flips from Bearish (`-1`) to Bullish (`+1`) on bar $t$
   - $Close_t > EMA200_t$
   - $Supertrend\_Line_t > EMA200_t$
2. **Supertrend + Price > EMA200 Only (`supertrend_no_ema_trend`, `supertrend_no_ema_tp`)**:
   - Supertrend flips from Bearish (`-1`) to Bullish (`+1`) on bar $t$
   - $Close_t > EMA200_t$ (the Supertrend lower band is allowed to be below EMA200, capturing earlier reversals).
3. **Supertrend + EMA200 + ADX Threshold (`adx_trend`, `adx_tp`)**:
   - Standard entry + $ADX_t \ge 20$.
4. **Supertrend + EMA200 + ADX Rising (`adx_uptrend`, `adx_uptrend_tp`)**:
   - Standard entry + $ADX_t > ADX_{t-1}$.
5. **Supertrend / EMA200 Cross (`cross_trend`, `cross_tp`)**:
   - Triggers on either the Standard flip entry OR when Supertrend is already Bullish (`+1`) and the Supertrend Lower Band crosses above $EMA200_t$ while $Close_t > EMA200_t$.

### Exit Modes (2 Exit Types)
- **Trend Change Exit (`*_trend`, `adx_uptrend`)**:
  - Holds the trade until Supertrend flips from Bullish (`+1`) to Bearish (`-1`), exiting at that bar's close.
- **Swing TP/SL Exit (`*_tp`)**:
  - Stop-Loss ($SL$) is anchored at the recent $L$-bar Swing Low (default $L=5$): $SL = \min(Low_{t-L+1 \dots t})$.
  - Risk per share: $R = Entry - SL$.
  - Take-Profit ($TP$): $TP = Entry + RR \times R$ (default $RR = 2.0$).
  - Exits intrabar if $Low \le SL$ or $High \ge TP$.

### Dual Evaluation Metrics
Every signal records **both**:
1. **Strategy Exit Performance** (`strategy_return_pct`, `strategy_win`, `strategy_hold_days`, `exit_reason`) following the selected strategy's exact exit rules.
2. **Fixed Forward Holding Window Performance** (`forward_return_pct`, `mfe_pct`, `mae_pct`, `alpha_pct` over `hold_days`, default 60 trading days) for apples-to-apples statistical and factor comparisons.

