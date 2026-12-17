"""Supertrend Indicator computation, 10-strategy backtest engine (from Stock Market Analysis), and forward return tracker.

Excludes strategies related to the Weekly EMA / Weekly Supertrend filter per specification.
Supported strategy modes:
  1. 'trend'                   - Supertrend Flip + EMA200 (Trend Change Exit)
  2. 'tp'                      - Supertrend Flip + EMA200 (Swing TP/SL Exit)
  3. 'supertrend_no_ema_trend' - Supertrend Flip + Price > EMA200 Only (Trend Change Exit)
  4. 'supertrend_no_ema_tp'    - Supertrend Flip + Price > EMA200 Only (Swing TP/SL Exit)
  5. 'adx_trend'               - Supertrend + EMA200 + ADX >= Threshold (Trend Change Exit)
  6. 'adx_tp'                  - Supertrend + EMA200 + ADX >= Threshold (Swing TP/SL Exit)
  7. 'adx_uptrend'             - Supertrend + EMA200 + ADX Rising (Trend Change Exit)
  8. 'adx_uptrend_tp'          - Supertrend + EMA200 + ADX Rising (Swing TP/SL Exit)
  9. 'cross_trend'             - Supertrend / EMA200 Cross Entry (Trend Change Exit)
 10. 'cross_tp'                - Supertrend / EMA200 Cross Entry (Swing TP/SL Exit)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ADX_THRESHOLD,
    DEFAULT_ADX_TREND_LOOKBACK,
    DEFAULT_ATR_LENGTH,
    DEFAULT_EMA_LENGTH,
    DEFAULT_FACTOR,
    DEFAULT_FORWARD_DAYS,
    DEFAULT_INITIAL_BALANCE,
    DEFAULT_LEVERAGE,
    DEFAULT_MAX_TRADES,
    DEFAULT_SWING_LOOKBACK,
    DEFAULT_TP_MULTIPLIER,
    SUPERTREND_STRATEGIES,
)


@dataclass
class SupertrendSignalEvent:
    ticker: str
    strategy_mode: str
    entry_mode: str
    exit_mode: str
    side: str
    entry_reason: str
    signal_date: pd.Timestamp
    signal_bar_idx: int
    entry_bar_idx: int
    entry_price: float
    supertrend: float
    ema200: float
    adx: float
    swing_low: Optional[float]
    swing_high: Optional[float]
    tp_price: Optional[float]
    sl_price: Optional[float]
    exit_date: pd.Timestamp
    exit_bar_idx: int
    exit_price: float
    exit_reason: str
    target_outcome: str
    target_return: float
    target_days: int
    pnl: float
    asset_after: float
    returns: Dict[int, Optional[float]]
    mfe: Dict[int, Optional[float]]
    mae: Dict[int, Optional[float]]
    exit_dates: Dict[int, Optional[pd.Timestamp]]
    exit_prices: Dict[int, Optional[float]]
    benchmark_returns: Dict[int, Optional[float]]
    alpha_returns: Dict[int, Optional[float]]
    trade_count_in_wave: int = 1
    days_below_ema200_before_cross: int = 0


def _rma_array(values: np.ndarray, length: int) -> np.ndarray:
    """Wilder's Moving Average (RMA) matching Stock Market Analysis."""
    out = np.empty(len(values), dtype=float)
    if len(values) == 0:
        return out
    out[0] = values[0]
    alpha = 1.0 / float(length)
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def calculate_supertrend_core(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate Supertrend bands, direction (1 = Bullish, -1 = Bearish), and ATR using Wilder's RMA."""
    n = len(close)
    if n == 0:
        return np.array([]), np.array([], dtype=int), np.array([])

    prev_close = np.empty(n, dtype=float)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]

    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    atr = _rma_array(tr, atr_length)

    hl2 = (high + low) / 2.0
    upperband = hl2 + factor * atr
    lowerband = hl2 - factor * atr

    final_upper = np.full(n, np.nan, dtype=float)
    final_lower = np.full(n, np.nan, dtype=float)
    supertrend = np.full(n, np.nan, dtype=float)
    direction = np.full(n, -1, dtype=int)

    start = 0
    final_upper[start] = upperband[start]
    final_lower[start] = lowerband[start]
    supertrend[start] = final_upper[start]
    direction[start] = -1

    for i in range(start + 1, n):
        if np.isnan(upperband[i]) or np.isnan(lowerband[i]):
            continue

        prev_upper = final_upper[i - 1]
        prev_lower = final_lower[i - 1]
        prev_st = supertrend[i - 1]

        final_upper[i] = (
            upperband[i]
            if (upperband[i] < prev_upper or close[i - 1] > prev_upper)
            else prev_upper
        )
        final_lower[i] = (
            lowerband[i]
            if (lowerband[i] > prev_lower or close[i - 1] < prev_lower)
            else prev_lower
        )

        if prev_st == prev_upper:
            direction[i] = 1 if close[i] > final_upper[i] else -1
        else:
            direction[i] = -1 if close[i] < final_lower[i] else 1

        supertrend[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

    return supertrend, direction, atr


def calculate_adx_core(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    atr_length: int = DEFAULT_ATR_LENGTH,
) -> np.ndarray:
    """Calculate Wilder's ADX matching Stock Market Analysis."""
    n = len(close)
    if n == 0:
        return np.array([])

    prev_high = np.empty(n, dtype=float)
    prev_low = np.empty(n, dtype=float)
    prev_high[0] = high[0]
    prev_low[0] = low[0]
    prev_high[1:] = high[:-1]
    prev_low[1:] = low[:-1]

    up_move = high - prev_high
    down_move = prev_low - low
    up_move[0] = 0.0
    down_move[0] = 0.0

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    safe_atr = np.where(atr == 0, np.nan, atr)
    plus_di = 100.0 * (_rma_array(plus_dm, atr_length) / safe_atr)
    minus_di = 100.0 * (_rma_array(minus_dm, atr_length) / safe_atr)
    di_sum = plus_di + minus_di
    dx = 100.0 * (np.abs(plus_di - minus_di) / np.where(di_sum == 0, np.nan, di_sum))
    return _rma_array(np.nan_to_num(dx, nan=0.0), atr_length)


def calculate_supertrend_indicators(
    df: pd.DataFrame,
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
    ema_length: int = DEFAULT_EMA_LENGTH,
    swing_lookback: int = DEFAULT_SWING_LOOKBACK,
) -> pd.DataFrame:
    """Calculate Supertrend, EMA200, ADX, and Swing High/Low columns on a normalized OHLCV DataFrame."""
    data = df.copy()
    close_s = data["close"].astype(float)
    high_s = data["high"].astype(float) if "high" in data.columns else close_s
    low_s = data["low"].astype(float) if "low" in data.columns else close_s

    data["ema200"] = close_s.ewm(span=ema_length, adjust=False).mean()

    st_arr, dir_arr, atr_arr = calculate_supertrend_core(
        high_s.to_numpy(dtype=float),
        low_s.to_numpy(dtype=float),
        close_s.to_numpy(dtype=float),
        atr_length=atr_length,
        factor=factor,
    )
    data["supertrend"] = st_arr
    data["direction"] = dir_arr
    data["atr"] = atr_arr
    data["adx"] = calculate_adx_core(
        high_s.to_numpy(dtype=float),
        low_s.to_numpy(dtype=float),
        close_s.to_numpy(dtype=float),
        atr_arr,
        atr_length=atr_length,
    )
    data["swing_low"] = low_s.shift(1).rolling(swing_lookback).min()
    data["swing_high"] = high_s.shift(1).rolling(swing_lookback).max()
    return data


def resolve_supertrend_mode(strategy_mode: str) -> Dict[str, Any]:
    """Resolve strategy mode key into entry_mode and exit_mode (excluding weekly EMA filter strategies)."""
    mode = str(strategy_mode or "trend").strip().lower()
    if mode not in SUPERTREND_STRATEGIES:
        mode = "trend"
    meta = SUPERTREND_STRATEGIES[mode]
    return {
        "mode": mode,
        "entry_mode": meta["entry_mode"],
        "exit_mode": meta["exit_mode"],
        "name": meta["name"],
        "short_name": meta["short_name"],
        "default_min_wave_gain_pct": float(meta.get("default_min_wave_gain_pct", 0.0)),
    }


def detect_supertrend_signals(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    strategy_mode: str = "trend",
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
    ema_length: int = DEFAULT_EMA_LENGTH,
    swing_lookback: int = DEFAULT_SWING_LOOKBACK,
    tp_multiplier: float = DEFAULT_TP_MULTIPLIER,
    max_trades: int = DEFAULT_MAX_TRADES,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    adx_trend_lookback: int = DEFAULT_ADX_TREND_LOOKBACK,
    long_only: bool = True,
    trade_count_logic: str = "legacy",
    initial_balance: float = DEFAULT_INITIAL_BALANCE,
    leverage: float = DEFAULT_LEVERAGE,
    benchmark_df: Optional[pd.DataFrame] = None,
    forward_days: List[int] = DEFAULT_FORWARD_DAYS,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    short_tp_multiplier: Optional[float] = None,
    short_max_trades: Optional[int] = None,
    min_wave_gain_pct: Optional[float] = None,
    skip_wave_gain_max_days_below: int = 0,
) -> List[SupertrendSignalEvent]:
    """Execute the exact Supertrend strategy rules from Stock Market Analysis and return signal/trade events."""
    eff_short_tp_multiplier = float(short_tp_multiplier) if short_tp_multiplier is not None else float(tp_multiplier)
    eff_short_max_trades = int(short_max_trades) if short_max_trades is not None else int(max_trades)
    min_rows = max(ema_length, swing_lookback, atr_length) + 5
    if df is None or df.empty:
        return []

    work_df = df
    if end_date:
        end_ts = pd.to_datetime(end_date)
        work_df = work_df[pd.to_datetime(work_df["date"]) <= end_ts].reset_index(drop=True)

    if work_df.empty or len(work_df) < min_rows:
        return []

    mode_cfg = resolve_supertrend_mode(strategy_mode)
    entry_mode = mode_cfg["entry_mode"]
    exit_mode = mode_cfg["exit_mode"]
    eff_min_wave_gain_pct = (
        float(min_wave_gain_pct)
        if min_wave_gain_pct is not None
        else float(mode_cfg.get("default_min_wave_gain_pct", 0.0))
    )
    eff_skip_max_days = max(0, int(skip_wave_gain_max_days_below or 0))

    req_logic = str(trade_count_logic or "legacy").strip().lower()
    if req_logic not in {"legacy", "reset_on_ema_cross"}:
        req_logic = "legacy"
    effective_trade_count_logic = req_logic if entry_mode != "cross" else "legacy"

    data = calculate_supertrend_indicators(
        work_df,
        atr_length=atr_length,
        factor=factor,
        ema_length=ema_length,
        swing_lookback=swing_lookback,
    )
    n = len(data)

    close_vals = data["close"].to_numpy(dtype=float)
    open_vals = data["open"].to_numpy(dtype=float) if "open" in data.columns else close_vals
    high_vals = data["high"].to_numpy(dtype=float) if "high" in data.columns else close_vals
    low_vals = data["low"].to_numpy(dtype=float) if "low" in data.columns else close_vals
    ema_vals = data["ema200"].to_numpy(dtype=float)
    supertrend_vals = data["supertrend"].to_numpy(dtype=float)
    direction = data["direction"].to_numpy(dtype=int)
    adx_vals = data["adx"].to_numpy(dtype=float)
    swing_low = data["swing_low"].to_numpy(dtype=float)
    swing_high = data["swing_high"].to_numpy(dtype=float)
    dates = pd.to_datetime(data["date"]).to_numpy()

    # Build benchmark lookup by date if provided
    bm_lookup: Dict[str, float] = {}
    if benchmark_df is not None and not benchmark_df.empty:
        bm_dates = pd.to_datetime(benchmark_df["date"]).dt.strftime("%Y-%m-%d").values
        bm_closes = benchmark_df["close"].values
        for d_str, c_val in zip(bm_dates, bm_closes):
            bm_lookup[d_str] = float(c_val)

    prev_close = np.roll(close_vals, 1)
    prev_close[0] = close_vals[0]
    prev_ema = np.roll(ema_vals, 1)
    prev_ema[0] = ema_vals[0]
    crossed_above = (close_vals > ema_vals) & (prev_close <= prev_ema)
    crossed_below = (close_vals < ema_vals) & (prev_close >= prev_ema)
    crossed_above[0] = False
    crossed_below[0] = False
    ema_breakthru = crossed_above | crossed_below

    # Track consecutive trading days spent below EMA200 immediately before each bullish EMA200 crossover
    days_below_ema200_before_cross_arr = np.zeros(n, dtype=int)
    _consec_below_ema = 0
    _last_cross_days_below = 0
    for _j in range(n):
        if crossed_above[_j]:
            _last_cross_days_below = _consec_below_ema
            _consec_below_ema = 0
        elif pd.notna(close_vals[_j]) and pd.notna(ema_vals[_j]) and close_vals[_j] <= ema_vals[_j]:
            _consec_below_ema += 1
        else:
            _consec_below_ema = 0
        days_below_ema200_before_cross_arr[_j] = _last_cross_days_below

    prev_supertrend = np.roll(supertrend_vals, 1)
    prev_supertrend[0] = supertrend_vals[0]
    supertrend_crossed_above_ema = (supertrend_vals > ema_vals) & (prev_supertrend <= prev_ema)
    supertrend_crossed_below_ema = (supertrend_vals < ema_vals) & (prev_supertrend >= prev_ema)
    supertrend_crossed_above_ema[0] = False
    supertrend_crossed_below_ema[0] = False

    prev_direction = np.roll(direction, 1)
    prev_direction[0] = direction[0]
    stable_direction = direction == prev_direction
    trend_changed = direction != prev_direction
    trend_changed[0] = False
    prev_trend_changed = np.roll(trend_changed, 1)
    prev_trend_changed[0] = False
    recent_trend_change = trend_changed | prev_trend_changed
    valid_cross_bar = stable_direction & (~recent_trend_change)

    supertrend_crossed_above_ema &= valid_cross_bar & (direction == 1) & (close_vals > ema_vals)
    supertrend_crossed_below_ema &= valid_cross_bar & (direction == -1) & (close_vals < ema_vals)
    supertrend_ema_cross = supertrend_crossed_above_ema | supertrend_crossed_below_ema

    # Warm-up start index
    trade_start_index = ema_length
    if entry_mode in {"adx_anytime", "adx_uptrend"}:
        start_idx = max(trade_start_index + swing_lookback, 1)
    else:
        start_idx = max(swing_lookback + 1, atr_length + 1, trade_start_index, 1)
    if entry_mode == "adx_uptrend":
        start_idx = max(start_idx, trade_start_index + adx_trend_lookback)

    if start_date:
        start_dt_np = pd.to_datetime(start_date).to_datetime64()
        date_idx = int(np.searchsorted(dates, start_dt_np, side="left"))
        if date_idx >= n:
            return []
        start_idx = max(start_idx, date_idx)

    position = 0
    entry_price = 0.0
    qty = 0.0
    equity = float(initial_balance)
    trade_equity = equity
    current_trade: Optional[Dict] = None
    completed_trades: List[Dict] = []
    pending_entry: Optional[Dict] = None
    trade_count = 0
    awaiting_cross_entry = (entry_mode == "cross")
    cross_line_trade_taken = False
    flip_line_trade_taken = False

    required_cross_side = None
    if entry_mode == "cross":
        ref_idx = max(start_idx - 1, 0)
        if pd.notna(supertrend_vals[ref_idx]) and pd.notna(ema_vals[ref_idx]):
            if supertrend_vals[ref_idx] < ema_vals[ref_idx]:
                required_cross_side = "long"
            elif supertrend_vals[ref_idx] > ema_vals[ref_idx]:
                required_cross_side = "short"
            else:
                awaiting_cross_entry = False
        else:
            awaiting_cross_entry = False

    # Initialize post-EMA200 cross wave gain tracker (for eff_min_wave_gain_pct > 0, e.g. +30% wave ignition rule)
    wave_cross_price = float(close_vals[max(start_idx - 1, 0)])
    wave_max_gain_pct = 0.0
    wave_unlocked = (eff_min_wave_gain_pct <= 0.0)
    prior_bull_wave_unlocked = False
    if eff_min_wave_gain_pct > 0.0 and start_idx > 1:
        _w_start = max(ema_length, 1)
        if _w_start < start_idx and close_vals[_w_start - 1] > 0:
            wave_cross_price = float(close_vals[_w_start - 1])
        for _j in range(_w_start, start_idx):
            _cj = close_vals[_j]
            _bhj = high_vals[_j]
            _blj = low_vals[_j]
            _e2j = ema_vals[_j]
            if crossed_below[_j] and pd.notna(_cj) and _cj > 0:
                prior_bull_wave_unlocked = wave_unlocked
                wave_cross_price = float(_cj)
                wave_max_gain_pct = 0.0
                wave_unlocked = False
            elif crossed_above[_j] and pd.notna(_cj) and _cj > 0:
                wave_cross_price = float(_cj)
                wave_max_gain_pct = 0.0
                wave_unlocked = (
                    eff_skip_max_days > 0
                    and prior_bull_wave_unlocked
                    and int(days_below_ema200_before_cross_arr[_j]) <= eff_skip_max_days
                )
            elif wave_cross_price > 0 and pd.notna(_e2j) and pd.notna(_cj):
                if _cj >= _e2j:
                    _g = ((max(float(_cj), float(_bhj)) - wave_cross_price) / wave_cross_price) * 100.0
                else:
                    _g = ((wave_cross_price - min(float(_cj), float(_blj))) / wave_cross_price) * 100.0
                if _g > wave_max_gain_pct:
                    wave_max_gain_pct = _g
                if wave_max_gain_pct >= eff_min_wave_gain_pct:
                    wave_unlocked = True

    for i in range(start_idx, n):
        c = close_vals[i]
        o = open_vals[i]
        bh = high_vals[i]
        bl = low_vals[i]
        e2 = ema_vals[i]
        st = supertrend_vals[i]
        d_cur = direction[i]
        d_prev = direction[i - 1]
        adx_cur = adx_vals[i]

        just_turned_green = (d_cur == 1) and (d_prev == -1)
        just_turned_red = (d_cur == -1) and (d_prev == 1)

        if entry_mode == "flip" and (just_turned_green or just_turned_red):
            flip_line_trade_taken = False
        if entry_mode == "cross" and (just_turned_green or just_turned_red):
            cross_line_trade_taken = False

        # Reset post-EMA200 wave gain tracker whenever price crosses EMA200
        if crossed_below[i] and pd.notna(c) and c > 0:
            prior_bull_wave_unlocked = wave_unlocked
            wave_cross_price = float(c)
            wave_max_gain_pct = 0.0
            wave_unlocked = (eff_min_wave_gain_pct <= 0.0)
        elif crossed_above[i] and pd.notna(c) and c > 0:
            wave_cross_price = float(c)
            wave_max_gain_pct = 0.0
            if eff_min_wave_gain_pct <= 0.0:
                wave_unlocked = True
            elif (
                eff_skip_max_days > 0
                and prior_bull_wave_unlocked
                and int(days_below_ema200_before_cross_arr[i]) <= eff_skip_max_days
            ):
                # Short dip below EMA200 (<= eff_skip_max_days) AFTER an already-confirmed +30% wave: stay unlocked!
                wave_unlocked = True
            else:
                wave_unlocked = False
        elif eff_min_wave_gain_pct > 0.0 and wave_cross_price > 0 and pd.notna(e2):
            if c >= e2:
                cur_gain = ((max(float(c), float(bh)) - wave_cross_price) / wave_cross_price) * 100.0
            else:
                cur_gain = ((wave_cross_price - min(float(c), float(bl))) / wave_cross_price) * 100.0
            if cur_gain > wave_max_gain_pct:
                wave_max_gain_pct = cur_gain
            if wave_max_gain_pct >= eff_min_wave_gain_pct:
                wave_unlocked = True

        reset_breakthru = supertrend_ema_cross[i] if entry_mode == "cross" else ema_breakthru[i]
        can_reset_trade_window = (position == 0 and pending_entry is None)
        can_reset_on_cross = (effective_trade_count_logic == "reset_on_ema_cross" and entry_mode != "cross")
        if reset_breakthru and (can_reset_trade_window or can_reset_on_cross):
            trade_count = 0
            if can_reset_trade_window:
                pending_entry = None
                awaiting_cross_entry = (entry_mode == "cross")
                if entry_mode == "cross":
                    if supertrend_crossed_above_ema[i]:
                        required_cross_side = "long"
                    elif supertrend_crossed_below_ema[i]:
                        required_cross_side = "short"

        if entry_mode == "cross" and pending_entry is not None:
            if pending_entry.get("is_cross_entry") and (just_turned_green or just_turned_red):
                pending_entry = None
            elif pending_entry["side"] == "long" and (d_cur != 1 or pd.isna(e2) or pd.isna(st) or o <= e2 or c <= e2 or st <= e2):
                pending_entry = None
            elif pending_entry["side"] == "short" and (d_cur != -1 or pd.isna(e2) or pd.isna(st) or o >= e2 or c >= e2 or st >= e2):
                pending_entry = None

        # Fill pending entry on current bar open
        if pending_entry is not None and position == 0:
            sig_i = pending_entry["signal_bar"]
            trade_equity = equity
            fill_price = float(o)
            fill_qty = max((equity * leverage) / fill_price, 0.0) if fill_price > 0 else 0.0

            if fill_qty > 0:
                if pending_entry["side"] == "long":
                    risk = fill_price - swing_low[sig_i]
                    if exit_mode == "trend" or (pd.notna(risk) and risk > 0):
                        position = 1
                        entry_price = fill_price
                        qty = fill_qty
                        tp_price = fill_price + (tp_multiplier * risk) if exit_mode == "tp" else None
                        sl_price = float(swing_low[sig_i]) if exit_mode == "tp" else None
                        current_trade = {
                            "signal_bar_idx": sig_i,
                            "entry_bar_idx": i,
                            "entry_date": pd.Timestamp(dates[i]),
                            "entry_reason": "cross_entry" if pending_entry.get("is_cross_entry") else (
                                "flip_no_ema_entry" if entry_mode == "flip_no_ema" else "supertrend_flip_entry"
                            ),
                            "entry_price": entry_price,
                            "side": "long",
                            "qty": qty,
                            "tp": tp_price,
                            "sl": sl_price,
                            "supertrend": float(supertrend_vals[i]) if pd.notna(supertrend_vals[i]) else 0.0,
                            "ema200": float(ema_vals[i]) if pd.notna(ema_vals[i]) else 0.0,
                            "adx": float(adx_vals[i]) if pd.notna(adx_vals[i]) else 0.0,
                            "swing_low": float(swing_low[sig_i]) if pd.notna(swing_low[sig_i]) else None,
                            "swing_high": float(swing_high[sig_i]) if pd.notna(swing_high[sig_i]) else None,
                        }
                        if pending_entry.get("count_toward_max", True):
                            trade_count += 1
                            current_trade["trade_count_in_wave"] = int(trade_count)
                        else:
                            current_trade["trade_count_in_wave"] = 0
                        if pending_entry.get("is_cross_entry"):
                            awaiting_cross_entry = False
                        if entry_mode == "cross":
                            cross_line_trade_taken = True
                else:
                    risk = swing_high[sig_i] - fill_price
                    if exit_mode == "trend" or (pd.notna(risk) and risk > 0):
                        position = -1
                        entry_price = fill_price
                        qty = fill_qty
                        tp_price = fill_price - (eff_short_tp_multiplier * risk) if exit_mode == "tp" else None
                        sl_price = float(swing_high[sig_i]) if exit_mode == "tp" else None
                        current_trade = {
                            "signal_bar_idx": sig_i,
                            "entry_bar_idx": i,
                            "entry_date": pd.Timestamp(dates[i]),
                            "entry_reason": "cross_entry_short" if pending_entry.get("is_cross_entry") else (
                                "flip_no_ema_short" if entry_mode == "flip_no_ema" else "supertrend_flip_short"
                            ),
                            "entry_price": entry_price,
                            "side": "short",
                            "qty": qty,
                            "tp": tp_price,
                            "sl": sl_price,
                            "supertrend": float(supertrend_vals[i]) if pd.notna(supertrend_vals[i]) else 0.0,
                            "ema200": float(ema_vals[i]) if pd.notna(ema_vals[i]) else 0.0,
                            "adx": float(adx_vals[i]) if pd.notna(adx_vals[i]) else 0.0,
                            "swing_low": float(swing_low[sig_i]) if pd.notna(swing_low[sig_i]) else None,
                            "swing_high": float(swing_high[sig_i]) if pd.notna(swing_high[sig_i]) else None,
                        }
                        if pending_entry.get("count_toward_max", True):
                            trade_count += 1
                            current_trade["trade_count_in_wave"] = int(trade_count)
                        else:
                            current_trade["trade_count_in_wave"] = 0
                        if pending_entry.get("is_cross_entry"):
                            awaiting_cross_entry = False
                        if entry_mode == "cross":
                            cross_line_trade_taken = True
            pending_entry = None

        # Check exits for active position
        if position == 1 and current_trade is not None:
            sl_hit = (
                exit_mode == "tp"
                and current_trade.get("sl") is not None
                and bl <= float(current_trade["sl"])
            )
            tp_hit = (
                exit_mode == "tp"
                and current_trade.get("tp") is not None
                and bh >= float(current_trade["tp"])
            )
            if sl_hit:
                exit_price = float(current_trade["sl"])
                pnl = (exit_price - entry_price) * qty
                equity += pnl
                ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
                current_trade.update({
                    "exit_bar_idx": i,
                    "exit_date": pd.Timestamp(dates[i]),
                    "exit_price": exit_price,
                    "exit_reason": "SL",
                    "target_outcome": "Stop Loss",
                    "pnl": pnl,
                    "return": ret_pct,
                    "asset_after": equity,
                })
                completed_trades.append(current_trade)
                position = 0
                current_trade = None
            elif tp_hit:
                exit_price = float(current_trade["tp"])
                pnl = (exit_price - entry_price) * qty
                equity += pnl
                ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
                current_trade.update({
                    "exit_bar_idx": i,
                    "exit_date": pd.Timestamp(dates[i]),
                    "exit_price": exit_price,
                    "exit_reason": "TP",
                    "target_outcome": "Target Hit",
                    "pnl": pnl,
                    "return": ret_pct,
                    "asset_after": equity,
                })
                completed_trades.append(current_trade)
                position = 0
                current_trade = None
            elif exit_mode == "trend" and just_turned_red:
                exit_price = float(c)
                pnl = (exit_price - entry_price) * qty
                equity += pnl
                ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
                current_trade.update({
                    "exit_bar_idx": i,
                    "exit_date": pd.Timestamp(dates[i]),
                    "exit_price": exit_price,
                    "exit_reason": "Trend Change",
                    "target_outcome": "Supertrend Win" if ret_pct > 0 else "Supertrend Loss",
                    "pnl": pnl,
                    "return": ret_pct,
                    "asset_after": equity,
                })
                completed_trades.append(current_trade)
                position = 0
                current_trade = None

        elif position == -1 and current_trade is not None:
            sl_hit = (
                exit_mode == "tp"
                and current_trade.get("sl") is not None
                and bh >= float(current_trade["sl"])
            )
            tp_hit = (
                exit_mode == "tp"
                and current_trade.get("tp") is not None
                and bl <= float(current_trade["tp"])
            )
            if sl_hit:
                exit_price = float(current_trade["sl"])
                pnl = (entry_price - exit_price) * qty
                equity += pnl
                ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
                current_trade.update({
                    "exit_bar_idx": i,
                    "exit_date": pd.Timestamp(dates[i]),
                    "exit_price": exit_price,
                    "exit_reason": "SL",
                    "target_outcome": "Stop Loss",
                    "pnl": pnl,
                    "return": ret_pct,
                    "asset_after": equity,
                })
                completed_trades.append(current_trade)
                position = 0
                current_trade = None
            elif tp_hit:
                exit_price = float(current_trade["tp"])
                pnl = (entry_price - exit_price) * qty
                equity += pnl
                ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
                current_trade.update({
                    "exit_bar_idx": i,
                    "exit_date": pd.Timestamp(dates[i]),
                    "exit_price": exit_price,
                    "exit_reason": "TP",
                    "target_outcome": "Target Hit",
                    "pnl": pnl,
                    "return": ret_pct,
                    "asset_after": equity,
                })
                completed_trades.append(current_trade)
                position = 0
                current_trade = None
            elif exit_mode == "trend" and just_turned_green:
                exit_price = float(c)
                pnl = (entry_price - exit_price) * qty
                equity += pnl
                ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
                current_trade.update({
                    "exit_bar_idx": i,
                    "exit_date": pd.Timestamp(dates[i]),
                    "exit_price": exit_price,
                    "exit_reason": "Trend Change",
                    "target_outcome": "Supertrend Win" if ret_pct > 0 else "Supertrend Loss",
                    "pnl": pnl,
                    "return": ret_pct,
                    "asset_after": equity,
                })
                completed_trades.append(current_trade)
                position = 0
                current_trade = None

        # Evaluate new entry conditions
        base_ok = (
            position == 0
            and pending_entry is None
            and wave_unlocked
            and (exit_mode == "trend" or not np.isnan(swing_low[i]))
            and (exit_mode == "trend" or not np.isnan(swing_high[i]))
        )
        limited_long_base_ok = base_ok and (trade_count < max_trades)
        limited_short_base_ok = base_ok and (trade_count < eff_short_max_trades)

        if entry_mode == "cross":
            cross_long_cond = (
                not cross_line_trade_taken
                and supertrend_crossed_above_ema[i]
                and not just_turned_green
                and not just_turned_red
                and d_cur == 1
                and c > e2
                and o > e2
                and pd.notna(st)
                and pd.notna(e2)
                and st > e2
                and (exit_mode == "trend" or (o - swing_low[i]) > 0)
                and base_ok
            )
            cross_short_cond = (
                not cross_line_trade_taken
                and not long_only
                and supertrend_crossed_below_ema[i]
                and not just_turned_green
                and not just_turned_red
                and d_cur == -1
                and c < e2
                and o < e2
                and pd.notna(st)
                and pd.notna(e2)
                and st < e2
                and (exit_mode == "trend" or (swing_high[i] - o) > 0)
                and base_ok
            )
            trend_long_cond = (
                not cross_line_trade_taken
                and not awaiting_cross_entry
                and required_cross_side == "long"
                and d_cur == 1
                and c > e2
                and o > e2
                and pd.notna(st)
                and pd.notna(e2)
                and st > e2
                and (exit_mode == "trend" or (c - swing_low[i]) > 0)
                and limited_long_base_ok
            )
            trend_short_cond = (
                not cross_line_trade_taken
                and not long_only
                and not awaiting_cross_entry
                and required_cross_side == "short"
                and d_cur == -1
                and c < e2
                and o < e2
                and pd.notna(st)
                and pd.notna(e2)
                and st < e2
                and (exit_mode == "trend" or (swing_high[i] - c) > 0)
                and limited_short_base_ok
            )

            if cross_long_cond:
                pending_entry = {
                    "side": "long",
                    "signal_bar": i,
                    "count_toward_max": False,
                    "is_cross_entry": True,
                }
            elif cross_short_cond:
                pending_entry = {
                    "side": "short",
                    "signal_bar": i,
                    "count_toward_max": False,
                    "is_cross_entry": True,
                }
            elif trend_long_cond:
                pending_entry = {
                    "side": "long",
                    "signal_bar": i,
                    "count_toward_max": True,
                    "is_cross_entry": False,
                }
            elif trend_short_cond:
                pending_entry = {
                    "side": "short",
                    "signal_bar": i,
                    "count_toward_max": True,
                    "is_cross_entry": False,
                }

        elif entry_mode in {"adx_anytime", "adx_uptrend"}:
            adx_uptrend_ok = (
                entry_mode != "adx_uptrend"
                or (
                    i >= adx_trend_lookback
                    and pd.notna(adx_cur)
                    and pd.notna(adx_vals[i - adx_trend_lookback])
                    and (adx_cur - adx_vals[i - adx_trend_lookback]) > 0
                )
            )
            supertrend_above_ema = pd.notna(st) and pd.notna(e2) and (st > e2)
            supertrend_below_ema = pd.notna(st) and pd.notna(e2) and (st < e2)

            long_cond = (
                d_cur == 1
                and c > e2
                and supertrend_above_ema
                and adx_cur >= adx_threshold
                and adx_uptrend_ok
                and limited_long_base_ok
            )
            short_cond = (
                d_cur == -1
                and c < e2
                and supertrend_below_ema
                and adx_cur >= adx_threshold
                and adx_uptrend_ok
                and limited_short_base_ok
            )

            if long_cond:
                trade_equity = equity
                entry_price = float(c)
                risk = entry_price - swing_low[i]
                qty = max((equity * leverage) / entry_price, 0.0) if entry_price > 0 else 0.0
                can_enter = exit_mode == "trend" or (pd.notna(risk) and risk > 0)
                if qty > 0 and can_enter:
                    position = 1
                    tp_price = entry_price + (tp_multiplier * risk) if exit_mode == "tp" else None
                    sl_price = float(swing_low[i]) if exit_mode == "tp" else None
                    current_trade = {
                        "signal_bar_idx": i,
                        "entry_bar_idx": i,
                        "entry_date": pd.Timestamp(dates[i]),
                        "entry_reason": (
                            "daily_supertrend_ema_adx_uptrend"
                            if entry_mode == "adx_uptrend"
                            else "daily_supertrend_ema_adx"
                        ),
                        "entry_price": entry_price,
                        "side": "long",
                        "qty": qty,
                        "tp": tp_price,
                        "sl": sl_price,
                        "supertrend": float(st) if pd.notna(st) else 0.0,
                        "ema200": float(e2) if pd.notna(e2) else 0.0,
                        "adx": float(adx_cur) if pd.notna(adx_cur) else 0.0,
                        "swing_low": float(swing_low[i]) if pd.notna(swing_low[i]) else None,
                        "swing_high": float(swing_high[i]) if pd.notna(swing_high[i]) else None,
                    }
                    trade_count += 1
                    current_trade["trade_count_in_wave"] = int(trade_count)
            elif short_cond and not long_only:
                trade_equity = equity
                entry_price = float(c)
                risk = swing_high[i] - entry_price
                qty = max((equity * leverage) / entry_price, 0.0) if entry_price > 0 else 0.0
                can_enter = exit_mode == "trend" or (pd.notna(risk) and risk > 0)
                if qty > 0 and can_enter:
                    position = -1
                    tp_price = entry_price - (eff_short_tp_multiplier * risk) if exit_mode == "tp" else None
                    sl_price = float(swing_high[i]) if exit_mode == "tp" else None
                    current_trade = {
                        "signal_bar_idx": i,
                        "entry_bar_idx": i,
                        "entry_date": pd.Timestamp(dates[i]),
                        "entry_reason": (
                            "daily_supertrend_ema_adx_uptrend_short"
                            if entry_mode == "adx_uptrend"
                            else "daily_supertrend_ema_adx_short"
                        ),
                        "entry_price": entry_price,
                        "side": "short",
                        "qty": qty,
                        "tp": tp_price,
                        "sl": sl_price,
                        "supertrend": float(st) if pd.notna(st) else 0.0,
                        "ema200": float(e2) if pd.notna(e2) else 0.0,
                        "adx": float(adx_cur) if pd.notna(adx_cur) else 0.0,
                        "swing_low": float(swing_low[i]) if pd.notna(swing_low[i]) else None,
                        "swing_high": float(swing_high[i]) if pd.notna(swing_high[i]) else None,
                    }
                    trade_count += 1
                    current_trade["trade_count_in_wave"] = int(trade_count)

        elif entry_mode == "flip_no_ema":
            long_cond = (
                just_turned_green
                and c > e2
                and o > e2
                and pd.notna(st)
                and pd.notna(e2)
                and (exit_mode == "trend" or (c - swing_low[i]) > 0)
                and limited_long_base_ok
            )
            short_cond = (
                just_turned_red
                and c < e2
                and o < e2
                and pd.notna(st)
                and pd.notna(e2)
                and (exit_mode == "trend" or (swing_high[i] - c) > 0)
                and limited_short_base_ok
            )
            if long_cond:
                pending_entry = {"side": "long", "signal_bar": i, "count_toward_max": True}
            elif short_cond and not long_only:
                pending_entry = {"side": "short", "signal_bar": i, "count_toward_max": True}

        else:
            # Default 'flip' mode: Supertrend Flip + EMA200 (price and supertrend on same side of EMA200)
            long_cond = (
                not flip_line_trade_taken
                and just_turned_green
                and c > e2
                and o > e2
                and pd.notna(st)
                and pd.notna(e2)
                and st > e2
                and (exit_mode == "trend" or (c - swing_low[i]) > 0)
                and limited_long_base_ok
            )
            short_cond = (
                not flip_line_trade_taken
                and just_turned_red
                and c < e2
                and o < e2
                and pd.notna(st)
                and pd.notna(e2)
                and st < e2
                and (exit_mode == "trend" or (swing_high[i] - c) > 0)
                and limited_short_base_ok
            )
            if long_cond:
                pending_entry = {"side": "long", "signal_bar": i, "count_toward_max": True}
            elif short_cond and not long_only:
                pending_entry = {"side": "short", "signal_bar": i, "count_toward_max": True}
            if entry_mode == "flip" and pending_entry is not None:
                flip_line_trade_taken = True

    # Close any open position at end of data
    if position != 0 and current_trade is not None and current_trade.get("exit_date") is None:
        exit_price = float(close_vals[-1])
        if position == 1:
            pnl = (exit_price - entry_price) * qty
        else:
            pnl = (entry_price - exit_price) * qty
        ret_pct = (pnl / trade_equity) * 100.0 if trade_equity else 0.0
        equity += pnl
        current_trade.update({
            "exit_bar_idx": n - 1,
            "exit_date": pd.Timestamp(dates[-1]),
            "exit_price": exit_price,
            "exit_reason": "End of Data",
            "target_outcome": "Timeout",
            "pnl": pnl,
            "return": ret_pct,
            "asset_after": equity,
        })
        completed_trades.append(current_trade)

    # Convert completed trades into SupertrendSignalEvent objects with forward X-day metrics
    events: List[SupertrendSignalEvent] = []
    for tr in completed_trades:
        e_idx = int(tr["entry_bar_idx"])
        x_idx = int(tr["exit_bar_idx"])
        ep = float(tr["entry_price"])
        side = tr["side"]
        sig_date = pd.Timestamp(tr["entry_date"])
        sig_date_str = sig_date.strftime("%Y-%m-%d")

        fwd_returns: Dict[int, Optional[float]] = {}
        fwd_mfe: Dict[int, Optional[float]] = {}
        fwd_mae: Dict[int, Optional[float]] = {}
        exit_dates_map: Dict[int, Optional[pd.Timestamp]] = {}
        exit_prices_map: Dict[int, Optional[float]] = {}
        bm_returns: Dict[int, Optional[float]] = {}
        alpha_returns: Dict[int, Optional[float]] = {}

        for days in forward_days:
            f_idx = e_idx + days
            if f_idx < n and ep > 0:
                f_price = float(close_vals[f_idx])
                f_date = pd.Timestamp(dates[f_idx])
                if side == "long":
                    ret_d = ((f_price - ep) / ep) * 100.0
                    window_highs = high_vals[e_idx : f_idx + 1]
                    window_lows = low_vals[e_idx : f_idx + 1]
                    mfe_val = ((np.max(window_highs) - ep) / ep) * 100.0
                    mae_val = ((np.min(window_lows) - ep) / ep) * 100.0
                else:
                    ret_d = ((ep - f_price) / ep) * 100.0
                    window_highs = high_vals[e_idx : f_idx + 1]
                    window_lows = low_vals[e_idx : f_idx + 1]
                    mfe_val = ((ep - np.min(window_lows)) / ep) * 100.0
                    mae_val = ((ep - np.max(window_highs)) / ep) * 100.0

                fwd_returns[days] = round(ret_d, 2)
                fwd_mfe[days] = round(mfe_val, 2)
                fwd_mae[days] = round(mae_val, 2)
                exit_dates_map[days] = f_date
                exit_prices_map[days] = round(f_price, 2)

                f_date_str = f_date.strftime("%Y-%m-%d")
                if sig_date_str in bm_lookup and f_date_str in bm_lookup:
                    bm_entry = bm_lookup[sig_date_str]
                    bm_exit = bm_lookup[f_date_str]
                    bm_ret = ((bm_exit - bm_entry) / bm_entry) * 100.0
                    bm_returns[days] = round(bm_ret, 2)
                    alpha_returns[days] = round(ret_d - bm_ret, 2)
                else:
                    bm_returns[days] = None
                    alpha_returns[days] = None
            else:
                fwd_returns[days] = None
                fwd_mfe[days] = None
                fwd_mae[days] = None
                exit_dates_map[days] = None
                exit_prices_map[days] = None
                bm_returns[days] = None
                alpha_returns[days] = None

        held_days = max(1, x_idx - e_idx)
        events.append(
            SupertrendSignalEvent(
                ticker=ticker,
                strategy_mode=mode_cfg["mode"],
                entry_mode=entry_mode,
                exit_mode=exit_mode,
                side=side,
                entry_reason=tr.get("entry_reason", ""),
                signal_date=sig_date,
                signal_bar_idx=int(tr["signal_bar_idx"]),
                entry_bar_idx=e_idx,
                entry_price=round(ep, 2),
                supertrend=round(float(tr["supertrend"]), 2),
                ema200=round(float(tr["ema200"]), 2),
                adx=round(float(tr["adx"]), 2),
                swing_low=round(float(tr["swing_low"]), 2) if tr.get("swing_low") is not None else None,
                swing_high=round(float(tr["swing_high"]), 2) if tr.get("swing_high") is not None else None,
                tp_price=round(float(tr["tp"]), 2) if tr.get("tp") is not None else None,
                sl_price=round(float(tr["sl"]), 2) if tr.get("sl") is not None else None,
                exit_date=pd.Timestamp(tr["exit_date"]),
                exit_bar_idx=x_idx,
                exit_price=round(float(tr["exit_price"]), 2),
                exit_reason=str(tr["exit_reason"]),
                target_outcome=str(tr["target_outcome"]),
                target_return=round(float(tr["return"]), 2),
                target_days=held_days,
                pnl=round(float(tr["pnl"]), 2),
                asset_after=round(float(tr["asset_after"]), 2),
                returns=fwd_returns,
                mfe=fwd_mfe,
                mae=fwd_mae,
                exit_dates=exit_dates_map,
                exit_prices=exit_prices_map,
                benchmark_returns=bm_returns,
                alpha_returns=alpha_returns,
                trade_count_in_wave=int(tr.get("trade_count_in_wave", 1)),
                days_below_ema200_before_cross=int(days_below_ema200_before_cross_arr[int(tr["signal_bar_idx"])]),
            )
        )

    return events


def signals_to_dataframe(
    events: List[SupertrendSignalEvent],
    forward_days: List[int] = DEFAULT_FORWARD_DAYS,
) -> pd.DataFrame:
    """Flatten list of SupertrendSignalEvent into a tabular pandas DataFrame compatible with Vegas analysis pages."""
    if not events:
        return pd.DataFrame()

    rows = []
    for ev in events:
        row: Dict[str, Union[str, float, int, bool, None]] = {
            "ticker": ev.ticker,
            "strategy_mode": ev.strategy_mode,
            "entry_mode": ev.entry_mode,
            "exit_mode": ev.exit_mode,
            "side": ev.side,
            "entry_reason": ev.entry_reason,
            "trade_count_in_wave": ev.trade_count_in_wave,
            "days_below_ema200_before_cross": ev.days_below_ema200_before_cross,
            "signal_date": ev.signal_date.strftime("%Y-%m-%d"),
            "entry_price": ev.entry_price,
            "supertrend": ev.supertrend,
            "ema200": ev.ema200,
            "adx": ev.adx,
            "swing_low": ev.swing_low,
            "swing_high": ev.swing_high,
            "tp_price": ev.tp_price,
            "sl_price": ev.sl_price,
            "exit_reason": ev.exit_reason,
            "target_outcome": ev.target_outcome,
            "target_hit": ev.target_outcome in ("Target Hit", "Supertrend Win"),
            "stop_hit": ev.target_outcome in ("Stop Loss", "Supertrend Loss"),
            "target_return": ev.target_return,
            "target_days": ev.target_days,
            "target_exit_date": ev.exit_date.strftime("%Y-%m-%d"),
            "target_exit_price": ev.exit_price,
            "pnl": ev.pnl,
            "asset_after": ev.asset_after,
            # Explicit Supertrend aliases
            "st_outcome": ev.target_outcome,
            "st_return": ev.target_return,
            "st_days": ev.target_days,
            "st_exit_date": ev.exit_date.strftime("%Y-%m-%d"),
            "st_exit_price": ev.exit_price,
        }
        for d in forward_days:
            row[f"return_{d}d"] = ev.returns.get(d)
            row[f"win_{d}d"] = (
                1 if ev.returns.get(d) is not None and ev.returns[d] > 0 else (
                    0 if ev.returns.get(d) is not None else None
                )
            )
            row[f"mfe_{d}d"] = ev.mfe.get(d)
            row[f"mae_{d}d"] = ev.mae.get(d)
            if ev.exit_dates.get(d) is not None:
                row[f"exit_date_{d}d"] = ev.exit_dates[d].strftime("%Y-%m-%d")
            else:
                row[f"exit_date_{d}d"] = None
            row[f"exit_price_{d}d"] = ev.exit_prices.get(d)
            row[f"benchmark_ret_{d}d"] = ev.benchmark_returns.get(d)
            row[f"alpha_{d}d"] = ev.alpha_returns.get(d)

        rows.append(row)

    return pd.DataFrame(rows)


def compare_all_supertrend_strategies(
    price_dict: Dict[str, pd.DataFrame],
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
    ema_length: int = DEFAULT_EMA_LENGTH,
    swing_lookback: int = DEFAULT_SWING_LOOKBACK,
    tp_multiplier: float = DEFAULT_TP_MULTIPLIER,
    max_trades: int = DEFAULT_MAX_TRADES,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    adx_trend_lookback: int = DEFAULT_ADX_TREND_LOOKBACK,
    long_only: bool = True,
    trade_count_logic: str = "legacy",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    short_tp_multiplier: Optional[float] = None,
    short_max_trades: Optional[int] = None,
    min_wave_gain_pct: Optional[float] = None,
    skip_wave_gain_max_days_below: int = 0,
) -> pd.DataFrame:
    """Evaluate and compare all Supertrend strategies (excluding weekly EMA filter) across the loaded price dictionary."""
    records = []
    for mode_key, meta in SUPERTREND_STRATEGIES.items():
        mode_wave_gain = float(meta.get("default_min_wave_gain_pct", 0.0))
        if mode_wave_gain <= 0.0 and min_wave_gain_pct is not None and float(min_wave_gain_pct) > 0.0:
            mode_wave_gain = float(min_wave_gain_pct)
        all_evs: List[SupertrendSignalEvent] = []
        for sym, p_df in price_dict.items():
            evs = detect_supertrend_signals(
                df=p_df,
                ticker=sym,
                strategy_mode=mode_key,
                atr_length=atr_length,
                factor=factor,
                ema_length=ema_length,
                swing_lookback=swing_lookback,
                tp_multiplier=tp_multiplier,
                max_trades=max_trades,
                adx_threshold=adx_threshold,
                adx_trend_lookback=adx_trend_lookback,
                long_only=long_only,
                trade_count_logic=trade_count_logic,
                forward_days=[20],
                start_date=start_date,
                end_date=end_date,
                short_tp_multiplier=short_tp_multiplier,
                short_max_trades=short_max_trades,
                min_wave_gain_pct=mode_wave_gain,
                skip_wave_gain_max_days_below=skip_wave_gain_max_days_below,
            )
            all_evs.extend(evs)

        total = len(all_evs)
        if total == 0:
            records.append({
                "strategy_key": mode_key,
                "strategy_name": meta["name"],
                "short_name": meta["short_name"],
                "entry_mode": meta["entry_mode"],
                "exit_mode": meta["exit_mode"],
                "count": 0,
                "wins": 0,
                "losses": 0,
                "timeouts": 0,
                "win_rate": 0.0,
                "mean_return": 0.0,
                "median_return": 0.0,
                "profit_factor": 0.0,
                "avg_days_held": 0.0,
                "supertrend_score": 0.0,
            })
            continue

        rets = np.array([e.target_return for e in all_evs], dtype=float)
        days_arr = np.array([e.target_days for e in all_evs], dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets < 0]
        timeouts = sum(1 for e in all_evs if e.target_outcome == "Timeout")

        win_rate = (len(wins) / total) * 100.0
        mean_ret = float(np.mean(rets))
        med_ret = float(np.median(rets))
        sum_gain = float(np.sum(wins)) if len(wins) > 0 else 0.0
        sum_loss = abs(float(np.sum(losses))) if len(losses) > 0 else 0.0
        pf = round(sum_gain / sum_loss, 2) if sum_loss > 0 else (99.0 if sum_gain > 0 else 0.0)
        avg_days = float(np.mean(days_arr))
        score = round((win_rate / 100.0) * min(pf, 10.0) * np.log10(total + 1), 2)

        records.append({
            "strategy_key": mode_key,
            "strategy_name": meta["name"],
            "short_name": meta["short_name"],
            "entry_mode": meta["entry_mode"],
            "exit_mode": meta["exit_mode"],
            "count": total,
            "wins": int(len(wins)),
            "losses": int(len(losses)),
            "timeouts": int(timeouts),
            "win_rate": round(win_rate, 1),
            "mean_return": round(mean_ret, 2),
            "median_return": round(med_ret, 2),
            "profit_factor": pf,
            "avg_days_held": round(avg_days, 1),
            "supertrend_score": score,
        })

    res_df = pd.DataFrame(records)
    if not res_df.empty:
        res_df.sort_values(by=["supertrend_score", "mean_return"], ascending=[False, False], inplace=True)
    return res_df


def analyze_tp_multiplier_sensitivity(
    price_dict: Dict[str, pd.DataFrame],
    fundamentals_df: Optional[pd.DataFrame] = None,
    strategy_mode: str = "tp",
    tp_multipliers: Optional[List[float]] = None,
    atr_length: int = DEFAULT_ATR_LENGTH,
    factor: float = DEFAULT_FACTOR,
    ema_length: int = DEFAULT_EMA_LENGTH,
    swing_lookback: int = DEFAULT_SWING_LOOKBACK,
    max_trades: int = DEFAULT_MAX_TRADES,
    adx_threshold: float = DEFAULT_ADX_THRESHOLD,
    adx_trend_lookback: int = DEFAULT_ADX_TREND_LOOKBACK,
    long_only: bool = True,
    trade_count_logic: str = "legacy",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    short_tp_multiplier: Optional[float] = None,
    short_max_trades: Optional[int] = None,
    min_wave_gain_pct: Optional[float] = None,
    skip_wave_gain_max_days_below: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate how TP Multiplier (Risk-Reward ratio) impacts Win Rate, Return, and Profit Factor overall and by Sector.

    Returns:
      (overall_tp_df, sector_tp_grid_df, best_tp_by_sector_df)
    """
    if tp_multipliers is None:
        tp_multipliers = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]

    # Map trend-exit strategies to their corresponding TP/SL strategy mode
    tp_mode_map = {
        "trend": "tp",
        "tp": "tp",
        "supertrend_no_ema_trend": "supertrend_no_ema_tp",
        "supertrend_no_ema_tp": "supertrend_no_ema_tp",
        "adx_trend": "adx_tp",
        "adx_tp": "adx_tp",
        "adx_uptrend": "adx_uptrend_tp",
        "adx_uptrend_tp": "adx_uptrend_tp",
        "cross_trend": "cross_tp",
        "cross_tp": "cross_tp",
        "ema_cross_30pct_flip_trend": "ema_cross_30pct_flip_tp",
        "ema_cross_30pct_flip_tp": "ema_cross_30pct_flip_tp",
        "ema_cross_30pct_adx_tp": "ema_cross_30pct_adx_tp",
    }
    eval_mode = tp_mode_map.get(strategy_mode, "tp")

    sector_lookup: Dict[str, str] = {}
    if fundamentals_df is not None and not fundamentals_df.empty and "ticker" in fundamentals_df.columns:
        for _, r in fundamentals_df.iterrows():
            sector_lookup[str(r["ticker"])] = str(r.get("sector") or "Unknown")

    overall_records = []
    sector_records = []

    for tp_mult in tp_multipliers:
        all_evs: List[SupertrendSignalEvent] = []
        for sym, p_df in price_dict.items():
            evs = detect_supertrend_signals(
                df=p_df,
                ticker=sym,
                strategy_mode=eval_mode,
                atr_length=atr_length,
                factor=factor,
                ema_length=ema_length,
                swing_lookback=swing_lookback,
                tp_multiplier=float(tp_mult),
                max_trades=max_trades,
                adx_threshold=adx_threshold,
                adx_trend_lookback=adx_trend_lookback,
                long_only=long_only,
                trade_count_logic=trade_count_logic,
                forward_days=[20],
                start_date=start_date,
                end_date=end_date,
                short_tp_multiplier=short_tp_multiplier if short_tp_multiplier is not None else float(tp_mult),
                short_max_trades=short_max_trades,
                min_wave_gain_pct=min_wave_gain_pct,
                skip_wave_gain_max_days_below=skip_wave_gain_max_days_below,
            )
            all_evs.extend(evs)

        total = len(all_evs)
        if total == 0:
            continue

        rets = np.array([e.target_return for e in all_evs], dtype=float)
        days_arr = np.array([e.target_days for e in all_evs], dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets < 0]
        tp_hits = sum(1 for e in all_evs if e.target_outcome == "Target Hit")
        sl_hits = sum(1 for e in all_evs if e.target_outcome == "Stop Loss")
        timeouts = sum(1 for e in all_evs if e.target_outcome == "Timeout")

        win_rate = (len(wins) / total) * 100.0
        tp_hit_rate = (tp_hits / total) * 100.0
        sl_hit_rate = (sl_hits / total) * 100.0
        mean_ret = float(np.mean(rets))
        med_ret = float(np.median(rets))
        sum_gain = float(np.sum(wins)) if len(wins) > 0 else 0.0
        sum_loss = abs(float(np.sum(losses))) if len(losses) > 0 else 0.0
        pf = round(sum_gain / sum_loss, 2) if sum_loss > 0 else (99.0 if sum_gain > 0 else 0.0)
        avg_days = float(np.mean(days_arr))
        score = round((win_rate / 100.0) * min(pf, 10.0) * np.log10(total + 1), 2)

        overall_records.append({
            "strategy_mode": eval_mode,
            "tp_multiplier": float(tp_mult),
            "count": total,
            "tp_hits": tp_hits,
            "sl_hits": sl_hits,
            "timeouts": timeouts,
            "win_rate": round(win_rate, 1),
            "tp_hit_rate": round(tp_hit_rate, 1),
            "sl_hit_rate": round(sl_hit_rate, 1),
            "mean_return": round(mean_ret, 2),
            "median_return": round(med_ret, 2),
            "profit_factor": pf,
            "avg_days_held": round(avg_days, 1),
            "supertrend_score": score,
        })

        # Group by sector
        by_sec: Dict[str, List[SupertrendSignalEvent]] = {}
        for e in all_evs:
            sec = sector_lookup.get(e.ticker, "Unknown")
            by_sec.setdefault(sec, []).append(e)

        for sec, sec_evs in by_sec.items():
            s_tot = len(sec_evs)
            if s_tot == 0:
                continue
            s_rets = np.array([e.target_return for e in sec_evs], dtype=float)
            s_days = np.array([e.target_days for e in sec_evs], dtype=float)
            s_wins = s_rets[s_rets > 0]
            s_losses = s_rets[s_rets < 0]
            s_tp_hits = sum(1 for e in sec_evs if e.target_outcome == "Target Hit")
            s_sl_hits = sum(1 for e in sec_evs if e.target_outcome == "Stop Loss")
            s_timeouts = sum(1 for e in sec_evs if e.target_outcome == "Timeout")

            s_wr = (len(s_wins) / s_tot) * 100.0
            s_mean = float(np.mean(s_rets))
            s_med = float(np.median(s_rets))
            s_gain = float(np.sum(s_wins)) if len(s_wins) > 0 else 0.0
            s_loss = abs(float(np.sum(s_losses))) if len(s_losses) > 0 else 0.0
            s_pf = round(s_gain / s_loss, 2) if s_loss > 0 else (99.0 if s_gain > 0 else 0.0)
            s_avg_days = float(np.mean(s_days))
            s_score = round((s_wr / 100.0) * min(s_pf, 10.0) * np.log10(s_tot + 1), 2)

            sector_records.append({
                "sector": sec,
                "strategy_mode": eval_mode,
                "tp_multiplier": float(tp_mult),
                "count": s_tot,
                "tp_hits": s_tp_hits,
                "sl_hits": s_sl_hits,
                "timeouts": s_timeouts,
                "win_rate": round(s_wr, 1),
                "mean_return": round(s_mean, 2),
                "median_return": round(s_med, 2),
                "profit_factor": s_pf,
                "avg_days_held": round(s_avg_days, 1),
                "supertrend_score": s_score,
            })

    overall_df = pd.DataFrame(overall_records)
    sector_grid_df = pd.DataFrame(sector_records)

    best_sector_rows = []
    if not sector_grid_df.empty:
        for sec, grp in sector_grid_df.groupby("sector"):
            if sec == "Unknown":
                continue
            # Best balanced by composite score (Win Rate * Profit Factor * log10(N))
            best_score_row = grp.sort_values(
                by=["supertrend_score", "profit_factor", "mean_return"], ascending=[False, False, False]
            ).iloc[0]
            # Best for pure mean return
            best_ret_row = grp.sort_values(
                by=["mean_return", "profit_factor"], ascending=[False, False]
            ).iloc[0]
            # Best for high win rate
            best_wr_row = grp.sort_values(
                by=["win_rate", "profit_factor"], ascending=[False, False]
            ).iloc[0]

            best_sector_rows.append({
                "sector": sec,
                "best_tp_multiplier": best_score_row["tp_multiplier"],
                "trades_at_best": int(best_score_row["count"]),
                "win_rate_at_best": best_score_row["win_rate"],
                "mean_return_at_best": best_score_row["mean_return"],
                "profit_factor_at_best": best_score_row["profit_factor"],
                "avg_days_at_best": best_score_row["avg_days_held"],
                "score_at_best": best_score_row["supertrend_score"],
                "max_return_tp": best_ret_row["tp_multiplier"],
                "max_mean_return": best_ret_row["mean_return"],
                "max_winrate_tp": best_wr_row["tp_multiplier"],
                "max_win_rate": best_wr_row["win_rate"],
            })

    best_sector_df = pd.DataFrame(best_sector_rows)
    if not best_sector_df.empty:
        best_sector_df.sort_values(by=["score_at_best", "mean_return_at_best"], ascending=[False, False], inplace=True)

    return overall_df, sector_grid_df, best_sector_df


