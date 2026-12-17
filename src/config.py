"""Configuration and defaults for Supertrend Quantitative Stock Analysis."""
from pathlib import Path
from src.sp500_list import (
    CLASSIC_PRIME_2000_2016_TICKERS,
    HK_TOP_TICKERS,
    HSI_MAINLAND_TICKERS,
    SP100_TICKERS,
    SP500_TICKERS,
    TECH_EXPANDED_TICKERS,
)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
CACHE_DB_PATH = DATA_DIR / "supertrend_cache.db"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Default Supertrend + EMA200 Strategy Parameters (matching Stock Market Analysis)
DEFAULT_ATR_LENGTH = 14
DEFAULT_FACTOR = 3.0
DEFAULT_EMA_LENGTH = 200
DEFAULT_SWING_LOOKBACK = 12
DEFAULT_TP_MULTIPLIER = 2.0
DEFAULT_MAX_TRADES = 2
DEFAULT_ADX_THRESHOLD = 25.0
DEFAULT_ADX_TREND_LOOKBACK = 3
DEFAULT_INITIAL_BALANCE = 10000.0
DEFAULT_LEVERAGE = 1.0

# Default forward holding periods in trading days to evaluate alongside strategy exits
DEFAULT_FORWARD_DAYS = [5, 10, 20, 60]

# Supertrend Strategies from Stock Market Analysis (EXCLUDING weekly EMA filter strategies)
SUPERTREND_STRATEGIES = {
    "trend": {
        "name": "1. Supertrend Flip + EMA200 (Trend Change Exit)",
        "short_name": "Flip + EMA200 (Trend Exit)",
        "entry_mode": "flip",
        "exit_mode": "trend",
        "description": (
            "Long when Supertrend flips green, Close & Open > EMA200, and Supertrend > EMA200 "
            "(mirrored for short). Enters next bar open; exits when Supertrend flips direction."
        ),
    },
    "tp": {
        "name": "2. Supertrend Flip + EMA200 (Swing TP/SL Exit)",
        "short_name": "Flip + EMA200 (TP/SL Exit)",
        "entry_mode": "flip",
        "exit_mode": "tp",
        "description": (
            "Same entry as Supertrend Flip + EMA200. Exits at Swing Stop-Loss (swing low/high) "
            "or Take-Profit (Entry +/- TP_Multiplier * Risk)."
        ),
    },
    "supertrend_no_ema_trend": {
        "name": "3. Supertrend Flip + Price > EMA200 Only (Trend Change Exit)",
        "short_name": "No ST-EMA Filter (Trend Exit)",
        "entry_mode": "flip_no_ema",
        "exit_mode": "trend",
        "description": (
            "Supertrend flips green with Close & Open > EMA200 (removes the extra Supertrend > EMA200 "
            "filter to capture earlier reversals). Exits on Supertrend direction flip."
        ),
    },
    "supertrend_no_ema_tp": {
        "name": "4. Supertrend Flip + Price > EMA200 Only (Swing TP/SL Exit)",
        "short_name": "No ST-EMA Filter (TP/SL Exit)",
        "entry_mode": "flip_no_ema",
        "exit_mode": "tp",
        "description": (
            "Supertrend flips green with Close & Open > EMA200 (no Supertrend > EMA200 filter). "
            "Exits using Swing-based Take-Profit and Stop-Loss levels."
        ),
    },
    "adx_trend": {
        "name": "5. Supertrend + EMA200 + ADX >= Threshold (Trend Change Exit)",
        "short_name": "ADX Anytime (Trend Exit)",
        "entry_mode": "adx_anytime",
        "exit_mode": "trend",
        "description": (
            "Enters anytime on bar close when Supertrend is bullish, Close > EMA200, "
            "Supertrend > EMA200, and ADX >= threshold. Exits on Supertrend flip."
        ),
    },
    "adx_tp": {
        "name": "6. Supertrend + EMA200 + ADX >= Threshold (Swing TP/SL Exit)",
        "short_name": "ADX Anytime (TP/SL Exit)",
        "entry_mode": "adx_anytime",
        "exit_mode": "tp",
        "description": (
            "Enters anytime on bar close when Supertrend is bullish, Close > EMA200, "
            "Supertrend > EMA200, and ADX >= threshold. Exits via Swing TP/SL."
        ),
    },
    "adx_uptrend": {
        "name": "7. Supertrend + EMA200 + ADX Rising (Trend Change Exit)",
        "short_name": "ADX Rising (Trend Exit)",
        "entry_mode": "adx_uptrend",
        "exit_mode": "trend",
        "description": (
            "Same as ADX Anytime, plus ADX must be rising relative to the ADX trend lookback window. "
            "Exits when Supertrend flips against the position."
        ),
    },
    "adx_uptrend_tp": {
        "name": "8. Supertrend + EMA200 + ADX Rising (Swing TP/SL Exit)",
        "short_name": "ADX Rising (TP/SL Exit)",
        "entry_mode": "adx_uptrend",
        "exit_mode": "tp",
        "description": (
            "Same as ADX Rising entry, paired with Swing-based Take-Profit and Stop-Loss exits."
        ),
    },
    "cross_trend": {
        "name": "9. Supertrend / EMA200 Cross Entry (Trend Change Exit)",
        "short_name": "ST/EMA200 Cross (Trend Exit)",
        "entry_mode": "cross",
        "exit_mode": "trend",
        "description": (
            "Triggers when the Supertrend line crosses above EMA200 on a stable trend bar "
            "(with trend follow-on entries allowed). Exits on Supertrend flip."
        ),
    },
    "cross_tp": {
        "name": "10. Supertrend / EMA200 Cross Entry (Swing TP/SL Exit)",
        "short_name": "ST/EMA200 Cross (TP/SL Exit)",
        "entry_mode": "cross",
        "exit_mode": "tp",
        "description": (
            "Triggers when Supertrend crosses EMA200 on a stable trend bar (plus follow-on entries). "
            "Exits via Swing-based Take-Profit and Stop-Loss levels."
        ),
    },
    "ema_cross_30pct_flip_trend": {
        "name": "11. EMA200 Cross + 30% Cumulative Gain → Supertrend Flip (Trend Change Exit)",
        "short_name": "EMA200 +30% Ignition → Flip (Trend Exit)",
        "entry_mode": "flip",
        "exit_mode": "trend",
        "default_min_wave_gain_pct": 30.0,
        "description": (
            "After price crosses EMA200, waits until the stock cumulatively gains >= +30% from the EMA200 crossover price "
            "to confirm institutional trend ignition, then enters on Supertrend green flips and exits on trend change."
        ),
    },
    "ema_cross_30pct_flip_tp": {
        "name": "12. EMA200 Cross + 30% Cumulative Gain → Supertrend Flip (Swing TP/SL Exit)",
        "short_name": "EMA200 +30% Ignition → Flip (TP/SL Exit)",
        "entry_mode": "flip",
        "exit_mode": "tp",
        "default_min_wave_gain_pct": 30.0,
        "description": (
            "After price crosses EMA200, waits until the stock cumulatively gains >= +30% from the EMA200 crossover price, "
            "then enters on the next Supertrend green pullback flip above EMA200 and exits via Swing TP/SL."
        ),
    },
    "ema_cross_30pct_adx_tp": {
        "name": "13. EMA200 Cross + 30% Cumulative Gain → Supertrend + ADX (Swing TP/SL Exit)",
        "short_name": "EMA200 +30% Ignition → ADX (TP/SL Exit)",
        "entry_mode": "adx_anytime",
        "exit_mode": "tp",
        "default_min_wave_gain_pct": 30.0,
        "description": (
            "After price crosses EMA200, waits until the stock cumulatively gains >= +30% from the EMA200 crossover price "
            "before activating Strategy #6 (Supertrend + EMA200 + ADX >= Threshold, Swing TP/SL Exit)."
        ),
    },
}

# Reference 49 tickers from the Chart Pattern Recognition / Vegas Chart Analysis project
REFERENCE_49_TICKERS = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "AVGO", "META", "MU", "TSLA",
    "BRK-B", "JPM", "LLY", "AMD", "XOM", "JNJ", "V", "INTC", "WMT", "ABBV",
    "MA", "CSCO", "CVX", "COST", "PLTR", "PG", "MRK", "NFLX", "HD", "UNH",
    "ADBE", "CRM", "PEP", "KO", "T", "BAC", "DIS", "ORCL", "GE", "IBM",
    "PM", "QCOM", "CAT", "TXN", "AMGN", "MS", "HON", "VRTX", "GS"
]

# Curated universe with varied market caps (Mega, Large, Mid, Small) and Sectors
CROSS_CAP_UNIVERSE = [
    # Mega Caps (>200B)
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "JPM", "XOM",
    # Large Caps ($10B - $200B)
    "UBER", "ABNB", "SNOW", "PANW", "CRWD", "SQ", "COIN", "FDX", "MCD", "NKE",
    # Mid Caps ($2B - $10B)
    "RBLX", "CELH", "DUOL", "APP", "SYM", "SMCI", "PATH", "BILL", "TOST", "UPST",
    # Small Caps (<$2B)
    "HIMS", "IONQ", "SOUN", "RGTI", "ASTS", "JOBY", "ACHR", "BBAI", "PLUG", "STEM"
]

# SPY benchmark for relative performance
BENCHMARK_TICKER = "SPY"

