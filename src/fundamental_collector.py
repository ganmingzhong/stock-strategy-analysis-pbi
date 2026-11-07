"""Stock fundamental data collector with local SQLite caching."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import pandas as pd
try:
    import yfinance as yf
except ImportError:
    yf = None

from src.config import CACHE_DB_PATH
from src.data_collector import _maybe_seed_cache_db


def init_fundamentals_db(db_path: Path = CACHE_DB_PATH) -> None:
    """Initialize fundamentals database table."""
    _maybe_seed_cache_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS stock_fundamentals (
            ticker TEXT PRIMARY KEY,
            name TEXT,
            sector TEXT,
            industry TEXT,
            market_cap REAL,
            cap_category TEXT,
            trailing_pe REAL,
            forward_pe REAL,
            pe_category TEXT,
            price_to_book REAL,
            peg_ratio REAL,
            beta REAL,
            beta_category TEXT,
            profit_margins REAL,
            return_on_equity REAL,
            dividend_yield REAL,
            currency TEXT,
            updated_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def categorize_market_cap(market_cap: Optional[float], currency: Optional[str] = "USD") -> str:
    """Categorize market cap into standard USD-equivalent financial tiers."""
    if market_cap is None or market_cap <= 0 or pd.isna(market_cap):
        return "Unknown"
    # Normalize HKD / CNY market caps to approximate USD equivalent for consistent tiering
    fx_div = 1.0
    if currency:
        curr_upper = str(currency).upper()
        if curr_upper == "HKD":
            fx_div = 7.8
        elif curr_upper in ("CNY", "RMB"):
            fx_div = 7.2
    usd_cap = float(market_cap) / fx_div
    if usd_cap >= 200_000_000_000:
        return "Mega Cap (>$200B)"
    if usd_cap >= 10_000_000_000:
        return "Large Cap ($10B-$200B)"
    if usd_cap >= 2_000_000_000:
        return "Mid Cap ($2B-$10B)"
    return "Small Cap (<$2B)"


def categorize_pe(pe: Optional[float]) -> str:
    """Categorize P/E ratio into valuation tiers."""
    if pe is None or pe <= 0 or pd.isna(pe):
        return "Unprofitable / N/A"
    if pe < 15:
        return "Deep Value (<15)"
    if pe < 25:
        return "Fair Value (15-25)"
    if pe < 50:
        return "Growth (25-50)"
    return "High Growth (>50)"


def categorize_beta(beta: Optional[float]) -> str:
    """Categorize Beta into volatility tiers."""
    if beta is None or pd.isna(beta):
        return "Unknown"
    if beta < 0.8:
        return "Low Volatility (<0.8)"
    if beta <= 1.2:
        return "Market Volatility (0.8-1.2)"
    return "High Volatility (>1.2)"


def _safe_float(val: Any) -> Optional[float]:
    """Safely convert value to float, handling None, NaN, and strings."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if pd.isna(f) else f
    except (ValueError, TypeError):
        return None


def fetch_stock_fundamentals(
    ticker: str,
    force_refresh: bool = False,
    db_path: Path = CACHE_DB_PATH,
) -> Dict[str, Any]:
    """Fetch fundamental metrics for a stock, using local SQLite cache if available."""
    init_fundamentals_db(db_path)
    clean_ticker = ticker.strip().upper()

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    if not force_refresh:
        cursor.execute("SELECT * FROM stock_fundamentals WHERE ticker = ?", (clean_ticker,))
        row = cursor.fetchone()
        if row:
            columns = [desc[0] for desc in cursor.description]
            res = dict(zip(columns, row))
            conn.close()
            return res

    today_str = datetime.utcnow().strftime("%Y-%m-%d")
    try:
        t = yf.Ticker(clean_ticker)
        info = t.info or {}
    except Exception as exc:
        print(f"[Warning] Failed to fetch fundamentals for {clean_ticker}: {exc}")
        info = {}

    name = info.get("shortName") or info.get("longName") or clean_ticker
    sector = info.get("sector") or "Unknown"
    industry = info.get("industry") or "Unknown"

    market_cap = _safe_float(info.get("marketCap"))
    trailing_pe = _safe_float(info.get("trailingPE"))
    forward_pe = _safe_float(info.get("forwardPE"))
    price_to_book = _safe_float(info.get("priceToBook"))
    peg_ratio = _safe_float(info.get("pegRatio"))
    beta = _safe_float(info.get("beta"))
    profit_margins = _safe_float(info.get("profitMargins"))
    return_on_equity = _safe_float(info.get("returnOnEquity"))
    dividend_yield = _safe_float(info.get("dividendYield"))
    currency = info.get("currency") or "USD"

    cap_category = categorize_market_cap(market_cap, currency=currency)
    pe_category = categorize_pe(trailing_pe)
    beta_category = categorize_beta(beta)

    data = {
        "ticker": clean_ticker,
        "name": name,
        "sector": sector,
        "industry": industry,
        "market_cap": market_cap,
        "cap_category": cap_category,
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "pe_category": pe_category,
        "price_to_book": price_to_book,
        "peg_ratio": peg_ratio,
        "beta": beta,
        "beta_category": beta_category,
        "profit_margins": profit_margins,
        "return_on_equity": return_on_equity,
        "dividend_yield": dividend_yield,
        "currency": currency,
        "updated_at": today_str,
    }

    cursor.execute(
        """
        INSERT OR REPLACE INTO stock_fundamentals (
            ticker, name, sector, industry, market_cap, cap_category,
            trailing_pe, forward_pe, pe_category, price_to_book, peg_ratio,
            beta, beta_category, profit_margins, return_on_equity, dividend_yield,
            currency, updated_at
        ) VALUES (
            :ticker, :name, :sector, :industry, :market_cap, :cap_category,
            :trailing_pe, :forward_pe, :pe_category, :price_to_book, :peg_ratio,
            :beta, :beta_category, :profit_margins, :return_on_equity, :dividend_yield,
            :currency, :updated_at
        )
        """,
        data,
    )
    conn.commit()
    conn.close()
    return data


def fetch_batch_fundamentals(
    tickers: List[str],
    force_refresh: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> pd.DataFrame:
    """Fetch fundamentals for multiple tickers and return as a DataFrame."""
    rows = []
    total = len(tickers)
    for i, ticker in enumerate(tickers, start=1):
        clean_ticker = ticker.strip().upper()
        if progress_callback:
            progress_callback(i, total, clean_ticker)
        f_data = fetch_stock_fundamentals(clean_ticker, force_refresh=force_refresh)
        rows.append(f_data)

    df = pd.DataFrame(rows)
    return df

