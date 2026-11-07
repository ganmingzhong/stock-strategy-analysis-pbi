"""Stock historical price data collector with local SQLite caching."""
from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional
import pandas as pd
try:
    import yfinance as yf
except ImportError:
    yf = None

from src.config import CACHE_DB_PATH


def _maybe_seed_cache_db(db_path: Path) -> None:
    """If local cache DB does not exist yet, seed from sibling Vegas Chart analysis cache if available."""
    if db_path.exists():
        return
    sibling_cache = db_path.parent.parent.parent / "Vegas Chart analysis" / "data" / "vegas_cache.db"
    if sibling_cache.exists():
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sibling_cache, db_path)
        except Exception:
            pass


def init_price_db(db_path: Path = CACHE_DB_PATH) -> None:
    """Initialize price history database tables."""
    _maybe_seed_cache_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS price_cache (
            ticker TEXT,
            date TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            PRIMARY KEY (ticker, date)
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_metadata (
            ticker TEXT PRIMARY KEY,
            last_fetched TEXT,
            row_count INTEGER,
            start_date TEXT,
            end_date TEXT,
            period TEXT
        )
        """
    )
    cursor.execute("PRAGMA table_info(cache_metadata)")
    cols = [c[1] for c in cursor.fetchall()]
    if "period" not in cols:
        cursor.execute("ALTER TABLE cache_metadata ADD COLUMN period TEXT DEFAULT '5y'")
    conn.commit()
    conn.close()


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame to standard lowercase columns with date column."""
    normalized = df.copy()

    if isinstance(normalized.columns, pd.MultiIndex):
        normalized.columns = [str(col[0]) for col in normalized.columns]

    if normalized.index.name is not None and normalized.index.name not in {"index", "RangeIndex"}:
        normalized = normalized.reset_index()
    elif isinstance(normalized.index, pd.DatetimeIndex):
        normalized = normalized.reset_index()

    normalized.columns = [str(col).strip().lower() for col in normalized.columns]

    if "adj close" in normalized.columns and "close" not in normalized.columns:
        normalized.rename(columns={"adj close": "close"}, inplace=True)

    if "datetime" in normalized.columns and "date" not in normalized.columns:
        normalized.rename(columns={"datetime": "date"}, inplace=True)

    if "date" in normalized.columns:
        date_ser = normalized["date"]
        if hasattr(date_ser, "dt") and getattr(date_ser.dt, "tz", None) is not None:
            normalized["date"] = date_ser.dt.tz_localize(None)
        else:
            parsed = pd.to_datetime(date_ser, errors="coerce")
            if hasattr(parsed, "dt") and getattr(parsed.dt, "tz", None) is not None:
                parsed = parsed.dt.tz_localize(None)
            normalized["date"] = parsed
    else:
        normalized["date"] = pd.date_range(end=pd.Timestamp.now(), periods=len(normalized), freq="B")

    for col in ["open", "high", "low", "close"]:
        if col in normalized.columns:
            normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    if "volume" in normalized.columns:
        normalized["volume"] = pd.to_numeric(normalized["volume"], errors="coerce")
    else:
        normalized["volume"] = 0.0

    normalized.dropna(subset=["close"], inplace=True)
    normalized.sort_values(by="date", inplace=True)
    normalized.reset_index(drop=True, inplace=True)
    return normalized


def _period_to_days(period_str: str) -> int:
    """Estimate calendar days covered by period string."""
    p = str(period_str).lower().strip()
    if p == "max":
        return 365 * 30
    if p.endswith("y"):
        try:
            return int(p[:-1]) * 365
        except ValueError:
            return 365 * 5
    if p.endswith("mo") or p.endswith("m"):
        try:
            val = int(p[:-2] if p.endswith("mo") else p[:-1])
            return val * 30
        except ValueError:
            return 30
    if p.endswith("d"):
        try:
            return int(p[:-1])
        except ValueError:
            return 30
    return 365 * 5


def fetch_stock_prices(
    ticker: str,
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    force_refresh: bool = False,
    db_path: Path = CACHE_DB_PATH,
) -> pd.DataFrame:
    """Fetch price data for a ticker, using local SQLite cache if fresh and covering the requested range."""
    init_price_db(db_path)
    clean_ticker = ticker.strip().upper()

    # If a custom start date is requested, fetch 'max' history into cache so pre-start EMA200 warmup
    # and late-IPO stocks (e.g. GOOGL 2004, BIDU 2005) are cached once cleanly without repeated downloads.
    effective_period = "max" if (start is not None or period == "max") else period

    conn = sqlite3.connect(db_path)
    today = datetime.utcnow()
    today_str = today.strftime("%Y-%m-%d")

    def _slice_requested_range(full_df: pd.DataFrame) -> pd.DataFrame:
        if full_df.empty:
            return full_df
        out = full_df
        if start:
            # Include ~450 calendar days (~300 trading bars) prior to start for EMA200 & ADX warmup
            warmup_start_dt = pd.to_datetime(start) - timedelta(days=450)
            out = out[out["date"] >= warmup_start_dt]
        if end:
            end_dt = pd.to_datetime(end)
            out = out[out["date"] <= end_dt]
        return out.reset_index(drop=True)

    if not force_refresh:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT last_fetched, row_count, start_date, end_date, period FROM cache_metadata WHERE ticker = ?",
            (clean_ticker,),
        )
        row = cursor.fetchone()
        if row:
            last_fetched, row_count, cached_start, cached_end, cached_period = row

            if start:
                req_start_dt = pd.to_datetime(start) - timedelta(days=400)
            else:
                req_days = _period_to_days(effective_period)
                req_start_dt = today - timedelta(days=req_days - 30)

            cached_start_dt = pd.to_datetime(cached_start) if cached_start else None

            is_start_sufficient = (
                (cached_period == "max")
                or (
                    start is None
                    and cached_period
                    and _period_to_days(str(cached_period)) >= _period_to_days(effective_period)
                )
                or (
                    effective_period != "max"
                    and cached_start_dt is not None
                    and cached_start_dt <= req_start_dt
                )
            )

            if row_count > 50 and is_start_sufficient:
                query = (
                    "SELECT date, open, high, low, close, volume FROM price_cache "
                    "WHERE ticker = ? ORDER BY date ASC"
                )
                cached_df = pd.read_sql_query(query, conn, params=(clean_ticker,))
                if not cached_df.empty:
                    cached_df["date"] = pd.to_datetime(cached_df["date"])
                    conn.close()
                    return _slice_requested_range(cached_df)

    if yf is None:
        conn.close()
        raise RuntimeError(f"yfinance is not installed in this Python environment to download {clean_ticker}.")

    try:
        # Use isolated yf.Ticker().history() instead of yf.download() to prevent shared-state cross-ticker bleed
        ticker_obj = yf.Ticker(clean_ticker)
        raw_df = ticker_obj.history(
            period=effective_period,
            interval="1d",
            auto_adjust=False,
            actions=False,
        )
        if raw_df is None or raw_df.empty:
            conn.close()
            return pd.DataFrame()

        df = _normalize_df(raw_df)
        if df.empty:
            conn.close()
            return pd.DataFrame()

        cursor = conn.cursor()
        cursor.execute("DELETE FROM price_cache WHERE ticker = ?", (clean_ticker,))

        records = [
            (
                clean_ticker,
                row["date"].strftime("%Y-%m-%d"),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
            )
            for _, row in df.iterrows()
        ]
        cursor.executemany(
            """
            INSERT OR REPLACE INTO price_cache (ticker, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

        min_date = df["date"].min().strftime("%Y-%m-%d")
        max_date = df["date"].max().strftime("%Y-%m-%d")
        cursor.execute(
            """
            INSERT OR REPLACE INTO cache_metadata (ticker, last_fetched, row_count, start_date, end_date, period)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_ticker, today_str, len(df), min_date, max_date, effective_period),
        )
        conn.commit()
    except Exception as exc:
        conn.close()
        raise RuntimeError(f"Error downloading prices for {clean_ticker}: {exc}") from exc

    conn.close()
    return _slice_requested_range(df)


def fetch_batch_stock_prices(
    tickers: List[str],
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    force_refresh: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, pd.DataFrame]:
    """Fetch prices for multiple tickers with progress updates."""
    results: Dict[str, pd.DataFrame] = {}
    total = len(tickers)

    for i, ticker in enumerate(tickers, start=1):
        clean_ticker = ticker.strip().upper()
        if progress_callback:
            progress_callback(i, total, clean_ticker)
        try:
            df = fetch_stock_prices(
                clean_ticker,
                period=period,
                start=start,
                end=end,
                force_refresh=force_refresh,
            )
            if not df.empty:
                results[clean_ticker] = df
        except Exception as exc:
            print(f"[Warning] Failed to fetch {clean_ticker}: {exc}")

    return results

