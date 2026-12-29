import json
import os
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

PT_TZ = ZoneInfo("America/Los_Angeles")
DATA_PATH = Path("data.json")

SECTORS = [
    {"ticker": "XLK", "name": "Technology"},
    {"ticker": "XLC", "name": "Communication services"},
    {"ticker": "XLY", "name": "Consumer discretionary"},
    {"ticker": "XLP", "name": "Consumer staples"},
    {"ticker": "XLF", "name": "Financials"},
    {"ticker": "XLV", "name": "Health care"},
    {"ticker": "XLI", "name": "Industrials"},
    {"ticker": "XLE", "name": "Energy"},
    {"ticker": "XLB", "name": "Materials"},
    {"ticker": "XLU", "name": "Utilities"},
    {"ticker": "XLRE", "name": "Real estate"},
]

KEY_EARNINGS_TICKERS = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "JPM"]

# Seeded macro calendar: early-2027 releases, full 2027 BLS CPI schedule, and revised 2027 FOMC dates
MACRO_EVENTS = [
    {"date": "2027-01-05", "category": "Macro", "title": "JOLTS Job Openings (Nov)", "impact": "Medium"},
    {"date": "2027-01-08", "category": "Macro", "title": "US Employment Situation / Payrolls (Dec)", "impact": "High"},
    {"date": "2027-01-13", "category": "Inflation", "title": "CPI Inflation Report (Dec)", "impact": "High"},
    {"date": "2027-01-14", "category": "Inflation", "title": "PPI Producer Price Index (Dec)", "impact": "Medium"},
    {"date": "2027-01-15", "category": "Macro", "title": "US Retail Sales (Dec)", "impact": "Medium"},
    {"date": "2027-01-27", "category": "Fed", "title": "FOMC Rate Decision (Jan 26-27)", "impact": "High"},
    {"date": "2027-01-28", "category": "Inflation", "title": "Advance Q4 GDP & Dec PCE", "impact": "High"},
    {"date": "2027-02-11", "category": "Inflation", "title": "CPI Inflation Report (Jan)", "impact": "High"},
    {"date": "2027-03-10", "category": "Inflation", "title": "CPI Inflation Report (Feb)", "impact": "High"},
    {"date": "2027-03-17", "category": "Fed", "title": "FOMC Rate Decision & SEP (Mar 16-17)", "impact": "High"},
    {"date": "2027-04-13", "category": "Inflation", "title": "CPI Inflation Report (Mar)", "impact": "High"},
    {"date": "2027-04-28", "category": "Fed", "title": "FOMC Rate Decision (Apr 27-28)", "impact": "High"},
    {"date": "2027-05-12", "category": "Inflation", "title": "CPI Inflation Report (Apr)", "impact": "High"},
    {"date": "2027-06-09", "category": "Fed", "title": "FOMC Rate Decision & SEP (Jun 8-9)", "impact": "High"},
    {"date": "2027-06-10", "category": "Inflation", "title": "CPI Inflation Report (May)", "impact": "High"},
    {"date": "2027-07-14", "category": "Inflation", "title": "CPI Inflation Report (Jun)", "impact": "High"},
    {"date": "2027-07-28", "category": "Fed", "title": "FOMC Rate Decision (Jul 27-28)", "impact": "High"},
    {"date": "2027-08-11", "category": "Inflation", "title": "CPI Inflation Report (Jul)", "impact": "High"},
    {"date": "2027-09-14", "category": "Inflation", "title": "CPI Inflation Report (Aug)", "impact": "High"},
    {"date": "2027-09-15", "category": "Fed", "title": "FOMC Rate Decision & SEP (Sep 14-15)", "impact": "High"},
    {"date": "2027-10-14", "category": "Inflation", "title": "CPI Inflation Report (Sep)", "impact": "High"},
    {"date": "2027-10-27", "category": "Fed", "title": "FOMC Monetary Policy Strategy Meeting (No Rate Decision)", "impact": "Medium"},
    {"date": "2027-11-10", "category": "Inflation", "title": "CPI Inflation Report (Oct)", "impact": "High"},
    {"date": "2027-11-17", "category": "Fed", "title": "FOMC Rate Decision & SEP (Nov 16-17, Final 2027)", "impact": "High"},
    {"date": "2027-12-10", "category": "Inflation", "title": "CPI Inflation Report (Nov)", "impact": "High"},
]


def load_existing_data(path: Path) -> dict:
    """Load prior data.json if present so cached earnings dates can be reused."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"Could not read existing {path}, starting fresh: {exc}")
        return {}


def extract_close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Safely extract a clean Close series regardless of MultiIndex layout."""
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(0):
            series = df[ticker]["Close"]
        elif ticker in df.columns.get_level_values(1):
            series = df.xs(ticker, axis=1, level=1)["Close"]
        else:
            raise KeyError(f"Ticker {ticker} missing from downloaded data")
    else:
        series = df["Close"]
    return series.dropna()


def pct_return(series: pd.Series, lookback_bars: int) -> float | None:
    """Compute percentage return over N trading sessions."""
    if len(series) <= lookback_bars:
        return None
    latest = float(series.iloc[-1])
    prior = float(series.iloc[-(lookback_bars + 1)])
    if prior == 0:
        return None
    return round(((latest / prior) - 1.0) * 100.0, 2)


def should_refresh_earnings(cache: dict, today_pt: date) -> bool:
    """Refresh earnings weekly (Mondays / >=7d), on ticker list change, or after a date passes."""
    if os.getenv("FORCE_EARNINGS_REFRESH") == "1":
        return True

    fetched_at = cache.get("fetched_at")
    cached_tickers = cache.get("tickers")
    cached_events = cache.get("events")

    if not fetched_at or not isinstance(cached_events, list):
        return True
    if cached_tickers != KEY_EARNINGS_TICKERS:
        return True

    try:
        last_fetched = date.fromisoformat(fetched_at)
    except ValueError:
        return True

    if (today_pt - last_fetched).days >= 7:
        return True
    if today_pt.weekday() == 0 and last_fetched < today_pt:
        return True

    today_str = today_pt.isoformat()
    if any(ev.get("date", "") < today_str for ev in cached_events):
        return True

    return False


def fetch_earnings_events(today_str: str, fallback_by_ticker: dict[str, dict]) -> list[dict]:
    """Pull upcoming earnings dates for key market-moving tickers."""
    events = []
    for ticker in KEY_EARNINGS_TICKERS:
        fetched = None
        try:
            cal = yf.Ticker(ticker).calendar
            if isinstance(cal, dict):
                raw_dates = cal.get("Earnings Date")
                if raw_dates:
                    first_date = raw_dates[0] if isinstance(raw_dates, list) else raw_dates
                    if isinstance(first_date, (datetime, date, pd.Timestamp)):
                        iso_date = first_date.strftime("%Y-%m-%d")
                        if iso_date >= today_str:
                            fetched = {
                                "date": iso_date,
                                "category": "Earnings",
                                "ticker": ticker,
                                "title": f"{ticker} Earnings Report",
                                "impact": "High",
                            }
        except Exception as exc:
            print(f"Skipping earnings lookup for {ticker}: {exc}")

        if fetched:
            events.append(fetched)
        elif ticker in fallback_by_ticker and fallback_by_ticker[ticker].get("date", "") >= today_str:
            events.append(fallback_by_ticker[ticker])

    return events


def get_earnings_
