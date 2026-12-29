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


def get_earnings_events(existing_data: dict, today_pt: date) -> tuple[list[dict], dict]:
    """Return upcoming earnings events plus the updated cache metadata."""
    today_str = today_pt.isoformat()
    cache = existing_data.get("earnings_cache")
    cache = cache if isinstance(cache, dict) else {}

    if not should_refresh_earnings(cache, today_pt):
        reused = [ev for ev in cache.get("events", []) if ev.get("date", "") >= today_str]
        print(f"Reused cached earnings dates (last fetched {cache.get('fetched_at')})")
        return reused, cache

    fallback_by_ticker = {
        ev["ticker"]: ev
        for ev in cache.get("events", [])
        if isinstance(ev, dict) and ev.get("ticker")
    }
    fresh_events = fetch_earnings_events(today_str, fallback_by_ticker)
    new_cache = {
        "fetched_at": today_str,
        "tickers": list(KEY_EARNINGS_TICKERS),
        "events": fresh_events,
    }
    print(f"Refreshed earnings dates for {len(KEY_EARNINGS_TICKERS)} tickers")
    return fresh_events, new_cache


def main() -> None:
    existing_data = load_existing_data(DATA_PATH)

    sector_tickers = [item["ticker"] for item in SECTORS]
    all_tickers = sector_tickers + ["^GSPC", "^VIX"]

    raw_df = yf.download(
        tickers=all_tickers,
        period="4mo",
        interval="1d",
        auto_adjust=False,
        group_by="ticker",
        progress=False,
    )

    sp500_close = extract_close_series(raw_df, "^GSPC")
    sp500_returns = {
        "1d": pct_return(sp500_close, 1),
        "1w": pct_return(sp500_close, 5),
        "1m": pct_return(sp500_close, 21),
    }

    date_windows = {
        "1d": {
            "start": sp500_close.index[-2].strftime("%Y-%m-%d") if len(sp500_close) > 1 else None,
            "end": sp500_close.index[-1].strftime("%Y-%m-%d"),
        },
        "1w": {
            "start": sp500_close.index[-6].strftime("%Y-%m-%d") if len(sp500_close) > 5 else None,
            "end": sp500_close.index[-1].strftime("%Y-%m-%d"),
        },
        "1m": {
            "start": sp500_close.index[-22].strftime("%Y-%m-%d") if len(sp500_close) > 21 else None,
            "end": sp500_close.index[-1].strftime("%Y-%m-%d"),
        },
    }

    sector_rows = []
    for item in SECTORS:
        ticker = item["ticker"]
        close = extract_close_series(raw_df, ticker)
        abs_ret = {
            "1d": pct_return(close, 1),
            "1w": pct_return(close, 5),
            "1m": pct_return(close, 21),
        }
        rel_ret = {
            window: (
                round(abs_ret[window] - sp500_returns[window], 2)
                if abs_ret[window] is not None and sp500_returns[window] is not None
                else None
            )
            for window in ("1d", "1w", "1m")
        }
        sector_rows.append(
            {
                "ticker": ticker,
                "name": item["name"],
                "close": round(float(close.iloc[-1]), 2),
                "absolute": abs_ret,
                "vs_sp500": rel_ret,
            }
        )

    vix_close = extract_close_series(raw_df, "^VIX")
    vix_3m = vix_close.tail(63)
    vix_latest = round(float(vix_3m.iloc[-1]), 2)
    vix_prev = round(float(vix_3m.iloc[-2]), 2) if len(vix_3m) > 1 else vix_latest

    now_pt = datetime.now(PT_TZ)
    today_pt = now_pt.date()
    today_str = today_pt.isoformat()

    earnings_events, earnings_cache = get_earnings_events(existing_data, today_pt)
    upcoming_events = [e for e in MACRO_EVENTS if e["date"] >= today_str]
    upcoming_events.extend(earnings_events)
    upcoming_events.sort(key=lambda x: x["date"])

    payload = {
        "updated_at_pt": now_pt.strftime("%Y-%m-%d %I:%M %p %Z"),
        "as_of_close": sp500_close.index[-1].strftime("%Y-%m-%d"),
        "date_windows": date_windows,
        "sp500": {
            "ticker": "^GSPC",
            "name": "S&P 500",
            "close": round(float(sp500_close.iloc[-1]), 2),
            "absolute": sp500_returns,
        },
        "sectors": sector_rows,
        "vix": {
            "ticker": "^VIX",
            "latest": vix_latest,
            "change": round(vix_latest - vix_prev, 2),
            "change_pct": round(((vix_latest / vix_prev) - 1.0) * 100.0, 2) if vix_prev else 0.0,
            "threshold": 20.0,
            "series_3m": [
                {"date": idx.strftime("%Y-%m-%d"), "close": round(float(val), 2)}
                for idx, val in vix_3m.items()
            ],
        },
        "earnings_cache": earnings_cache,
        "upcoming_dates": upcoming_events[:15],
    }

    with DATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {DATA_PATH} as of close {payload['as_of_close']}")


if __name__ == "__main__":
    main()
