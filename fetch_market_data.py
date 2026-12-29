import json
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

PT_TZ = ZoneInfo("America/Los_Angeles")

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

# Seeded macro calendar (revised 2027 FOMC schedule + early-2027 US releases)
MACRO_EVENTS = [
    {"date": "2027-01-05", "category": "Macro", "title": "JOLTS Job Openings (Nov)", "impact": "Medium"},
    {"date": "2027-01-08", "category": "Macro", "title": "US Employment Situation / Payrolls (Dec)", "impact": "High"},
    {"date": "2027-01-13", "category": "Inflation", "title": "CPI Inflation Report (Dec)", "impact": "High"},
    {"date": "2027-01-14", "category": "Inflation", "title": "PPI Producer Price Index (Dec)", "impact": "Medium"},
    {"date": "2027-01-15", "category": "Macro", "title": "US Retail Sales (Dec)", "impact": "Medium"},
    {"date": "2027-01-27", "category": "Fed", "title": "FOMC Rate Decision (Jan 26-27)", "impact": "High"},
    {"date": "2027-01-28", "category": "Inflation", "title": "Advance Q4 GDP & Dec PCE", "impact": "High"},
    {"date": "2027-03-17", "category": "Fed", "title": "FOMC Rate Decision & SEP (Mar 16-17)", "impact": "High"},
    {"date": "2027-04-28", "category": "Fed", "title": "FOMC Rate Decision (Apr 27-28)", "impact": "High"},
    {"date": "2027-06-09", "category": "Fed", "title": "FOMC Rate Decision & SEP (Jun 8-9)", "impact": "High"},
    {"date": "2027-07-28", "category": "Fed", "title": "FOMC Rate Decision (Jul 27-28)", "impact": "High"},
    {"date": "2027-09-15", "category": "Fed", "title": "FOMC Rate Decision & SEP (Sep 14-15)", "impact": "High"},
    {"date": "2027-10-27", "category": "Fed", "title": "FOMC Monetary Policy Strategy Meeting (No Rate Decision)", "impact": "Medium"},
    {"date": "2027-11-17", "category": "Fed", "title": "FOMC Rate Decision & SEP (Nov 16-17, Final 2027)", "impact": "High"},
]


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


def fetch_earnings_events(today_str: str) -> list[dict]:
    """Pull upcoming earnings dates for key market-moving tickers."""
    events = []
    for ticker in KEY_EARNINGS_TICKERS:
        try:
            cal = yf.Ticker(ticker).calendar
            if not isinstance(cal, dict):
                continue
            raw_dates = cal.get("Earnings Date")
            if not raw_dates:
                continue
            first_date = raw_dates[0] if isinstance(raw_dates, list) else raw_dates
            if isinstance(first_date, (datetime, date, pd.Timestamp)):
                iso_date = first_date.strftime("%Y-%m-%d")
                if iso_date >= today_str:
                    events.append(
                        {
                            "date": iso_date,
                            "category": "Earnings",
                            "ticker": ticker,
                            "title": f"{ticker} Earnings Report",
                            "impact": "High",
                        }
                    )
        except Exception as exc:
            print(f"Skipping earnings lookup for {ticker}: {exc}")
    return events


def fetch_macro_headlines(limit: int = 8) -> list[dict]:
    """Pull recent broad-market headlines via S&P 500 / SPY news feed."""
    headlines = []
    seen_titles = set()
    for proxy_ticker in ("^GSPC", "SPY"):
        try:
            items = yf.Ticker(proxy_ticker).news or []
            for item in items:
                content = item.get("content", item)
                title = (content.get("title") or "").strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)

                provider = content.get("provider") or {}
                publisher = (
                    provider.get("displayName")
                    if isinstance(provider, dict)
                    else item.get("publisher")
                ) or "Market News"

                canonical = content.get("canonicalUrl") or {}
                url = (
                    canonical.get("url")
                    if isinstance(canonical, dict)
                    else item.get("link")
                ) or ""

                pub_date = content.get("pubDate") or ""
                if not pub_date and item.get("providerPublishTime"):
                    pub_date = datetime.fromtimestamp(
                        item["providerPublishTime"], tz=timezone.utc
                    ).isoformat()

                headlines.append(
                    {
                        "title": title,
                        "publisher": publisher,
                        "published_at": pub_date,
                        "url": url,
                    }
                )
                if len(headlines) >= limit:
                    return headlines
        except Exception as exc:
            print(f"Skipping news lookup for {proxy_ticker}: {exc}")
    return headlines


def main() -> None:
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
    today_str = now_pt.strftime("%Y-%m-%d")

    upcoming_events = [e for e in MACRO_EVENTS if e["date"] >= today_str]
    upcoming_events.extend(fetch_earnings_events(today_str))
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
        "headlines": fetch_macro_headlines(limit=8),
        "upcoming_dates": upcoming_events[:15],
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote data.json as of close {payload['as_of_close']}")


if __name__ == "__main__":
    main()
