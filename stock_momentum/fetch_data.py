"""
Fetch recent GOOGL trading data from Yahoo Finance via direct API.
"""
import json
import time
import requests
import pandas as pd
from datetime import datetime, timedelta


def fetch_google_stock(days=30):
    """
    Fetch recent Google (GOOGL) intraday & daily data.
    Returns a pandas DataFrame with OHLCV data.
    """
    ticker = "GOOGL"
    end_ts = int(time.time())
    start_ts = int((datetime.now() - timedelta(days=days)).timestamp())

    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={start_ts}&period2={end_ts}&interval=1d"
        f"&includePrePost=false"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    chart = data["chart"]["result"][0]
    timestamps = chart["timestamp"]
    quote = chart["indicators"]["quote"][0]

    df = pd.DataFrame({
        "date": pd.to_datetime(timestamps, unit="s"),
        "open": quote["open"],
        "high": quote["high"],
        "low": quote["low"],
        "close": quote["close"],
        "volume": quote["volume"],
    })
    df.set_index("date", inplace=True)
    df.dropna(inplace=True)
    return df


def fetch_google_intraday(days=5):
    """
    Fetch intraday 15-min data for the last few trading days.
    Yahoo allows up to 60 days of intraday at 15m granularity.
    """
    ticker = "GOOGL"
    end_ts = int(time.time())
    start_ts = int((datetime.now() - timedelta(days=days)).timestamp())

    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={start_ts}&period2={end_ts}&interval=15m"
        f"&includePrePost=false"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    chart = data["chart"]["result"][0]
    timestamps = chart["timestamp"]
    quote = chart["indicators"]["quote"][0]

    df = pd.DataFrame({
        "date": pd.to_datetime(timestamps, unit="s"),
        "open": quote["open"],
        "high": quote["high"],
        "low": quote["low"],
        "close": quote["close"],
        "volume": quote["volume"],
    })
    df.set_index("date", inplace=True)
    df.dropna(inplace=True)
    return df


if __name__ == "__main__":
    df = fetch_google_stock(30)
    print(f"Fetched {len(df)} daily bars for GOOGL")
    print(df.tail())
