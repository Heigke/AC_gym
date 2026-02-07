"""
Technical momentum indicators computed from OHLCV data.
All indicators are computed using pure pandas — no external TA library needed.
"""
import pandas as pd
import numpy as np


def ema(series, span):
    """Exponential moving average."""
    return series.ewm(span=span, adjust=False).mean()


def sma(series, window):
    """Simple moving average."""
    return series.rolling(window=window).mean()


def compute_macd(close, fast=12, slow=26, signal=9):
    """
    MACD (Moving Average Convergence Divergence).
    Returns macd_line, signal_line, histogram.
    """
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_rsi(close, period=14):
    """
    RSI (Relative Strength Index).
    Returns RSI series.
    """
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_ema_crossover(close, fast=5, slow=13):
    """
    EMA crossover signals.
    Returns fast_ema, slow_ema, crossover (+1 = bullish cross, -1 = bearish cross).
    """
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    # +1 when fast crosses above slow, -1 when fast crosses below
    cross = pd.Series(0, index=close.index)
    above = fast_ema > slow_ema
    cross[above & ~above.shift(1).fillna(False)] = 1   # bullish crossover
    cross[~above & above.shift(1).fillna(True)] = -1   # bearish crossover
    return fast_ema, slow_ema, cross


def compute_rate_of_change(close, period=5):
    """Price rate of change — simple momentum."""
    return close.pct_change(periods=period) * 100


def compute_bollinger_bands(close, window=20, num_std=2):
    """Bollinger Bands — price relative to moving volatility envelope."""
    mid = sma(close, window)
    std = close.rolling(window=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    pct_b = (close - lower) / (upper - lower)  # 0-1 where price sits
    return upper, mid, lower, pct_b


def compute_volume_momentum(volume, short=3, long=10):
    """
    Volume momentum — are recent volumes increasing?
    Ratio > 1 means volume is accelerating.
    """
    vol_short = sma(volume, short)
    vol_long = sma(volume, long)
    return vol_short / vol_long


def add_all_indicators(df):
    """Attach all momentum indicators to the DataFrame in-place."""
    close = df["close"]
    volume = df["volume"]

    # MACD
    df["macd"], df["macd_signal"], df["macd_hist"] = compute_macd(close)

    # RSI
    df["rsi"] = compute_rsi(close)

    # EMA crossover (fast reaction)
    df["ema_fast"], df["ema_slow"], df["ema_cross"] = compute_ema_crossover(close)

    # Rate of change
    df["roc"] = compute_rate_of_change(close, period=3)

    # Bollinger %B
    df["bb_upper"], df["bb_mid"], df["bb_lower"], df["bb_pctb"] = compute_bollinger_bands(close)

    # Volume momentum
    df["vol_momentum"] = compute_volume_momentum(volume.astype(float))

    return df
