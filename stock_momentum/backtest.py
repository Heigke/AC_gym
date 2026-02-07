"""
Backtesting engine — compares our fast momentum strategy against
a slow-trader baseline (20/50 SMA crossover).
"""
import pandas as pd
import numpy as np
from .indicators import sma


def slow_trader_signals(df):
    """
    Simulate a typical slow trader using 20/50 SMA crossover.
    This is the baseline we're trying to beat.
    """
    sma20 = sma(df["close"], 20)
    sma50 = sma(df["close"], 50)

    signal = pd.Series(0, index=df.index)
    above = sma20 > sma50
    signal[above] = 1
    signal[~above] = -1

    # For shorter datasets, fall back to 5/10 SMA
    if sma50.isna().sum() > len(df) * 0.5:
        sma_short = sma(df["close"], 5)
        sma_long = sma(df["close"], 10)
        signal = pd.Series(0, index=df.index)
        above = sma_short > sma_long
        signal[above] = 1
        signal[~above] = -1

        # Apply a delay of 2 bars to simulate slow reaction
        signal = signal.shift(2).fillna(0).astype(int)
    else:
        signal = signal.shift(1).fillna(0).astype(int)

    return signal


def simulate_trades(df, signal_col, label="strategy"):
    """
    Simple backtest: go long on buy signal, flat on hold, short on sell.
    Returns equity curve and statistics.
    """
    returns = df["close"].pct_change().fillna(0)
    # Position from previous bar's signal (no look-ahead)
    position = df[signal_col].shift(1).fillna(0)
    strategy_returns = position * returns

    equity = (1 + strategy_returns).cumprod()
    total_return = equity.iloc[-1] - 1
    n_trades = (position.diff().fillna(0) != 0).sum()

    # Sharpe ratio (annualized, assuming daily)
    if strategy_returns.std() > 0:
        sharpe = strategy_returns.mean() / strategy_returns.std() * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / rolling_max
    max_dd = drawdown.min()

    # Win rate
    winning = (strategy_returns > 0).sum()
    total_active = (position != 0).sum()
    win_rate = winning / total_active if total_active > 0 else 0

    stats = {
        "label": label,
        "total_return": f"{total_return * 100:.2f}%",
        "total_return_raw": total_return,
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown": f"{max_dd * 100:.2f}%",
        "num_trades": n_trades,
        "win_rate": f"{win_rate * 100:.1f}%",
    }

    return equity, stats


def run_backtest(df):
    """
    Run both strategies and compare.
    Returns equity curves and comparison stats.
    """
    # Our fast momentum strategy
    fast_equity, fast_stats = simulate_trades(df, "signal", "Fast Momentum")

    # Slow trader baseline
    df["slow_signal"] = slow_trader_signals(df)
    slow_equity, slow_stats = simulate_trades(df, "slow_signal", "Slow SMA Trader")

    # Buy and hold baseline
    bnh_returns = df["close"].pct_change().fillna(0)
    bnh_equity = (1 + bnh_returns).cumprod()
    bnh_return = bnh_equity.iloc[-1] - 1
    bnh_stats = {
        "label": "Buy & Hold",
        "total_return": f"{bnh_return * 100:.2f}%",
        "total_return_raw": bnh_return,
        "sharpe_ratio": round(
            bnh_returns.mean() / bnh_returns.std() * np.sqrt(252)
            if bnh_returns.std() > 0 else 0, 2
        ),
        "max_drawdown": f"{((bnh_equity - bnh_equity.cummax()) / bnh_equity.cummax()).min() * 100:.2f}%",
        "num_trades": 1,
        "win_rate": "N/A",
    }

    return {
        "fast": (fast_equity, fast_stats),
        "slow": (slow_equity, slow_stats),
        "bnh": (bnh_equity, bnh_stats),
    }
