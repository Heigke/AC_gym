#!/usr/bin/env python3
"""
GOOGL Stock Momentum Detection & Backtest
==========================================
Fetches recent Google stock data, computes fast momentum indicators,
generates buy/sell signals, and backtests against slow-trader baselines.

Usage:
    python -m stock_momentum.main [--days 60] [--plot]
"""
import sys
import argparse
import numpy as np
import pandas as pd

from .fetch_data import fetch_google_stock
from .indicators import add_all_indicators
from .signals import generate_signals, detect_momentum_changes
from .backtest import run_backtest


def print_header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def print_price_table(df):
    """Print last N days of price action."""
    recent = df.tail(10)
    print(f"\n{'Date':<22} {'Open':>10} {'High':>10} {'Low':>10} {'Close':>10} {'Volume':>12}")
    print("-" * 78)
    for idx, row in recent.iterrows():
        print(
            f"{str(idx)[:19]:<22} "
            f"{row['open']:>10.2f} {row['high']:>10.2f} "
            f"{row['low']:>10.2f} {row['close']:>10.2f} "
            f"{row['volume']:>12,.0f}"
        )


def print_momentum_table(df):
    """Print momentum indicators for recent bars."""
    recent = df.tail(10)
    print(f"\n{'Date':<22} {'RSI':>6} {'MACD-H':>8} {'ROC%':>7} {'Mom Score':>9} {'Signal':>7}")
    print("-" * 65)
    for idx, row in recent.iterrows():
        sig_str = {1: "  BUY", -1: " SELL", 0: " HOLD"}.get(int(row["signal"]), " HOLD")
        print(
            f"{str(idx)[:19]:<22} "
            f"{row['rsi']:>6.1f} "
            f"{row['macd_hist']:>8.3f} "
            f"{row['roc']:>7.2f} "
            f"{row['momentum_score']:>9.3f} "
            f"{sig_str:>7}"
        )


def print_momentum_changes(shifts):
    """Print momentum change points."""
    if shifts.empty:
        print("  No momentum changes detected in this window.")
        return
    print(f"\n{'Date':<22} {'Type':<14} {'Price':>10} {'Mom Score':>10} {'RSI':>6}")
    print("-" * 65)
    for idx, row in shifts.iterrows():
        print(
            f"{str(idx)[:19]:<22} "
            f"{row['shift_type']:<14} "
            f"{row['close']:>10.2f} "
            f"{row['momentum_score']:>10.3f} "
            f"{row['rsi']:>6.1f}"
        )


def print_backtest_results(results):
    """Print comparison table."""
    print(f"\n{'Strategy':<20} {'Return':>10} {'Sharpe':>8} {'Max DD':>10} {'Trades':>8} {'Win%':>8}")
    print("-" * 68)
    for key in ["fast", "slow", "bnh"]:
        _, stats = results[key]
        print(
            f"{stats['label']:<20} "
            f"{stats['total_return']:>10} "
            f"{stats['sharpe_ratio']:>8} "
            f"{stats['max_drawdown']:>10} "
            f"{stats['num_trades']:>8} "
            f"{stats['win_rate']:>8}"
        )

    # Edge calculation
    fast_ret = results["fast"][1]["total_return_raw"]
    slow_ret = results["slow"][1]["total_return_raw"]
    edge = (fast_ret - slow_ret) * 100
    print(f"\n  Fast momentum edge over slow trader: {edge:+.2f} percentage points")


def plot_results(df, results):
    """Save charts to file (no display needed)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
        fig.suptitle("GOOGL Momentum Detection — Fast vs Slow Traders", fontsize=14, fontweight="bold")

        # 1) Price + EMAs + signals
        ax = axes[0]
        ax.plot(df.index, df["close"], "k-", linewidth=1.2, label="Close")
        ax.plot(df.index, df["ema_fast"], "b--", linewidth=0.8, label="EMA-5 (fast)")
        ax.plot(df.index, df["ema_slow"], "r--", linewidth=0.8, label="EMA-13 (slow)")

        buys = df[df["signal"] == 1]
        sells = df[df["signal"] == -1]
        ax.scatter(buys.index, buys["close"], marker="^", c="green", s=80, zorder=5, label="Buy")
        ax.scatter(sells.index, sells["close"], marker="v", c="red", s=80, zorder=5, label="Sell")
        ax.set_ylabel("Price ($)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title("Price Action & Signals")

        # 2) MACD
        ax = axes[1]
        ax.bar(df.index, df["macd_hist"], color=np.where(df["macd_hist"] >= 0, "green", "red"),
               alpha=0.6, width=0.8, label="MACD Histogram")
        ax.plot(df.index, df["macd"], "b-", linewidth=0.8, label="MACD")
        ax.plot(df.index, df["macd_signal"], "r-", linewidth=0.8, label="Signal")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_ylabel("MACD")
        ax.legend(loc="upper left", fontsize=8)

        # 3) RSI + Momentum Score
        ax = axes[2]
        ax.plot(df.index, df["rsi"], "purple", linewidth=1, label="RSI(14)")
        ax.axhline(70, color="red", linestyle="--", linewidth=0.5)
        ax.axhline(30, color="green", linestyle="--", linewidth=0.5)
        ax.fill_between(df.index, 30, 70, alpha=0.05, color="gray")
        ax2 = ax.twinx()
        ax2.plot(df.index, df["momentum_score"], "orange", linewidth=1.2, label="Composite Score")
        ax2.axhline(0.25, color="green", linestyle=":", linewidth=0.5)
        ax2.axhline(-0.25, color="red", linestyle=":", linewidth=0.5)
        ax.set_ylabel("RSI")
        ax2.set_ylabel("Momentum Score")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)

        # 4) Equity curves
        ax = axes[3]
        for key, color in [("fast", "green"), ("slow", "red"), ("bnh", "blue")]:
            equity, stats = results[key]
            ax.plot(equity.index, equity.values, color=color, linewidth=1.2,
                    label=f"{stats['label']} ({stats['total_return']})")
        ax.set_ylabel("Equity (starting $1)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title("Strategy Comparison")

        plt.tight_layout()
        outpath = "stock_momentum/googl_momentum.png"
        plt.savefig(outpath, dpi=150)
        print(f"\n  Chart saved to: {outpath}")
        plt.close()

    except Exception as e:
        print(f"\n  Could not generate chart: {e}")


def main():
    parser = argparse.ArgumentParser(description="GOOGL Momentum Detection")
    parser.add_argument("--days", type=int, default=60, help="Days of history to fetch")
    parser.add_argument("--plot", action="store_true", default=True, help="Generate chart")
    args = parser.parse_args()

    # --- Fetch data ---
    print_header("Fetching GOOGL Trading Data")
    df = fetch_google_stock(days=args.days)
    print(f"  Fetched {len(df)} daily bars")
    print(f"  Date range: {df.index[0]} to {df.index[-1]}")
    print(f"  Latest close: ${df['close'].iloc[-1]:.2f}")
    print_price_table(df)

    # --- Compute indicators ---
    print_header("Computing Momentum Indicators")
    df = add_all_indicators(df)
    print("  Indicators: MACD, RSI, EMA crossover, ROC, Bollinger Bands, Volume Momentum")

    # --- Generate signals ---
    print_header("Generating Trading Signals")
    df = generate_signals(df)
    print_momentum_table(df)

    # --- Momentum changes ---
    print_header("Momentum Change Points (Where We Beat Slow Traders)")
    shifts = detect_momentum_changes(df)
    print_momentum_changes(shifts)

    # --- Backtest ---
    print_header("Backtest: Fast Momentum vs Slow SMA Trader vs Buy & Hold")
    results = run_backtest(df)
    print_backtest_results(results)

    # --- Current signal ---
    print_header("Current Market Assessment")
    latest = df.iloc[-1]
    print(f"  Latest close:     ${latest['close']:.2f}")
    print(f"  Momentum score:   {latest['momentum_score']:.3f}")
    print(f"  RSI:              {latest['rsi']:.1f}")
    print(f"  MACD histogram:   {latest['macd_hist']:.4f}")
    print(f"  Volume momentum:  {latest['vol_momentum']:.2f}")
    sig = {1: "BUY", -1: "SELL", 0: "HOLD"}.get(int(latest["signal"]), "HOLD")
    print(f"  Current signal:   ** {sig} **")

    if latest["momentum_score"] > 0 and latest["momentum_score"] < 0.25:
        print("  Note: Momentum is positive but weak — watch for confirmation")
    elif latest["momentum_score"] < 0 and latest["momentum_score"] > -0.25:
        print("  Note: Momentum is negative but weak — not a strong sell")

    # --- Plot ---
    if args.plot:
        plot_results(df, results)

    print("\n  Disclaimer: This is for educational purposes only — not financial advice.\n")


if __name__ == "__main__":
    main()
