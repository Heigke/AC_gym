"""
Signal generator — combines multiple indicators into composite
buy/sell signals. The goal: detect momentum shifts early, before
slow-moving-average traders react.
"""
import pandas as pd
import numpy as np


def generate_signals(df):
    """
    Score each bar from -1 (strong sell) to +1 (strong buy) using a
    weighted ensemble of fast indicators.

    Strategy to beat slow traders:
    - We use SHORT-period indicators (fast EMAs, 3-bar ROC, fast RSI)
    - Slow traders typically rely on 20/50-day crossovers and 14-day RSI
    - We react to momentum shifts ~3-5 bars earlier

    Returns the DataFrame with added signal columns.
    """
    scores = pd.DataFrame(index=df.index)

    # --- Signal 1: EMA crossover (fast 5/13 vs slow traders' 20/50) ---
    # Already computed — each crossover event is a strong signal
    scores["ema_score"] = 0.0
    scores.loc[df["ema_cross"] == 1, "ema_score"] = 1.0
    scores.loc[df["ema_cross"] == -1, "ema_score"] = -1.0
    # Also use distance between fast/slow EMA as continuous momentum
    ema_spread = (df["ema_fast"] - df["ema_slow"]) / df["close"]
    scores["ema_spread_score"] = np.clip(ema_spread * 50, -1, 1)

    # --- Signal 2: MACD histogram momentum ---
    # Positive histogram = bullish momentum, negative = bearish
    macd_norm = df["macd_hist"] / df["close"].rolling(10).std().replace(0, np.nan)
    scores["macd_score"] = np.clip(macd_norm, -1, 1)

    # --- Signal 3: RSI momentum ---
    # RSI > 60 trending up = bullish, RSI < 40 trending down = bearish
    # We also detect RSI reversals from extremes (contrarian at boundaries)
    rsi_centered = (df["rsi"] - 50) / 50  # -1 to +1 range
    scores["rsi_score"] = np.clip(rsi_centered, -1, 1)

    # RSI reversal: if RSI was oversold (<30) and now rising = early buy
    rsi_rising = df["rsi"].diff(2) > 5
    rsi_falling = df["rsi"].diff(2) < -5
    scores["rsi_reversal"] = 0.0
    scores.loc[(df["rsi"] < 35) & rsi_rising, "rsi_reversal"] = 1.0
    scores.loc[(df["rsi"] > 65) & rsi_falling, "rsi_reversal"] = -1.0

    # --- Signal 4: Rate of change (3-bar) — pure price momentum ---
    roc_norm = df["roc"] / df["roc"].rolling(10).std().replace(0, np.nan)
    scores["roc_score"] = np.clip(roc_norm, -1, 1)

    # --- Signal 5: Bollinger Band position ---
    # Below lower band and bouncing = buy, above upper and failing = sell
    bb_score = (df["bb_pctb"] - 0.5) * 2  # -1 to +1
    scores["bb_score"] = np.clip(bb_score, -1, 1)

    # --- Signal 6: Volume confirmation ---
    # Rising volume confirms the move direction
    vol_conf = df["vol_momentum"] - 1  # positive = accelerating vol
    price_dir = np.sign(df["close"].diff())
    scores["vol_score"] = np.clip(vol_conf * price_dir * 2, -1, 1)

    # --- Composite weighted score ---
    weights = {
        "ema_score": 0.10,
        "ema_spread_score": 0.15,
        "macd_score": 0.20,
        "rsi_score": 0.10,
        "rsi_reversal": 0.15,
        "roc_score": 0.15,
        "bb_score": 0.05,
        "vol_score": 0.10,
    }

    composite = pd.Series(0.0, index=df.index)
    for col, w in weights.items():
        composite += scores[col].fillna(0) * w

    df["momentum_score"] = composite

    # Generate discrete signals with threshold
    df["signal"] = 0  # 0 = hold
    df.loc[composite > 0.25, "signal"] = 1   # buy
    df.loc[composite < -0.25, "signal"] = -1  # sell

    # Detect momentum CHANGE points — these are the key edges
    df["momentum_shift"] = df["signal"].diff().fillna(0)
    # +2 = shifted from sell to buy, -2 = shifted from buy to sell
    # +1/-1 = shifted from hold

    return df


def detect_momentum_changes(df):
    """
    Extract the specific bars where momentum changed direction.
    These are the actionable trading signals.
    """
    shifts = df[df["momentum_shift"] != 0].copy()
    shifts["shift_type"] = shifts["momentum_shift"].map(
        lambda x: "BUY_SIGNAL" if x > 0 else "SELL_SIGNAL"
    )
    return shifts
