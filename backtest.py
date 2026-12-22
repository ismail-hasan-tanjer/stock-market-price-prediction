"""Walk-forward test: does the model beat a naive forecast in any period?

Each window trains on all earlier days and tests on the next block of days.
Two versions of the model are compared with "tomorrow's close equals today's":
one predicts the price itself, the other predicts the daily return.

Usage: python backtest.py [TICKER ...]
"""
import sys

import matplotlib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.model_selection import TimeSeriesSplit

from model import FEATURES, add_technical_indicators, make_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

START, END = "2020-01-01", "2026-12-22"
WINDOWS = 8


def return_features(df):
    """Features on a comparable scale, whatever the price level."""
    return pd.DataFrame({
        "Return1": df["Close"].pct_change(),
        "Return5": df["Close"].pct_change(5),
        "ToSMA20": df["Close"] / df["SMA20"] - 1,
        "ToSMA50": df["Close"] / df["SMA50"] - 1,
        "RSI": df["RSI"] / 100,
        "Range": (df["High"] - df["Low"]) / df["Close"],
        "VolumeChange": np.log(df["Volume"] / df["Volume"].rolling(20).mean()),
    })


def walk_forward(prices, windows=WINDOWS):
    """Mean absolute error of each method in each test window."""
    df = add_technical_indicators(prices)
    df["Target"] = df["Close"].shift(-1)
    changes = return_features(df)
    keep = df[FEATURES + ["Target"]].notna().all(axis=1) & changes.notna().all(axis=1)
    df, changes = df[keep], changes[keep]
    next_return = df["Target"] / df["Close"] - 1

    rows = []
    # gap=1: the last training target would otherwise be the first test day's close.
    for train, test in TimeSeriesSplit(n_splits=windows, gap=1).split(df):
        actual, today = df["Target"].iloc[test], df["Close"].iloc[test]
        price_model = make_model().fit(df[FEATURES].iloc[train], df["Target"].iloc[train])
        return_model = make_model().fit(changes.iloc[train], next_return.iloc[train])
        by_price = price_model.predict(df[FEATURES].iloc[test])
        by_return = today * (1 + return_model.predict(changes.iloc[test]))
        rows.append({
            "Start": df.index[test[0]].date(),
            "Naive": (actual - today).abs().mean(),
            "Price model": (actual - by_price).abs().mean(),
            "Return model": (actual - by_return).abs().mean(),
        })
    return pd.DataFrame(rows)


def main(tickers):
    fig, axes = plt.subplots(1, len(tickers), figsize=(4.2 * len(tickers), 3.6),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, ticker in zip(axes[0], tickers):
        prices = yf.download(ticker, start=START, end=END, progress=False)
        prices.columns = prices.columns.get_level_values(0)
        result = walk_forward(prices)
        print(f"\n{ticker}: {len(prices)} days")
        print(result.round(3).to_string(index=False))
        for name, color in [("Price model", "#c2410c"), ("Return model", "#1d4ed8")]:
            ratio = result[name] / result["Naive"]
            print(f"{name}: average error {ratio.mean():.3f}x naive, "
                  f"better in {(ratio < 1).sum()} of {len(ratio)} windows")
            ax.plot(result["Start"], ratio, marker="o", color=color, label=name)
        ax.axhline(1, color="#444444", linestyle="--", label="Naive forecast")
        ax.set_title(ticker)
        ax.tick_params(axis="x", rotation=45)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Error relative to naive\n(below 1 is better)")
    axes[0][-1].legend(frameon=False)
    fig.savefig("backtest.png", dpi=150)


if __name__ == "__main__":
    main([t.upper() for t in sys.argv[1:]] or ["AAPL", "MSFT", "KO"])
