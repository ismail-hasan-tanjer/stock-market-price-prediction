"""Walk-forward test: can tomorrow's volatility be predicted, even if the price cannot?

Volatility is measured from each day's high and low (the Parkinson estimator).
A linear model on the last day, week and month of volatility (a HAR model) is
compared with two simple forecasts: today's value, and the 22-day average.

Usage: python volatility.py [TICKER ...]
Writes volatility.json and volatility.png.
"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from backtest import END, START, WINDOWS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURES = ["Day", "Week", "Month"]
# Parkinson volatility times this number is the day's high-low range.
RANGE_FACTOR = np.sqrt(4 * np.log(2))


def daily_volatility(prices):
    """Parkinson volatility of each day, in percent."""
    spread = np.log(prices["High"] / prices["Low"])
    return 100 * spread / RANGE_FACTOR


def make_table(prices):
    """Features known at today's close, and tomorrow's volatility as the target.

    The newest day has no target yet, so its target is blank.
    """
    vol = daily_volatility(prices)
    log_vol = np.log(vol.clip(lower=0.01))
    return pd.DataFrame({
        "Day": log_vol,
        "Week": log_vol.rolling(5).mean(),
        "Month": log_vol.rolling(22).mean(),
        "Today": vol,
        "Average22": vol.rolling(22).mean(),
        "Target": vol.shift(-1),
    }).dropna(subset=FEATURES)


def fit_model(table):
    # Fitting the log predicts the median, which is what mean absolute error rewards.
    return LinearRegression().fit(table[FEATURES], np.log(table["Target"].clip(lower=0.01)))


def forecast_next(prices):
    """Volatility forecast, in percent, for the trading day after the last row."""
    table = make_table(prices)
    model = fit_model(table.dropna())
    return float(np.exp(model.predict(table[FEATURES].iloc[[-1]]))[0])


def walk_forward(prices, windows=WINDOWS):
    """Mean absolute error of each forecast in each test window."""
    df = make_table(prices).dropna()
    rows = []
    # gap=1: the last training target would otherwise be the first test day's value.
    for train, test in TimeSeriesSplit(n_splits=windows, gap=1).split(df):
        old, new = df.iloc[train], df.iloc[test]
        forecast = np.exp(fit_model(old).predict(new[FEATURES]))
        rows.append({
            "Start": str(new.index[0].date()),
            "Today's value": float((new["Target"] - new["Today"]).abs().mean()),
            "22-day average": float((new["Target"] - new["Average22"]).abs().mean()),
            "Model": float((new["Target"] - forecast).abs().mean()),
        })
    return pd.DataFrame(rows)


def main(tickers):
    report = {}
    fig, axes = plt.subplots(1, len(tickers), figsize=(4.2 * len(tickers), 3.6),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, ticker in zip(axes[0], tickers):
        prices = yf.download(ticker, start=START, end=END, progress=False)
        prices.columns = prices.columns.get_level_values(0)
        result = walk_forward(prices)
        best_simple = result[["Today's value", "22-day average"]].min(axis=1)
        report[ticker] = {
            "mean_error": result.drop(columns="Start").mean().round(4).to_dict(),
            "windows": len(result),
            "model_beats_both": int((result["Model"] < best_simple).sum()),
            "by_window": result.round(4).to_dict(orient="records"),
        }
        for name, color in [("Today's value", "#64748b"), ("22-day average", "#c2410c"),
                            ("Model", "#1d4ed8")]:
            ax.plot(pd.to_datetime(result["Start"]), result[name], marker="o", color=color, label=name)
        ax.set_title(ticker)
        ax.tick_params(axis="x", rotation=45)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Mean absolute error\n(percentage points)")
    axes[0][-1].legend(frameon=False)
    fig.savefig("volatility.png", dpi=150)
    with open("volatility.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: {a: b for a, b in v.items() if a != "by_window"}
                      for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main([t.upper() for t in sys.argv[1:]] or ["AAPL", "MSFT", "KO"])
