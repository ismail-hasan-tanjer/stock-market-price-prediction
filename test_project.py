"""Quick checks on made-up prices, no download needed. Run: python -m unittest"""
import unittest

import numpy as np
import pandas as pd

import backtest
import volatility
from model import add_technical_indicators, train_and_evaluate


def fake_prices(n=400):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": rng.integers(1e6, 2e6, n)},
                        index=pd.bdate_range("2020-01-01", periods=n))


class StockTests(unittest.TestCase):
    def test_indicators_use_only_past_prices(self):
        prices = fake_prices()
        changed = prices.copy()
        changed.iloc[300:] *= 2
        pd.testing.assert_frame_equal(add_technical_indicators(prices).iloc[:300],
                                      add_technical_indicators(changed).iloc[:300])

    def test_naive_forecast_is_todays_close(self):
        prices = fake_prices()
        results, *_ = train_and_evaluate(prices)
        self.assertTrue((results["Naive"] == prices.loc[results.index, "Close"]).all())
        self.assertTrue((results["Actual"] == prices["Close"].shift(-1).loc[results.index]).all())

    def test_volatility_table_uses_only_past_prices(self):
        prices = fake_prices()
        changed = prices.copy()
        changed["High"] = changed["High"].where(np.arange(len(prices)) < 300, changed["High"] * 1.05)
        columns = ["Day", "Week", "Month", "Today", "Average22"]
        day = prices.index[299]
        pd.testing.assert_series_equal(volatility.make_table(prices).loc[day, columns],
                                       volatility.make_table(changed).loc[day, columns])

    def test_forecast_uses_the_newest_day_and_ignores_price_level(self):
        prices = fake_prices()
        forecast = volatility.forecast_next(prices)
        columns = ["Open", "High", "Low", "Close"]
        scaled = prices.copy()
        scaled[columns] *= 10
        self.assertAlmostEqual(volatility.forecast_next(scaled), forecast)
        nervous = prices.copy()
        nervous.iloc[-1, nervous.columns.get_loc("High")] *= 1.05
        self.assertNotAlmostEqual(volatility.forecast_next(nervous), forecast)

    def test_both_backtests_return_every_window(self):
        self.assertEqual(len(backtest.walk_forward(fake_prices(), windows=4)), 4)
        self.assertEqual(len(volatility.walk_forward(fake_prices(), windows=4)), 4)


if __name__ == "__main__":
    unittest.main()
