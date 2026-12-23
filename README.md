# Next-Day Stock Price Prediction

[![tests](https://github.com/ismail-hasan-tanjer/stock-market-price-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ismail-hasan-tanjer/stock-market-price-prediction/actions/workflows/tests.yml)

A Streamlit app that downloads daily prices, trains a linear regression to predict the next day's close, and compares it with a naive forecast. It also forecasts how much the price may swing the next day.

## Results

The naive forecast says tomorrow's close will equal today's. It beats the model on all three stocks tested:

| Stock | Model MAE | Naive MAE | Model R² | Naive R² |
|---|---|---|---|---|
| AAPL | $3.31 | **$3.20** | 0.984 | **0.985** |
| MSFT | $6.25 | **$6.19** | 0.971 | **0.972** |
| KO | $0.683 | **$0.676** | 0.991 | 0.991 |

The model guesses the direction of the move on 44% to 49% of days, no better than a coin flip.

An R² of 0.98 looks impressive, but prices change little from one day to the next, so repeating today's price scores just as well. Without the baseline, the model would look far better than it is.

Trained on daily prices from January 2020, tested on the newest 20% of days (341 days, August 2025 to December 2026).

### Does it hold in other periods?

`backtest.py` repeats the test over eight consecutive periods, training only on earlier days each time. It also tries a second model that predicts the daily return instead of the price.

![Error of both models relative to the naive forecast in eight periods for AAPL, MSFT and KO](backtest.png)

Across the three stocks and eight periods, the price model beats the naive forecast in 1 of 24 tests and the return model in 2 of 24, each time by about 1% or less. Daily prices and volume alone do not give a usable edge here.

### What can be predicted: volatility

Price moves are close to random, but calm and nervous periods tend to last. `volatility.py` predicts how much the price will swing tomorrow, measured from the daily high and low, with a linear model on the volatility of the last day, week and month (a HAR model).

| Stock | Model error | 22-day average | Today's value | Periods where the model beats both |
|---|---|---|---|---|
| AAPL | **0.392** | 0.424 | 0.490 | 8 of 8 |
| MSFT | **0.367** | 0.394 | 0.470 | 8 of 8 |
| KO | **0.254** | 0.265 | 0.317 | 7 of 8 |

Errors are mean absolute errors in percentage points of daily volatility, averaged over eight walk-forward periods.

![Volatility forecast error in eight periods for AAPL, MSFT and KO](volatility.png)

The model beats both simple forecasts in 23 of 24 tests. The gain over the 22-day average is modest, 4% to 8%. It says how large tomorrow's move may be, not its direction. The app shows this forecast for any ticker, next to its past error.

## Method

- **Features:** open, high, low, close, volume, 20- and 50-day moving averages, and 14-day RSI.
- **Scaling:** features are standardised. Without this, the huge volume numbers made the solver discard most price features, and the AAPL error rose from $3.31 to $5.17.
- **Split:** by time. The model never trains on days after the ones it is tested on.

## Run it

```sh
pip install -r requirements.txt
python -m streamlit run app.py
```

Pick a ticker and date range in the sidebar. To repeat the backtests and run the tests:

```sh
python backtest.py AAPL MSFT KO
python volatility.py AAPL MSFT KO
python -m unittest
```

## Files

| File | Contents |
|---|---|
| `app.py` | Streamlit interface and data download |
| `model.py` | Features, training and evaluation |
| `backtest.py` | Walk-forward test over eight periods |
| `volatility.py`, `volatility.json` | Volatility forecast and its scores |
| `test_project.py` | Unit tests, run on every push |

## Next steps

- Add information beyond price history, such as earnings dates or market indices.

For learning only, not investment advice.
