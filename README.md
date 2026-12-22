# Next-Day Stock Price Prediction

A Streamlit app that downloads daily prices, trains a linear regression to predict the next day's close, and compares it with a naive forecast.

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

## Method

- **Features:** open, high, low, close, volume, 20- and 50-day moving averages, and 14-day RSI.
- **Scaling:** features are standardised. Without this, the huge volume numbers made the solver discard most price features, and the AAPL error rose from $3.31 to $5.17.
- **Split:** by time. The model never trains on days after the ones it is tested on.

## Run it

```sh
pip install -r requirements.txt
python -m streamlit run app.py
```

Pick a ticker and date range in the sidebar. To repeat the backtest:

```sh
python backtest.py AAPL MSFT KO
```

## Files

| File | Contents |
|---|---|
| `app.py` | Streamlit interface and data download |
| `model.py` | Features, training and evaluation |
| `backtest.py` | Walk-forward test over eight periods |

## Next steps

- Add information beyond price history, such as earnings dates or market indices.
- Predict volatility, which is usually easier to forecast than direction.

For learning only, not investment advice.
