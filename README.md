# Next-Day Stock Price Prediction

A Streamlit app that downloads daily prices, trains a linear regression to predict the next day's close, and compares it with a naive forecast.

## Results

The naive forecast says tomorrow's close will equal today's. It beats the model on all three stocks tested:

| Stock | Model MAE | Naive MAE | Model R² | Naive R² |
|---|---|---|---|---|
| AAPL | $5.17 | **$3.20** | 0.969 | **0.985** |
| MSFT | $7.13 | **$6.19** | 0.964 | **0.972** |
| KO | $0.76 | **$0.68** | 0.990 | **0.991** |

The model guesses the direction of the move on 48% to 55% of days, close to a coin flip.

An R² of 0.97 looks impressive, but prices change little from one day to the next, so repeating today's price scores just as well. Without the baseline, the model would look far better than it is.

Trained on daily prices from January 2020, tested on the newest 20% of days (341 days, August 2025 to December 2026).

## Method

- **Features:** open, high, low, close, volume, 20- and 50-day moving averages, and 14-day RSI.
- **Split:** by time. The model never trains on days after the ones it is tested on.

## Run it

```sh
pip install -r requirements.txt
python -m streamlit run app.py
```

Pick a ticker and date range in the sidebar.

## Files

| File | Contents |
|---|---|
| `app.py` | Streamlit interface and data download |
| `model.py` | Features, training and evaluation |

## Next steps

- Predict returns instead of prices.
- Test over several time windows instead of one.

For learning only, not investment advice.
