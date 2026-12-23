import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import volatility
from model import train_and_evaluate

MIN_DAYS = 200


@st.cache_data(show_spinner="Downloading prices...")
def fetch_data(ticker, start_date, end_date):
    """Download daily prices from Yahoo Finance."""
    df = yf.download(ticker, start=start_date, end=end_date)
    # Recent yfinance versions return (field, ticker) columns; keep the field name only.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    # Yahoo sometimes adds a last row without prices.
    return df.dropna()


def plot_results(results):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=results.index, y=results["Actual"], mode="lines", name="Actual"))
    fig.add_trace(go.Scatter(x=results.index, y=results["Predicted"], mode="lines", name="Predicted"))
    fig.update_layout(title="Next-day close: actual and predicted",
                      xaxis_title="Date of prediction", yaxis_title="Price")
    return fig


def show_volatility(prices):
    """Forecast for the next trading day, and how the method did in the past."""
    st.subheader("How much could it move next?")
    last_close = float(prices["Close"].iloc[-1])
    spread = volatility.forecast_next(prices) * volatility.RANGE_FACTOR
    usual = volatility.daily_volatility(prices).tail(22).mean() * volatility.RANGE_FACTOR
    left, right = st.columns(2)
    left.metric("Expected gap between high and low", f"{spread:.2f}%",
                help="Forecast for the trading day after the last one shown above.")
    right.metric("Average of the last 22 days", f"{usual:.2f}%")
    st.write(f"At the last close of {last_close:,.2f}, that is a gap of about "
             f"{last_close * spread / 100:,.2f} between the day's high and low. "
             "It says how large the move may be, not its direction.")
    st.caption("If the market is still open, the last day is incomplete and the forecast is too low.")

    result = volatility.walk_forward(prices)
    errors = result[["Model", "22-day average", "Today's value"]]
    st.write(f"Average volatility error over {len(result)} past periods, in percentage points "
             "(lower is better):")
    st.dataframe(errors.mean().round(3).rename("Error").to_frame())
    best_simple = errors[["22-day average", "Today's value"]].min(axis=1)
    st.write(f"The model beat both simple forecasts in {(errors['Model'] < best_simple).sum()} "
             f"of {len(result)} periods.")


def main():
    st.title("Next-Day Stock Price Prediction")
    st.write("Predicts the next close and how much the price may swing, and compares both "
             "with simple forecasts. "
             "For learning only, not investment advice.")

    ticker = st.sidebar.text_input("Stock ticker", value="AAPL").strip().upper()
    start_date = st.sidebar.date_input("Start date", datetime.date(2020, 1, 1))
    end_date = st.sidebar.date_input("End date", datetime.date.today())
    if len(ticker.replace(",", " ").split()) != 1:
        st.error("Enter one stock ticker, for example AAPL.")
        return
    if start_date >= end_date:
        st.error("End date must be after the start date.")
        return

    prices = fetch_data(ticker, start_date, end_date)
    if len(prices) < MIN_DAYS:
        st.error(f"Only {len(prices)} trading days found for {ticker}. "
                 f"Check the ticker or choose a range with at least {MIN_DAYS}.")
        return

    st.subheader("Latest prices")
    st.dataframe(prices.tail())

    show_volatility(prices)

    results, scores, direction, always_up = train_and_evaluate(prices)
    st.subheader("Price prediction: scores on the newest 20% of days")
    st.dataframe(pd.DataFrame(scores).T.round(3))
    st.write(f"Direction guessed correctly: {direction:.1%} of days. "
             f"Always guessing \"up\" would score {always_up:.1%}.")

    st.plotly_chart(plot_results(results))
    st.subheader("Test predictions")
    st.dataframe(results)


if __name__ == "__main__":
    main()
