import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from model import train_and_evaluate

MIN_DAYS = 200


@st.cache_data(show_spinner="Downloading prices...")
def fetch_data(ticker, start_date, end_date):
    """Download daily prices from Yahoo Finance."""
    df = yf.download(ticker, start=start_date, end=end_date)
    # Recent yfinance versions return (field, ticker) columns; keep the field name only.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def plot_results(results):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=results.index, y=results["Actual"], mode="lines", name="Actual"))
    fig.add_trace(go.Scatter(x=results.index, y=results["Predicted"], mode="lines", name="Predicted"))
    fig.update_layout(title="Next-day close: actual and predicted",
                      xaxis_title="Date of prediction", yaxis_title="Price")
    return fig


def main():
    st.title("Next-Day Stock Price Prediction")
    st.write("Linear regression on daily prices, compared with a naive forecast. "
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

    results, scores, direction, always_up = train_and_evaluate(prices)
    st.subheader("Scores on the newest 20% of days")
    st.dataframe(pd.DataFrame(scores).T.round(3))
    st.write(f"Direction guessed correctly: {direction:.1%} of days. "
             f"Always guessing \"up\" would score {always_up:.1%}.")

    st.plotly_chart(plot_results(results))
    st.subheader("Test predictions")
    st.dataframe(results)


if __name__ == "__main__":
    main()
