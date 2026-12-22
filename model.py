"""Features, training and evaluation for next-day closing price prediction."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Open", "High", "Low", "Close", "Volume", "SMA20", "SMA50", "RSI"]


def add_technical_indicators(df):
    """Add 20- and 50-day moving averages and a 14-day RSI."""
    df = df.copy()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    change = df["Close"].diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = (-change.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)
    return df


def make_model():
    """Linear regression on standardised features.

    Volume is millions of times larger than the other features. Without scaling,
    the solver treats most of the price features as redundant and drops them.
    """
    return make_pipeline(StandardScaler(), LinearRegression())


def train_and_evaluate(prices, test_size=0.2):
    """Train on the older days, test on the newest ones.

    Returns the test results and scores for the model and for a naive baseline
    that predicts tomorrow's close to equal today's.
    """
    df = add_technical_indicators(prices)
    df["Target"] = df["Close"].shift(-1)
    df = df.dropna()
    split = int(len(df) * (1 - test_size))
    train, test = df.iloc[:split], df.iloc[split:]

    model = make_model().fit(train[FEATURES], train["Target"])
    results = test[["Close", "Target"]].rename(columns={"Close": "Naive", "Target": "Actual"})
    results["Predicted"] = model.predict(test[FEATURES])

    def scores(column):
        return {
            "MAE": mean_absolute_error(results["Actual"], results[column]),
            "RMSE": root_mean_squared_error(results["Actual"], results[column]),
            "R2": r2_score(results["Actual"], results[column]),
        }

    # Share of days on which the model got the direction of the move right.
    predicted_move = np.sign(results["Predicted"] - results["Naive"])
    actual_move = np.sign(results["Actual"] - results["Naive"])
    direction = float((predicted_move == actual_move).mean())
    always_up = float((actual_move > 0).mean())
    return results, {"Linear Regression": scores("Predicted"), "Naive (today's close)": scores("Naive")}, direction, always_up
