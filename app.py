from flask import Flask, render_template, request
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from yahooquery import search

from flask import jsonify

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from sklearn.ensemble import ExtraTreesRegressor

app = Flask(__name__)

import os

STATIC_DIR = os.path.join(app.root_path, "static")
os.makedirs(STATIC_DIR, exist_ok=True)



def create_features(data):
    data = data.copy()

    data["MA_7"] = data["Close"].rolling(window=7).mean()
    data["MA_14"] = data["Close"].rolling(window=14).mean()
    data["MA_30"] = data["Close"].rolling(window=30).mean()

    data["EMA_7"] = data["Close"].ewm(span=7, adjust=False).mean()
    data["EMA_14"] = data["Close"].ewm(span=14, adjust=False).mean()

    data["Lag_1"] = data["Close"].shift(1)
    data["Lag_2"] = data["Close"].shift(2)
    data["Lag_3"] = data["Close"].shift(3)
    data["Lag_7"] = data["Close"].shift(7)

    data["Daily_Return"] = data["Close"].pct_change()
    data["Volatility_7"] = data["Daily_Return"].rolling(window=7).std()

    data["High_Low_Diff"] = data["High"] - data["Low"]
    data["Open_Close_Diff"] = data["Open"] - data["Close"]

    data["Target"] = data["Close"].shift(-1)

    data = data.dropna()
    return data


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    stock_symbol = request.form["stock"].strip().upper()
    


    if not stock_symbol:
        return render_template("index.html", error="Please select a stock from suggestions.")

    data = yf.download(stock_symbol, period="5y", interval="1d", auto_adjust=True)

    if data.empty:
        return render_template("index.html", error="Invalid stock symbol or data not found.")
    
    ticker = yf.Ticker(stock_symbol)

    try:
        # Try to get latest price
        current_price = round(float(ticker.fast_info["last_price"]), 2)

    # Get latest available trading date
        hist = ticker.history(period="5d", interval="1d")
        last_available_date = hist.index[-1].strftime("%d-%m-%Y")

    except:
        # Fallback if fast_info fails
        current_price = round(float(data["Close"].iloc[-1]), 2)
        last_available_date = data.index[-1].strftime("%d-%m-%Y")

    data = data[["Open", "High", "Low", "Close", "Volume"]]

    data = create_features(data)   # this MUST come before features and X

    features = [
        "Open", "High", "Low", "Close", "Volume",
        "MA_7", "MA_14", "MA_30",
        "EMA_7", "EMA_14",
        "Lag_1", "Lag_2", "Lag_3", "Lag_7",
        "Daily_Return", "Volatility_7",
        "High_Low_Diff", "Open_Close_Diff"
    ]

    X = data[features]
    y = data["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42
        )
    }

    results = []
    predictions_for_graph = {}

    best_model_name = None
    best_model = None
    best_accuracy = -999

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)

        mape = np.mean(np.abs((y_test - pred) / y_test)) * 100
        accuracy = max(0, 100 - mape)

        results.append({
            "model": name,
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
            "accuracy": round(accuracy, 2)
        })

        predictions_for_graph[name] = pred

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name
            best_model = model

    
    # Next 7 trading days prediction
    future_predictions = []

    current_date = pd.to_datetime(last_available_date, dayfirst=True)

    future_dates = pd.bdate_range(
        start=current_date + pd.Timedelta(days=1),
        periods=7
    )

    last_values = data.iloc[-1].copy()

    last_values["Close"] = current_price
    last_values["Open"] = current_price
    last_values["High"] = current_price
    last_values["Low"] = current_price

    day_labels = [
        "Tomorrow",
        "2nd Trading Day",
        "3rd Trading Day",
        "4th Trading Day",
        "5th Trading Day",
        "6th Trading Day",
        "7th Trading Day"
    ]

    recent_closes = [float(x) for x in data["Close"].tail(29).values]
    recent_closes.append(float(current_price))

    for i in range(7):
        input_data = pd.DataFrame([{
            "Open": float(last_values["Open"]),
        "High": float(last_values["High"]),
        "Low": float(last_values["Low"]),
        "Close": float(last_values["Close"]),
        "Volume": float(last_values["Volume"]),

        "MA_7": float(np.mean(recent_closes[-7:])),
        "MA_14": float(np.mean(recent_closes[-14:])),
        "MA_30": float(np.mean(recent_closes[-30:])),

        "EMA_7": float(pd.Series(recent_closes).ewm(span=7, adjust=False).mean().iloc[-1]),
        "EMA_14": float(pd.Series(recent_closes).ewm(span=14, adjust=False).mean().iloc[-1]),

        "Lag_1": float(recent_closes[-1]),
        "Lag_2": float(recent_closes[-2]),
        "Lag_3": float(recent_closes[-3]),
        "Lag_7": float(recent_closes[-7]),

        "Daily_Return": float((recent_closes[-1] - recent_closes[-2]) / recent_closes[-2]),
        "Volatility_7": float(pd.Series(recent_closes).pct_change().tail(7).std()),

        "High_Low_Diff": float(last_values["High"] - last_values["Low"]),
        "Open_Close_Diff": float(last_values["Open"] - last_values["Close"])
    }])

        next_price = float(np.ravel(best_model.predict(input_data))[0])

        future_predictions.append({
            "day": day_labels[i],
            "date": future_dates[i].strftime("%d-%m-%Y"),
            "price": round(float(next_price), 2)
        })

        recent_closes.append(float(next_price))

        last_values["Open"] = float(next_price)
        last_values["High"] = float(next_price)
        last_values["Low"] = float(next_price)
        last_values["Close"] = float(next_price)

    safe_stock = stock_symbol.replace(".", "_").replace("-", "_")

# Stock history graph
    plt.figure(figsize=(12, 6))

# Historical data (last 100 days)
    historical_dates = data.index[-100:]
    historical_prices = data["Close"].tail(100)

    plt.plot(
        historical_dates,
        historical_prices,
        label="Historical Price",
        linewidth=2
    )

    # Predicted future prices
    future_dates_plot = future_dates
    future_dates_plot = [pd.to_datetime(p["date"], dayfirst=True) for p in future_predictions]
    future_prices_plot = [p["price"] for p in future_predictions]

    plt.plot(
        future_dates_plot,
        future_prices_plot,
        marker="o",
        linestyle="--",
        linewidth=2,
        label="Predicted Price"
    )
# Highlight predicted area
    plt.axvspan(
        future_dates_plot[0],
        future_dates_plot[-1],
        alpha=0.2,
        label="Prediction Period"
    )

# Vertical line where prediction starts
    plt.axvline(
        x=future_dates_plot[0],
        linestyle=":",
        linewidth=2,
        label="Prediction Start"
    )

    plt.title(f"{stock_symbol} Historical + Future Prediction")
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    history_graph = f"{safe_stock}_history_graph.png"
    plt.savefig(os.path.join(STATIC_DIR, history_graph))
    plt.close()


    return render_template(
        "result.html",
        stock=stock_symbol,
        current_price=current_price,
        last_available_date=last_available_date,
        results=results,
        best_model=best_model_name,
        best_accuracy=round(best_accuracy, 2),
        future_predictions=future_predictions,
        history_graph=history_graph,
        
    )



@app.route("/search_stock")
def search_stock():
    query = request.args.get("q", "")

    if len(query) < 2:
        return jsonify([])

    try:
        result = search(query)
        quotes = result.get("quotes", [])

        stocks = []

        for item in quotes[:10]:
            if "symbol" in item and "shortname" in item:
                stocks.append({
                    "symbol": item["symbol"],
                    "name": item["shortname"]
                })

        return jsonify(stocks)

    except Exception:
        return jsonify([])


# KEEP THIS AT THE VERY END
if __name__ == "__main__":
    app.run(debug=True)