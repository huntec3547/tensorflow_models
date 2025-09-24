import pandas as pd
import mplfinance as mpf
import matplotlib.dates as mpl_dates
import matplotlib.pyplot as plt

def visualize(data, predicted_prices):
    # Assuming 'data' is your DataFrame with the fetched AAPL stock data
    # Make sure it contains Open, High, Low, Close, and Volume columns

    # Creating a list of dates for the predictions
    last_date = data.index[-1]
    next_day = last_date + pd.Timedelta(days=1)
    prediction_dates = pd.date_range(start=next_day, periods=4)

    # Assuming 'predicted_prices' is your list of predicted prices for the next 4 days
    predictions_df = pd.DataFrame(index=prediction_dates, data=predicted_prices, columns=['Close'])

    # Plotting the actual data with mplfinance
    mpf.plot(data, type='candle', style='charles', volume=True)

    # Overlaying the predicted data
    plt.figure(figsize=(10,6))
    plt.plot(predictions_df.index, predictions_df['Close'], linestyle='dashed', marker='o', color='red')

    plt.title("AAPL Stock Price with Predicted Next 4 Days")
    plt.show()