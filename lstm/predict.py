from sklearn.preprocessing import MinMaxScaler
import numpy as np

def predict_model(model, data):

    try:
        # Selecting the 'Close' price and converting to numpy array
        closing_prices = data['Close'].values

        # Scaling the data
        scaler = MinMaxScaler(feature_range=(0,1))
        scaled_data = scaler.fit_transform(closing_prices.reshape(-1,1))

        # Since we need the last 60 days to predict the next day, we reshape the data accordingly
        X_latest = np.array([scaled_data[-60:].reshape(60)])

        # Reshaping the data for the model (adding batch dimension)
        X_latest = np.reshape(X_latest, (X_latest.shape[0], X_latest.shape[1], 1))

        # Making predictions for the next 4 candles
        predicted_stock_price = model.predict(X_latest)
        predicted_stock_price = scaler.inverse_transform(predicted_stock_price)

        print("Predicted Stock Prices for the next 4 days: ", predicted_stock_price)   
        return predicted_stock_price
    except Exception as e:
        print(e)


def predict_model_next4(model, data):
    # Select 'Close' price and scale it
    closing_prices = data['Close'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(closing_prices)

    # Predict the next 4 days iteratively
    predicted_prices = []
    current_batch = scaled_data[-60:].reshape(1, 60, 1)  # Most recent 60 days

    for i in range(4):  # Predicting 4 days
        # Get the prediction (next day)
        next_prediction = model.predict(current_batch)
        
        # Reshape the prediction to fit the batch dimension
        next_prediction_reshaped = next_prediction.reshape(1, 1, 1)
        
        # Append the prediction to the batch used for predicting
        current_batch = np.append(current_batch[:, 1:, :], next_prediction_reshaped, axis=1)
        
        # Inverse transform the prediction to the original price scale
        predicted_prices.append(scaler.inverse_transform(next_prediction)[0, 0])

    print("Predicted Stock Prices for the next 4 days: ", predicted_prices)
    return predicted_prices