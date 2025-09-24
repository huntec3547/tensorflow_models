import numpy as np
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf

def preprocess_data():
    # Fetch AAPL data
    aapl_data = yf.download('AAPL', start='2020-01-01', end='2024-01-01')

    # Display the first few rows of the dataframe
    aapl_data.head()

    # Checking for missing values
    aapl_data.isnull().sum()

    # Filling missing values, if any
    aapl_data.ffill(inplace=True)

    scaler = MinMaxScaler(feature_range=(0,1))
    aapl_data_scaled = scaler.fit_transform(aapl_data['Close'].values.reshape(-1,1))

    # For every sample, the model will look at the last 60 days of data to make a prediction.
    X = []
    y = []

    for i in range(60, len(aapl_data_scaled)):
        X.append(aapl_data_scaled[i-60:i, 0])
        y.append(aapl_data_scaled[i, 0])

    # Defining Split Ratio: Typically, 80% of data is used for training and 20% for testing.
    train_size = int(len(X) * 0.8)
    test_size = len(X) - train_size

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    # Reshaping the Data
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

    return X_train, y_train, X_test, y_test