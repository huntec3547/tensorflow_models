import yfinance as yf
import os
from pathlib import Path
from preprocess import preprocess_data
from build import build_model
from train import train_model
from test import test_model
from predict import predict_model
from visual import visualize


X_train, y_train, X_test, y_test = preprocess_data()
#model = build_model(X_train)
#history = train_model(model, X_train, y_train)
from keras.models import load_model
cwd = Path().resolve()
model_path = os.path.join(Path().resolve(), '', './lstm/model/best_model.h5')
model = load_model(model_path)
test_model(model, X_test, y_test)

# Fetch the latest 60 days of AAPL stock data
data = yf.download('AAPL', period='61d', interval='1d')
print(f"Downloaded {data.shape}")

predicted_prices = predict_model(model, data)
visualize(data, predicted_prices)
