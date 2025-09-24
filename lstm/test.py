from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import numpy as np

def test_model(model, X_test, y_test):
    try:

        # Convert X_test and y_test to Numpy arrays if they are not already
        X_test = np.array(X_test)
        y_test = np.array(y_test)

        # Ensure X_test is reshaped similarly to how X_train was reshaped
        # This depends on how you preprocessed the training data
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

        # Now evaluate the model on the test data
        test_loss = model.evaluate(X_test, y_test)
        print("Test Loss: ", test_loss)

        # Making predictions
        y_pred = model.predict(X_test)

        # Calculating MAE and RMSE
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)

        print("Mean Absolute Error: ", mae)
        print("Root Mean Square Error: ", rmse)
    except Exception as e:
        print(e)
