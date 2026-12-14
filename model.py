import numpy as np
from data_generator import generate_rocket_data

class LinearRegression:
    """
    Linear Regression model trained using Batch Gradient Descent.
    """

    def __init__(self, learning_rate=0.0001, epochs=100000):
        """
        Initializes the model hyperparameters and trainable parameters.

        Args:
            learning_rate (float): Step size for gradient descent updates.
            epochs (int): Number of full passes over the training dataset.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = 0.0
        self.b = 0.0
        self.loss_history = []

    def predict(self, X):
        """
        Predicts target values using the current weight and bias.

        Args:
            X (np.ndarray): Input feature vector.

        Returns:
            np.ndarray: Predicted values (y_hat = w * X + b).
        """
        y_pred = self.w * X + self.b

        return y_pred

    def compute_loss(self, y_true, y_pred):
        """
        Computes the Mean Squared Error (MSE) between true and predicted values.

        Args:
            y_true (np.ndarray): Ground-truth target values.
            y_pred (np.ndarray): Model predictions.

        Returns:
            float: Mean Squared Error loss.
        """
        mse = np.mean((y_pred - y_true) ** 2)
        return mse

    def fit(self, X, y):
        """
        Trains the linear regression model on the given dataset using gradient descent.

        Args:
            X (np.ndarray): Training input features.
            y (np.ndarray): Training target values.
        """
        N = np.size(y)

        for _ in range(self.epochs):
            # Forward pass: compute current predictions and loss
            y_pred = self.predict(X)
            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)

            # Backward pass: compute partial derivatives (gradients) with respect to w and b
            dw = 2 * np.sum(X * (y_pred - y)) / N
            db = 2 * np.sum(y_pred - y) / N

            # Update parameters in the opposite direction of the gradient
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db
            

if __name__ == "__main__":
    X, y = generate_rocket_data()
    model = LinearRegression()
    model.fit(X, y)

    print(model.w)
    print(model.b)