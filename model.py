import numpy as np
from data_generator import generate_rocket_data

class LinearRegression:
    """
    Multivariate Linear Regression model trained using Batch Gradient Descent.
    """

    def __init__(self, learning_rate=0.01, epochs=1000):
        """
        Initializes the model hyperparameters and trainable parameters.

        Args:
            learning_rate (float): Step size for gradient descent updates.
            epochs (int): Number of full passes over the training dataset.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        # Placeholder weight array; resized dynamically to (n_features,) in fit()
        self.w = np.empty((0, 0))
        self.b = 0.0
        self.loss_history = []

    def predict(self, X):
        """
        Predicts target values using the current weight vector and bias.

        Args:
            X (np.ndarray): Input feature matrix of shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted values of shape (n_samples,) (y_hat = X @ w + b).
        """
        y_pred = np.dot(X, self.w) + self.b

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
            X (np.ndarray): Training input feature matrix of shape (n_samples, n_features).
            y (np.ndarray): Training target values of shape (n_samples,).
        """
        N = np.size(y)
        # Initialize one weight per input feature column to zero
        n_features = X.shape[1]
        self.w = np.zeros(n_features)


        for _ in range(self.epochs):
            # Forward pass: compute current predictions and loss
            y_pred = self.predict(X)
            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)

            # Backward pass: compute vectorized gradients with respect to w and b
            dw = (2 / N) * np.dot(X.transpose(), (y_pred - y))
            db = 2 * np.sum(y_pred - y) / N

            # Update parameters in the opposite direction of the gradient
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db
            
    def r2_score(self, y_true, y_pred):
        """
        Computes the coefficient of determination (R^2 score) to evaluate regression fit.

        Args:
            y_true (np.ndarray): Ground-truth target values.
            y_pred (np.ndarray): Model predictions.

        Returns:
            float: R^2 score (1.0 indicates a perfect fit, 0.0 matches a mean baseline).
        """
        # Ratio of residual sum of squares to total sum of squares around the true mean
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot)

        return r2

if __name__ == "__main__":
    X, y = generate_rocket_data()
    model = LinearRegression()
    model.fit(X, y)

    print(model.w)
    print(model.b)