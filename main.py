import matplotlib.pyplot as plt
import numpy as np

from data_generator import generate_rocket_data
from model import LinearRegression
from preprocessing import train_test_split, fit_scaler

if __name__ == "__main__":
    # 1. Generate synthetic rocket telemetry data
    X, y = generate_rocket_data()

    # Split data into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)
    
    # Fit standardization scaler strictly on training data to prevent data leakage
    mean, std = fit_scaler(X_train)

    # Apply Z-score standardization to both training and testing features
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    # 2. Initialize and train the Linear Regression model from scratch  
    model = LinearRegression(learning_rate= 0.01, epochs=1000)
    model.fit(X_train_scaled, y_train)

    # 3. Print a clean summary report comparing true vs. learned parameters
    # Scale the sample payload using the training set statistics before predicting
    test_payload = 50.0
    test_payload_scaled = (test_payload - mean) / std
    predicted_fuel = model.predict(np.array([test_payload_scaled]))[0]

    # Compute predictions and evaluation metrics on unseen test data
    y_test_pred = model.predict(X_test_scaled)
    test_mse = model.compute_loss(y_test, y_test_pred)
    test_r2 = model.r2_score(y_test, y_test_pred)

    print("=" * 55)
    print("       ROCKET FUEL PREDICTOR - TRAINING REPORT")
    print("=" * 55)
    print(f"True Parameters (Falcon 9):  w = 17.50, b = 518.00")
    print(f"Learned Parameters:          w = {(model.w / std):.2f}, b = {(model.b - (model.w * mean / std)):.2f}")
    print(f"Final MSE Loss:              {model.loss_history[-1]:.2f}")
    print(f"Test MSE Loss:               {test_mse:.2f}")
    print(f"Test R² Score:               {test_r2:.4f}")
    print("-" * 55)
    print(f"Test Prediction ({test_payload}t payload): {predicted_fuel:.2f} tons of fuel")
    print("=" * 55)

    # 4. Visualize the regression fit, loss curve, and train/test split (2x2 grid)
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Rocket Fuel Demand Prediction — Linear Regression')

    # Top-left subplot: Full telemetry dataset (train + test) and fitted regression line
    ax1.set_title('Linear Regression Fit (Train & Test)')
    ax1.set_xlabel('Payload Mass [tons]')
    ax1.set_ylabel('Fuel consumed [tons]')
    ax1.scatter(X_train, y_train, label='Training data')
    ax1.scatter(X_test, y_test, color='green', label='Testing data')
    # Pass standardized X values to the model while keeping original tons on the x-axis
    ax1.plot(X, model.predict((X - mean) / std), color='red', label='Regression line')
    ax1.legend()

    # Top-right subplot: Training MSE loss progression over epochs (log scale)
    ax2.set_title('Training Loss History')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('MSE Loss (log scale)')
    ax2.set_yscale("log")
    ax2.plot(model.loss_history, color='orange')

    # Bottom-left subplot: Distribution of the training split (80%)
    ax3.set_title('Training Set Distribution (80%)')
    ax3.set_xlabel('Payload Mass [tons]')
    ax3.set_ylabel('Fuel Consumed [tons]')
    ax3.scatter(X_train, y_train)

    # Bottom-right subplot: Distribution of the testing split (20%)
    ax4.set_title('Test Set Distribution (20%)')
    ax4.set_xlabel('Payload Mass [tons]')
    ax4.set_ylabel('Fuel Consumed [tons]')
    ax4.scatter(X_test, y_test, color='green')

    # Adjust layout, save figure to disk, and display it
    plt.tight_layout()
    plt.savefig('training_results.png')
    plt.show()

