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

    # 3. Run a sample prediction and evaluate performance on unseen test data
    # Scale the sample input vector [payload (t), altitude (km), headwind (km/h)]
    test_payload = np.array([50, 1700, 30])
    test_payload_scaled = np.divide((test_payload - mean), std)
    predicted_fuel = model.predict(np.array([test_payload_scaled]))[0]

    # Compute predictions and evaluation metrics on unseen test data
    y_test_pred = model.predict(X_test_scaled)
    test_mse = model.compute_loss(y_test, y_test_pred)
    test_r2 = model.r2_score(y_test, y_test_pred)

    # Convert learned parameters back from standardized units to the original scale
    w_orig = model.w / std
    b_orig = model.b - np.sum(model.w * mean / std)

    print("=" * 60)
    print("          ROCKET FUEL PREDICTOR - TRAINING REPORT")
    print("=" * 60)
    print(f"True Parameters:             w = [17.50, 0.25, 1.20], b = 518.00")
    print(
        f"Learned Parameters:          w = [{w_orig[0]:.2f}, {w_orig[1]:.2f}, {w_orig[2]:.2f}], "
        f"b = {b_orig:.2f}"
    )
    print(f"Final MSE Loss:              {model.loss_history[-1]:.2f}")
    print(f"Test MSE Loss:               {test_mse:.2f}")
    print(f"Test R² Score:               {test_r2:.4f}")
    print("-" * 60)
    print(
        f"Test Prediction (payload={test_payload[0]}t, alt={test_payload[1]}km, "
        f"wind={test_payload[2]}km/h): {predicted_fuel:.2f} tons"
    )
    print("=" * 60)

    # 4. Visualize model diagnostics (1x3 engineering grid)
    fig, (ax1, ax2, ax3)  = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Rocket Fuel Predictor — Multivariate Model Diagnostics", fontsize=13)

    # Left subplot: Predicted vs. Actual fuel consumption on the test set
    ax1.set_title('Predicted vs. Actual Fuel Consumption (Test Set)')
    ax1.set_xlabel('Predicted Fuel Consumption [tons]')
    ax1.set_ylabel('Actual Fuel Consumption [tons]')
    ax1.axline(
        (min(y_test), min(y_test)), 
        slope=1, 
        color='red', 
        linestyle='--',
        label='Ideal Fit (y = x)',
    )
    ax1.scatter(y_test_pred, y_test, alpha=0.8, label='Test Predictions')
    ax1.legend()
    ax1.grid(True, linestyle=':', alpha=0.6)

    # Center subplot: Residuals (Actual - Predicted) vs. Predicted values to check for bias or nonlinearity
    ax2.set_title('Residual Plot (Test Set)')
    ax2.set_xlabel('Predicted Fuel [tons]')
    ax2.set_ylabel('Residuals (Actual - Predicted) [tons]')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.axhline(0, color='red', linestyle='--')
    ax2.scatter(y_test_pred, (y_test- y_test_pred))

    # Right subplot: Training MSE loss progression over epochs (log scale)
    ax3.set_title('Training Convergence (MSE Loss)')
    ax3.set_xlabel('Epochs')
    ax3.set_ylabel('MSE Loss (log scale)')
    ax3.set_yscale("log")
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.plot(model.loss_history, color='orange', linewidth=2)

    # Adjust layout, save figure to disk, and display it
    plt.tight_layout()
    fig.savefig('training_results.png', bbox_inches='tight')
    plt.show()

