import matplotlib.pyplot as plt
import numpy as np

from data_generator import generate_rocket_data
from model import LinearRegression

if __name__ == "__main__":
    # 1. Generate synthetic rocket telemetry data
    X, y = generate_rocket_data()

    # 2. Initialize and train the Linear Regression model from scratch  
    model = LinearRegression(learning_rate= 0.0001, epochs=100000)
    model.fit(X, y)

    # 3. Print a clean summary report comparing true vs. learned parameters
    test_payload = 50.0
    predicted_fuel = model.predict(np.array([test_payload]))[0]

    print("=" * 55)
    print("       ROCKET FUEL PREDICTOR - TRAINING REPORT")
    print("=" * 55)
    print(f"True Parameters (Falcon 9):  w = 17.50, b = 518.00")
    print(f"Learned Parameters:          w = {model.w:.2f}, b = {model.b:.2f}")
    print(f"Final MSE Loss:              {model.loss_history[-1]:.2f}")
    print("-" * 55)
    print(f"Test Prediction ({test_payload}t payload): {predicted_fuel:.2f} tons of fuel")
    print("=" * 55)

    # 4. Visualize the regression fit and the learning curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Estimating fuel demand for rocket using linear regression')

    # Left subplot: Telemetry scatter plot + fitted regression line
    ax1.set_title('Linear regression model')
    ax1.set_xlabel('Payload Mass [tons]')
    ax1.set_ylabel('Fuel consumed [tons]')
    ax1.scatter(X, y, label='Telemetry data')
    ax1.plot(X, model.predict(X), color='red', label='Regression line')
    ax1.legend()

    # Right subplot: MSE Loss progression over epochs (log scale)
    ax2.set_title('Loss history')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('MSE Loss')
    ax2.set_yscale("log")
    ax2.plot(model.loss_history)

    # Adjust layout, save figure to disk, and display it
    plt.tight_layout()
    plt.savefig('training_results.png')
    plt.show()

