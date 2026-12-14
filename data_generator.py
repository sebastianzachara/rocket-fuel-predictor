import numpy as np

def generate_rocket_data(num_samples=100, noise_std=15.0, seed=42):
    """
    Generates synthetic rocket telemetry data for fuel consumption prediction.

    Args:
        num_samples (int): Number of simulated rocket launches.
        noise_std (float): Standard deviation of Gaussian sensor noise.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing:
            - X: Array of payload masses in tons.
            - y: Array of consumed fuel in tons.
    """

    # Estimated ground-truth parameters for Falcon 9 (w: fuel per ton, b: base fuel)
    w_true = 17.5
    b_true = 518

    # Set random seed for reproducible results
    np.random.seed(seed)

    # Generate random payload masses between 2 and 95 tons
    X = np.random.uniform(low=2, high=95, size=num_samples)

    # Simulate real-world atmospheric and sensor noise
    sensor_noise = np.random.normal(loc=0, scale=noise_std, size=num_samples)

    # Calculate total fuel consumption using linear relationship + noise
    y = w_true * X + b_true + sensor_noise

    return X, y

if __name__ == "__main__":
    # Generate sample data and print the first 5 records for verification
    X, y = generate_rocket_data()
    print(X[:5])
    print(y[:5])



