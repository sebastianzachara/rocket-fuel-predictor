import numpy as np

def generate_rocket_data(num_samples=100, noise_std=15.0, seed=42):
    """
    Generates synthetic rocket telemetry data for multivariate fuel consumption prediction.

    Args:
        num_samples (int): Number of simulated rocket launches.
        noise_std (float): Standard deviation of Gaussian sensor noise.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing:
            - X: Feature matrix of shape (num_samples, 3) with columns
                 [payload_mass (t), orbit_altitude (km), headwind_speed (km/h)].
            - y: Target vector of shape (num_samples,) with consumed fuel in tons.
    """
    # Ground-truth parameters: weights for [payload, altitude, headwind] and base fuel bias
    w_1_true = 17.5
    w_2_true = 0.25
    w_3_true = 1.2
    b_true = 518

    # Set random seed for reproducible results
    np.random.seed(seed)

    # Generate independent telemetry features across different physical scales
    payload_mass = np.random.uniform(low=2, high=95, size=num_samples)  # [tons]
    orbit_altitude = np.random.uniform(low=200, high=2000, size=num_samples)    # [km]
    headwind_speed = np.random.uniform(low=0, high=120, size=num_samples)   # [km/h]

    # Stack feature vectors column-wise into a 2D matrix of shape (num_samples, 3)
    X = np.column_stack([payload_mass, orbit_altitude, headwind_speed])
    w_true = np.array([w_1_true, w_2_true, w_3_true])

    # Simulate real-world atmospheric and sensor noise
    sensor_noise = np.random.normal(loc=0, scale=noise_std, size=num_samples)

    # Calculate total fuel consumption using the multivariate linear model + noise
    y = np.dot(X, w_true) + b_true + sensor_noise

    return X, y

if __name__ == "__main__":
    # Generate sample data and print the first 5 records for verification
    X, y = generate_rocket_data()
    print(X[:5])
    print(y[:5])



