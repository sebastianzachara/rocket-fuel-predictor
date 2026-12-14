import numpy as np

def generate_rocket_data(num_samples=100, noise_std=15.0, seed=42):
    #estimated data for Falcon 9 rocket w=17.5, b=518
    w_true = 17.5
    b_true = 518
    np.random.seed(seed)

    X = np.random.uniform(low=2, high=95, size=num_samples)

    sensor_noise = np.random.normal(loc=0, scale=noise_std, size=num_samples)

    y = w_true * X + b_true + sensor_noise

    return X, y

if __name__ == "__main__":
    X, y = generate_rocket_data()
    print(X[:5])
    print(y[:5])



