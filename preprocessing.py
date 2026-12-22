import numpy as np


def train_test_split(X, y, test_size=0.2, seed=42):
    """
    Splits feature and target arrays into random training and testing subsets.

    Args:
        X (np.ndarray): Input feature array of shape (n_samples, n_features).
        y (np.ndarray): Target value array of shape (n_samples,).
        test_size (float): Proportion of the dataset to include in the test split.
        seed (int): Random seed for reproducible shuffling.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Fix the random seed so the split is reproducible across runs
    np.random.seed(seed)

    # Shuffle indices once so X and y remain properly paired
    indices = np.random.permutation(len(X))
    train_length = int((1 - test_size) * len(X))

    # Partition shuffled indices into training and testing sets
    train_idx = indices[:train_length]

    test_idx = indices[train_length:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def fit_scaler(X_train):
    """
    Computes per-feature standardization parameters strictly on training data.

    Args:
        X_train (np.ndarray): Training input features of shape (n_samples, n_features).

    Returns:
        tuple: (mean, std) arrays of shape (n_features,) for Z-score standardization.
    """
    # Use axis=0 to compute a separate mean and standard deviation for each feature column
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    return mean, std

    

