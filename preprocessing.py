import numpy as np


def train_test_split(X, y, test_size=0.2, seed=42):
    """
    Splits feature and target arrays into random training and testing subsets.

    Args:
        X (np.ndarray): Input feature array.
        y (np.ndarray): Target value array.
        test_size (float): Proportion of the dataset to include in the test split.
        seed (int): Random seed for reproducible shuffling.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Fix the random seed so the split is reproducible across runs
    np.random.seed(seed)

    # Shuffle indices once so X and y remain properly paired
    indicies = np.random.permutation(len(X))
    train_length = int((1 - test_size) * len(X))

    # Partition shuffled indices into training and testing sets
    train_idx = indicies[:train_length]

    test_idx = indicies[train_length:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def fit_scaler(X_train):
    """
    Computes standardization parameters (mean and std) strictly on training data.

    Args:
        X_train (np.ndarray): Training input features.

    Returns:
        tuple: (mean, std) used for Z-score standardization.
    """
    mean = np.mean(X_train)
    std = np.std(X_train)

    return mean, std

    

