# Rocket Fuel Predictor — Multivariate Linear Regression from Scratch

A from-scratch implementation of a **Multivariate Linear Regression** model trained via vectorized **Batch Gradient Descent** using pure Python and NumPy (without high-level ML libraries such as `scikit-learn`).

In a **Space Software** scenario, the model learns to estimate the total propellant required for a rocket launch based on three telemetry features with different physical scales, using synthetic data modeled around SpaceX Falcon 9 parameters.

---

## Mathematical Formulation

The model approximates the linear relationship between the input feature matrix $X$ and fuel consumption $\hat{\mathbf{y}}$:

$$\hat{\mathbf{y}} = X\mathbf{w} + b$$

Where:

- $X \in \mathbb{R}^{N \times 3}$ — input feature matrix containing:
  - $x_1$ — payload mass `[tons]`
  - $x_2$ — target orbit altitude `[km]`
  - $x_3$ — headwind speed `[km/h]`
- $\mathbf{w} = [w_1, w_2, w_3]^T$ — learned weight vector (tons of fuel per unit of each feature)
- $b$ — base fuel required to lift the empty launch vehicle (scalar bias)

### Feature Scaling (Per-Feature Z-Score Standardization)

Because the input features operate on different numerical scales, each column is standardized independently (`axis=0`) using the mean $\boldsymbol{\mu}$ and standard deviation $\boldsymbol{\sigma}$ computed strictly on the training set (to prevent data leakage):

$$X_{\text{scaled}} = \frac{X - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$$

### Cost Function (MSE)

Model performance is evaluated using the **Mean Squared Error (MSE)**:

$$J(\mathbf{w}, b) = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

### Evaluation Metric ($R^2$ Score)

Goodness of fit on unseen test data is measured using the **coefficient of determination ($R^2$)**:

$$R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}$$

### Vectorized Gradient Descent Optimization

Parameters $\mathbf{w}$ and $b$ are updated iteratively in the opposite direction of the cost function's gradients:

$$\frac{\partial J}{\partial \mathbf{w}} = \frac{2}{N} X^T (\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{2}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)$$

$$\mathbf{w} := \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}, \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

---

## Project Structure

```text
rocket-fuel-predictor/
├── data_generator.py      # Generates synthetic 3-feature rocket telemetry with Gaussian noise
├── preprocessing.py       # Train/test split and per-feature (axis=0) training-set scaler
├── model.py               # Vectorized LinearRegression class implemented from scratch in NumPy
├── main.py                # End-to-end training pipeline, evaluation report, and 1x3 diagnostics
├── training_results.png   # Generated 1x3 diagnostic plots (Predicted vs Actual, Residuals, Loss)
├── requirements.txt       # Project dependencies
├── .gitignore             # Ignored files and virtual environment directory
└── README.md              # Project documentation
```

## Getting Started

### 1. Clone the repository

```bash
git clone [https://github.com/sebastianzachara/rocket-fuel-predictor.git](https://github.com/sebastianzachara/rocket-fuel-predictor.git)
cd rocket-fuel-predictor
```

### 2. Set up a virtual environment and install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the training pipeline

```bash
python main.py
```

---

## Results

Running `main.py` splits the `100` simulated launches into an **80% training set** and a **20% test set**, applies per-feature Z-score standardization fitted strictly on the training set, and trains the vectorized model for `1,000` epochs (`learning_rate = 0.01`):

```text
============================================================
          ROCKET FUEL PREDICTOR - TRAINING REPORT
============================================================
True Parameters:             w = [17.50, 0.25, 1.20], b = 518.00
Learned Parameters:          w = [17.55, 0.25, 1.26], b = 511.12
Final MSE Loss:              185.64
Test MSE Loss:               314.83
Test R² Score:               0.9986
------------------------------------------------------------
Test Prediction (payload=50t, alt=1700km, wind=30km/h): 1852.56 tons
============================================================
```

_(Learned parameters are converted back from standardized units to the original physical scale.)_

![Training Results](training_results.png)

- **Left:** Predicted vs. Actual fuel consumption on the test set with the ideal fit line ($y = x$).
- **Center:** Residual plot ($y - \hat{y}$) confirming random, zero-centered error distribution.
- **Right:** Training MSE loss convergence across epochs (logarithmic scale).

---

## Future Improvements

- Add a **Normal Equation** solver ($\theta = (X^T X)^{-1} X^T y$) to compare the analytical solution against Gradient Descent.
- Add **Adjusted $R^2$** to penalize unnecessary features when scaling to higher dimensions.
- Add a command-line interface (`argparse`) for configuring hyperparameters and running custom predictions from the terminal.
- Add model persistence (`save()` / `load()`) to reuse trained parameters without retraining.
